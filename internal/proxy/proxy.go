package proxy

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/dasuzuki1/kvrouter/internal/metrics"
	"github.com/dasuzuki1/kvrouter/internal/prefix"
	"github.com/dasuzuki1/kvrouter/internal/router"
	"github.com/dasuzuki1/kvrouter/internal/ui"
)

const (
	// DefaultMaxBodyBytes is the default maximum request body size (16 MiB).
	DefaultMaxBodyBytes int64 = 16 << 20
	// DefaultMaxRetries is the default number of retries on 503 or connection errors before first byte.
	DefaultMaxRetries = 2
	// DefaultResponseHeaderTimeout is the default timeout waiting for upstream response headers.
	DefaultResponseHeaderTimeout = 30 * time.Second
	// DefaultIdleConnTimeout is the default idle keep-alive connection timeout.
	DefaultIdleConnTimeout = 90 * time.Second
	// DefaultMaxIdleConnsPerHost is the default max idle connections pooled per backend host.
	DefaultMaxIdleConnsPerHost = 128

	streamBufSize = 4096
)

var streamBufPool = sync.Pool{
	New: func() any {
		b := make([]byte, streamBufSize)
		return &b
	},
}

// Config configures the HTTP reverse proxy server.
type Config struct {
	MaxBodyBytes          int64
	MaxRetries            int // Defaults to 2 when 0; set to -1 to disable retries.
	ResponseHeaderTimeout time.Duration
	IdleConnTimeout       time.Duration
	MaxIdleConnsPerHost   int
	Transport             http.RoundTripper
}

// DefaultConfig returns a Config populated with production defaults.
func DefaultConfig() Config {
	return Config{
		MaxBodyBytes:          DefaultMaxBodyBytes,
		MaxRetries:            DefaultMaxRetries,
		ResponseHeaderTimeout: DefaultResponseHeaderTimeout,
		IdleConnTimeout:       DefaultIdleConnTimeout,
		MaxIdleConnsPerHost:   DefaultMaxIdleConnsPerHost,
	}
}

func normalizeConfig(cfg Config) Config {
	def := DefaultConfig()
	if cfg.MaxBodyBytes <= 0 {
		cfg.MaxBodyBytes = def.MaxBodyBytes
	}
	if cfg.MaxRetries == 0 {
		cfg.MaxRetries = def.MaxRetries
	} else if cfg.MaxRetries < 0 {
		cfg.MaxRetries = 0
	}
	if cfg.ResponseHeaderTimeout <= 0 {
		cfg.ResponseHeaderTimeout = def.ResponseHeaderTimeout
	}
	if cfg.IdleConnTimeout <= 0 {
		cfg.IdleConnTimeout = def.IdleConnTimeout
	}
	if cfg.MaxIdleConnsPerHost <= 0 {
		cfg.MaxIdleConnsPerHost = def.MaxIdleConnsPerHost
	}
	return cfg
}

// Server is an OpenAI-compatible HTTP reverse proxy that routes inference requests
// using prefix-cache affinity and real-time backend telemetry.
type Server struct {
	cfg       Config
	router    *router.Router
	extractor *prefix.Extractor
	metrics   *metrics.RouterMetrics
	registry  *metrics.Registry
	client    *http.Client
	mux       *http.ServeMux
}

// NewServer constructs a proxy Server wired to the given Router, Extractor, RouterMetrics, and Registry.
func NewServer(
	cfg Config,
	r *router.Router,
	ext *prefix.Extractor,
	m *metrics.RouterMetrics,
	reg *metrics.Registry,
) *Server {
	cfg = normalizeConfig(cfg)
	if ext == nil {
		ext = prefix.NewExtractor(nil)
	}

	transport := cfg.Transport
	if transport == nil {
		transport = &http.Transport{
			DisableCompression:    true,
			MaxIdleConnsPerHost:   cfg.MaxIdleConnsPerHost,
			IdleConnTimeout:       cfg.IdleConnTimeout,
			ResponseHeaderTimeout: cfg.ResponseHeaderTimeout,
		}
	}

	s := &Server{
		cfg:       cfg,
		router:    r,
		extractor: ext,
		metrics:   m,
		registry:  reg,
		client:    &http.Client{Transport: transport},
		mux:       http.NewServeMux(),
	}

	s.mux.HandleFunc("/v1/chat/completions", s.handleInference("/v1/chat/completions"))
	s.mux.HandleFunc("/v1/completions", s.handleInference("/v1/completions"))
	s.mux.HandleFunc("/healthz", s.handleHealthz)
	if reg != nil {
		s.mux.Handle("/metrics", reg.Handler())
	} else {
		s.mux.HandleFunc("/metrics", func(w http.ResponseWriter, _ *http.Request) {
			http.NotFound(w, nil)
		})
	}

	strategy := ""
	if r != nil {
		strategy = string(r.Strategy())
	}
	ui.NewHandler(r, m, reg, strategy).Register(s.mux)

	return s
}

// ServeHTTP dispatches incoming HTTP requests to the internal ServeMux.
func (s *Server) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	s.mux.ServeHTTP(w, r)
}

func (s *Server) handleHealthz(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}

	replicas := s.router.Replicas()
	healthy := 0
	for _, rep := range replicas {
		if rep.IsHealthy() && !rep.IsDraining() {
			healthy++
		}
	}

	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	if r.Method == http.MethodHead {
		return
	}
	_ = json.NewEncoder(w).Encode(struct {
		Status   string `json:"status"`
		Replicas int    `json:"replicas"`
		Healthy  int    `json:"healthy"`
	}{
		Status:   "ok",
		Replicas: len(replicas),
		Healthy:  healthy,
	})
}

func (s *Server) handleInference(endpoint string) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			w.Header().Set("Allow", http.MethodPost)
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}

		rawBody, err := io.ReadAll(io.LimitReader(r.Body, s.cfg.MaxBodyBytes+1))
		if err != nil {
			if r.Context().Err() != nil {
				return
			}
			http.Error(w, "failed to read request body", http.StatusBadRequest)
			return
		}
		if int64(len(rawBody)) > s.cfg.MaxBodyBytes {
			http.Error(w, "request body too large", http.StatusRequestEntityTooLarge)
			return
		}

		reqStart := time.Now()
		routeStart := reqStart

		meta, err := s.extractor.Extract(rawBody)
		if err != nil {
			http.Error(w, "invalid JSON request body", http.StatusBadRequest)
			return
		}

		var exclude map[string]struct{}
		dec, err := s.router.Route(meta.Hashes, exclude)
		if s.metrics != nil {
			s.metrics.RoutingOverheadSeconds.Observe(time.Since(routeStart).Seconds())
		}
		if err != nil {
			s.writeRouteError(w, endpoint, err)
			return
		}

		var (
			lastStatus  int
			lastReplica string
			lastReason  router.DecisionReason
		)

		for attempt := 0; attempt <= s.cfg.MaxRetries; attempt++ {
			if attempt > 0 {
				var routeErr error
				dec, routeErr = s.router.Route(meta.Hashes, exclude)
				if routeErr != nil {
					break
				}
			}

			done, retryStatus := s.tryReplica(w, r, endpoint, rawBody, meta, dec, reqStart)
			if done {
				return
			}

			// Retryable failure before first byte written to client.
			if exclude == nil {
				exclude = make(map[string]struct{}, s.cfg.MaxRetries+1)
			}
			exclude[dec.Replica.ID] = struct{}{}
			lastStatus = retryStatus
			lastReplica = dec.Replica.ID
			lastReason = dec.Reason
		}

		// Retries exhausted before writing any response bytes to client.
		if lastStatus == 0 {
			lastStatus = http.StatusServiceUnavailable
		}
		s.recordRequest(endpoint, lastStatus, lastReplica, lastReason)
		http.Error(w, http.StatusText(lastStatus), lastStatus)
	}
}

// tryReplica executes a single upstream attempt against dec.Replica.
// It returns done=true when the request has been handled (response written or client canceled),
// or done=false with retryStatus (502 or 503) when the caller may retry another replica.
func (s *Server) tryReplica(
	w http.ResponseWriter,
	r *http.Request,
	endpoint string,
	rawBody []byte,
	meta prefix.RequestMeta,
	dec router.Decision,
	reqStart time.Time,
) (done bool, retryStatus int) {
	inFlight := dec.Replica.IncInFlight()
	s.setInFlightMetric(dec.Replica.ID, inFlight)
	defer func() {
		rem := dec.Replica.DecInFlight()
		s.setInFlightMetric(dec.Replica.ID, rem)
	}()

	upCtx, upCancel := context.WithCancel(r.Context())
	defer upCancel()

	targetURL := strings.TrimRight(dec.Replica.URL, "/") + endpoint
	if r.URL.RawQuery != "" {
		targetURL += "?" + r.URL.RawQuery
	}

	upReq, err := http.NewRequestWithContext(upCtx, http.MethodPost, targetURL, bytes.NewReader(rawBody))
	if err != nil {
		return false, http.StatusBadGateway
	}
	copyRequestHeaders(upReq.Header, r.Header)

	resp, err := s.client.Do(upReq)
	if err != nil {
		if r.Context().Err() != nil {
			s.recordRequest(endpoint, 499, dec.Replica.ID, dec.Reason)
			return true, 0
		}
		return false, http.StatusBadGateway
	}
	defer resp.Body.Close()

	if resp.StatusCode == http.StatusServiceUnavailable {
		_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
		return false, http.StatusServiceUnavailable
	}

	// Point of no return: commit response to client (never retry after this).
	if resp.StatusCode < 500 && len(meta.Hashes) > 0 {
		s.router.RecordPrefix(dec.Replica.ID, meta.Hashes)
	}

	copyResponseHeaders(w.Header(), resp.Header)
	w.Header().Set("X-KVRouter-Replica", dec.Replica.ID)
	w.Header().Set("X-KVRouter-Strategy", string(dec.Reason))
	w.WriteHeader(resp.StatusCode)

	isStream := meta.Stream || strings.Contains(strings.ToLower(resp.Header.Get("Content-Type")), "text/event-stream")
	if isStream {
		s.streamSSE(w, resp.Body, reqStart)
	} else {
		if s.metrics != nil {
			s.metrics.TTFTSeconds.Observe(time.Since(reqStart).Seconds())
		}
		bufPtr := streamBufPool.Get().(*[]byte)
		_, _ = io.CopyBuffer(w, resp.Body, *bufPtr)
		streamBufPool.Put(bufPtr)
	}

	s.recordRequest(endpoint, resp.StatusCode, dec.Replica.ID, dec.Reason)
	return true, 0
}

func (s *Server) streamSSE(w http.ResponseWriter, body io.Reader, reqStart time.Time) {
	flusher, _ := w.(http.Flusher)

	bufPtr := streamBufPool.Get().(*[]byte)
	buf := *bufPtr
	defer streamBufPool.Put(bufPtr)

	var (
		tracker       sseTracker
		gotFirstToken bool
		lastTokenTime time.Time
	)

	for {
		n, readErr := body.Read(buf)
		if n > 0 {
			chunk := buf[:n]
			if _, writeErr := w.Write(chunk); writeErr != nil {
				return
			}

			frameEnded, tokenEvents := tracker.consume(chunk)
			if frameEnded && flusher != nil {
				flusher.Flush()
			}
			if tokenEvents > 0 && s.metrics != nil {
				now := time.Now()
				for i := 0; i < tokenEvents; i++ {
					if !gotFirstToken {
						gotFirstToken = true
						lastTokenTime = now
						s.metrics.TTFTSeconds.Observe(now.Sub(reqStart).Seconds())
					} else {
						s.metrics.TPOTSeconds.Observe(now.Sub(lastTokenTime).Seconds())
						lastTokenTime = now
					}
				}
			}
		}

		if readErr != nil {
			if flusher != nil {
				flusher.Flush()
			}
			return
		}
	}
}

// sseTracker is a zero-allocation byte scanner that detects SSE frame boundaries
// (\n\n or \r\n\r\n) and counts non-[DONE] data frames across arbitrary read boundaries.
type sseTracker struct {
	linePrefix   [16]byte
	lineLen      int
	frameHasData bool
	frameIsDone  bool
}

func (t *sseTracker) consume(chunk []byte) (frameEnded bool, tokenEvents int) {
	for _, b := range chunk {
		if b == '\n' {
			// Strip optional trailing \r for CRLF line endings.
			n := t.lineLen
			if n > 0 && t.linePrefix[n-1] == '\r' {
				n--
			}
			if n == 0 {
				// Empty line terminates an SSE frame.
				frameEnded = true
				if t.frameHasData && !t.frameIsDone {
					tokenEvents++
				}
				t.frameHasData = false
				t.frameIsDone = false
			} else {
				line := t.linePrefix[:n]
				if bytes.HasPrefix(line, []byte("data:")) {
					payload := bytes.TrimSpace(line[len("data:"):])
					if bytes.Equal(payload, []byte("[DONE]")) {
						t.frameIsDone = true
					} else if len(payload) > 0 {
						t.frameHasData = true
					}
				}
			}
			t.lineLen = 0
			continue
		}
		if t.lineLen < len(t.linePrefix) {
			t.linePrefix[t.lineLen] = b
			t.lineLen++
		}
	}
	return frameEnded, tokenEvents
}

func (s *Server) writeRouteError(w http.ResponseWriter, endpoint string, err error) {
	status := http.StatusServiceUnavailable
	if errors.Is(err, router.ErrOverloaded) {
		status = http.StatusTooManyRequests
	} else if errors.Is(err, router.ErrNoHealthyReplicas) {
		status = http.StatusServiceUnavailable
	}
	s.recordRequest(endpoint, status, "", "")
	http.Error(w, err.Error(), status)
}

func (s *Server) setInFlightMetric(replicaID string, inFlight int64) {
	if s.metrics == nil {
		return
	}
	s.metrics.InFlightRequests.WithLabelValues(replicaID).Set(float64(inFlight))
}

func (s *Server) recordRequest(endpoint string, status int, replicaID string, reason router.DecisionReason) {
	if s.metrics == nil {
		return
	}
	s.metrics.RequestsTotal.WithLabelValues(
		endpoint,
		strconv.Itoa(status),
		replicaID,
		string(reason),
	).Inc()
}

var allowedRequestHeaders = []string{
	"Content-Type",
	"Authorization",
	"Accept",
	"X-Request-Id",
}

func copyRequestHeaders(dst, src http.Header) {
	for _, key := range allowedRequestHeaders {
		if vals := src.Values(key); len(vals) > 0 {
			for _, v := range vals {
				dst.Add(key, v)
			}
		}
	}
}

var hopByHopHeaders = map[string]struct{}{
	"Connection":          {},
	"Keep-Alive":          {},
	"Proxy-Authenticate":  {},
	"Proxy-Authorization": {},
	"Te":                  {},
	"Trailer":             {},
	"Trailers":            {},
	"Transfer-Encoding":   {},
	"Upgrade":             {},
}

func copyResponseHeaders(dst, src http.Header) {
	var connHop map[string]struct{}
	for _, connVal := range src.Values("Connection") {
		for _, tok := range strings.Split(connVal, ",") {
			tok = http.CanonicalHeaderKey(strings.TrimSpace(tok))
			if tok != "" {
				if connHop == nil {
					connHop = make(map[string]struct{})
				}
				connHop[tok] = struct{}{}
			}
		}
	}

	for k, vals := range src {
		ck := http.CanonicalHeaderKey(k)
		if _, skip := hopByHopHeaders[ck]; skip {
			continue
		}
		if _, skip := connHop[ck]; skip {
			continue
		}
		for _, v := range vals {
			dst.Add(k, v)
		}
	}
}
