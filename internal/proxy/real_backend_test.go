package proxy

// Integration tests that drive kvrouter against fixtures reproducing the exact wire
// format of real local inference servers:
//
//   - llama.cpp `llama-server` (OpenAI-compatible SSE with `timings` + `usage`, and
//     `llamacpp:*` Prometheus metrics on /metrics when started with --metrics).
//   - ollama (`/v1/chat/completions` OpenAI-compatible SSE + `usage`; no /metrics).
//
// All traffic runs over in-memory net.Pipe listeners (see pipeListener/pipeDialer in
// proxy_test.go), so the suite is sandbox-safe: no OS sockets, no real models.
// The live counterparts are scripts/bench_real.sh and scripts/demo_llama.sh.

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/dasuzuki1/kvrouter/internal/metrics"
	"github.com/dasuzuki1/kvrouter/internal/prefix"
	"github.com/dasuzuki1/kvrouter/internal/router"
)

type backendKind string

const (
	kindLlamaServer backendKind = "llama-server"
	kindOllama      backendKind = "ollama"

	fixtureCreated = 1734249600
	llamaModel     = "qwen2.5-1.5b-instruct-q4_k_m.gguf"
	llamaFP        = "b4567-1a2b3c4d"
	llamaChatID    = "chatcmpl-Xt3dNq0GzKq1bV7y2oPLWm5uHcRa8eJf"
	llamaCmplID    = "cmpl-8Zr1pQe7sYw3LkVn0TbJdGu4HfCx2MoA"
	ollamaModel    = "llama3.2:1b"
	ollamaChatID   = "chatcmpl-482"
)

var fixtureTokens = []string{"Hel", "lo", ",", " wor", "ld", "!"}

// realBackend is an http.Handler reproducing llama-server or ollama wire formats.
type realBackend struct {
	kind backendKind
	id   string

	// Fixture knobs (set before serving).
	promptTokens int           // if >0, overrides the derived prompt_tokens value
	splitFrames  bool          // write each SSE frame in two flushed halves
	gateAfter    int           // 1-based frame index after which to block on gate (0 = off)
	gate         chan struct{} // released by the test to let the stream continue

	mu        sync.Mutex
	running   int
	deferred  int
	kvRatio   float64
	paths     []string
	bodies    [][]byte
	authHdrs  []string
	seenSys   map[string]bool // llama-server prompt-cache simulation
	cacheHits int
}

func newRealBackend(kind backendKind, id string) *realBackend {
	return &realBackend{kind: kind, id: id, seenSys: map[string]bool{}}
}

func (b *realBackend) requestCount() int {
	b.mu.Lock()
	defer b.mu.Unlock()
	return len(b.bodies)
}

func (b *realBackend) lastRequest() (path string, body []byte, auth string) {
	b.mu.Lock()
	defer b.mu.Unlock()
	n := len(b.bodies)
	if n == 0 {
		return "", nil, ""
	}
	return b.paths[n-1], b.bodies[n-1], b.authHdrs[n-1]
}

func (b *realBackend) setMetrics(running, deferred int, kv float64) {
	b.mu.Lock()
	b.running, b.deferred, b.kvRatio = running, deferred, kv
	b.mu.Unlock()
}

func (b *realBackend) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	switch r.URL.Path {
	case "/metrics":
		if b.kind != kindLlamaServer {
			http.NotFound(w, r) // ollama exposes no Prometheus endpoint.
			return
		}
		b.serveLlamaMetrics(w)
	case "/health":
		w.Header().Set("Content-Type", "application/json; charset=utf-8")
		_, _ = io.WriteString(w, `{"status":"ok"}`)
	case "/v1/chat/completions", "/v1/completions":
		b.serveInference(w, r)
	default:
		http.NotFound(w, r)
	}
}

// serveLlamaMetrics emits the llama-server --metrics exposition (HELP/TYPE preamble included).
func (b *realBackend) serveLlamaMetrics(w http.ResponseWriter) {
	b.mu.Lock()
	running, deferred, kv := b.running, b.deferred, b.kvRatio
	b.mu.Unlock()

	w.Header().Set("Content-Type", "text/plain; version=0.0.4")
	w.Header().Set("Server", "llama.cpp")
	fmt.Fprintf(w, `# HELP llamacpp:prompt_tokens_total Number of prompt tokens processed.
# TYPE llamacpp:prompt_tokens_total counter
llamacpp:prompt_tokens_total 4812
# HELP llamacpp:prompt_seconds_total Prompt process time
# TYPE llamacpp:prompt_seconds_total counter
llamacpp:prompt_seconds_total 3.482
# HELP llamacpp:tokens_predicted_total Number of generation tokens processed.
# TYPE llamacpp:tokens_predicted_total counter
llamacpp:tokens_predicted_total 1290
# HELP llamacpp:tokens_predicted_seconds_total Predict process time
# TYPE llamacpp:tokens_predicted_seconds_total counter
llamacpp:tokens_predicted_seconds_total 21.07
# HELP llamacpp:n_decode_total Total number of llama_decode() calls
# TYPE llamacpp:n_decode_total counter
llamacpp:n_decode_total 1397
# HELP llamacpp:n_busy_slots_per_decode Average number of busy slots per llama_decode() call
# TYPE llamacpp:n_busy_slots_per_decode counter
llamacpp:n_busy_slots_per_decode 1.2
# HELP llamacpp:prompt_tokens_seconds Average prompt throughput in tokens/s.
# TYPE llamacpp:prompt_tokens_seconds gauge
llamacpp:prompt_tokens_seconds 1382.1
# HELP llamacpp:predicted_tokens_seconds Average generation throughput in tokens/s.
# TYPE llamacpp:predicted_tokens_seconds gauge
llamacpp:predicted_tokens_seconds 61.2
# HELP llamacpp:kv_cache_usage_ratio KV-cache usage. 1 means 100 percent usage.
# TYPE llamacpp:kv_cache_usage_ratio gauge
llamacpp:kv_cache_usage_ratio %g
# HELP llamacpp:kv_cache_tokens KV-cache tokens.
# TYPE llamacpp:kv_cache_tokens gauge
llamacpp:kv_cache_tokens 1536
# HELP llamacpp:requests_processing Number of requests processing.
# TYPE llamacpp:requests_processing gauge
llamacpp:requests_processing %d
# HELP llamacpp:requests_deferred Number of requests deferred.
# TYPE llamacpp:requests_deferred gauge
llamacpp:requests_deferred %d
`, kv, running, deferred)
}

type fixtureReq struct {
	Stream   bool `json:"stream"`
	Messages []struct {
		Role    string `json:"role"`
		Content string `json:"content"`
	} `json:"messages"`
	Prompt string `json:"prompt"`
}

func (b *realBackend) serveInference(w http.ResponseWriter, r *http.Request) {
	raw, _ := io.ReadAll(r.Body)
	var req fixtureReq
	_ = json.Unmarshal(raw, &req)

	sys, total := req.Prompt, len(req.Prompt)
	if len(req.Messages) > 0 {
		sys = req.Messages[0].Content
		total = 0
		for _, m := range req.Messages {
			total += len(m.Content)
		}
	}
	promptN := total/4 + 1
	if b.promptTokens > 0 {
		promptN = b.promptTokens
	}
	cacheN := 0

	b.mu.Lock()
	b.paths = append(b.paths, r.URL.Path)
	b.bodies = append(b.bodies, raw)
	b.authHdrs = append(b.authHdrs, r.Header.Get("Authorization"))
	if b.kind == kindLlamaServer && b.promptTokens == 0 {
		if b.seenSys[sys] {
			cacheN = min(len(sys)/4, promptN-1)
			b.cacheHits++
		}
		b.seenSys[sys] = true
	}
	b.mu.Unlock()

	chat := r.URL.Path == "/v1/chat/completions"
	frames := b.frames(chat, promptN, cacheN)

	if !req.Stream {
		w.Header().Set("Content-Type", "application/json; charset=utf-8")
		if b.kind == kindLlamaServer {
			w.Header().Set("Server", "llama.cpp")
		}
		_, _ = io.WriteString(w, b.nonStreamBody(chat, promptN, cacheN))
		return
	}

	h := w.Header()
	h.Set("Content-Type", "text/event-stream")
	switch b.kind {
	case kindLlamaServer:
		h.Set("Server", "llama.cpp")
		h.Set("Access-Control-Allow-Origin", "*")
		h.Set("Keep-Alive", "timeout=5, max=100") // hop-by-hop: proxy must strip.
	case kindOllama:
		h.Set("Cache-Control", "no-cache")
		h.Set("Connection", "keep-alive") // hop-by-hop: proxy must strip.
	}
	w.WriteHeader(http.StatusOK)
	fl := w.(http.Flusher)
	fl.Flush()

	for i, f := range frames {
		if b.splitFrames {
			mid := len(f) / 2
			_, _ = io.WriteString(w, f[:mid])
			fl.Flush()
			_, _ = io.WriteString(w, f[mid:])
		} else {
			_, _ = io.WriteString(w, f)
		}
		fl.Flush()
		if b.gate != nil && b.gateAfter == i+1 {
			select {
			case <-b.gate:
			case <-r.Context().Done():
				return
			case <-time.After(5 * time.Second):
				return
			}
		}
	}
}

func (b *realBackend) frames(chat bool, promptN, cacheN int) []string {
	if b.kind == kindOllama {
		return ollamaChatFrames(promptN)
	}
	if chat {
		return llamaChatFrames(promptN, cacheN)
	}
	return llamaCompletionFrames(promptN, cacheN)
}

func llamaTimings(promptN, cacheN, predictedN int) string {
	return fmt.Sprintf(`{"cache_n":%d,"prompt_n":%d,"prompt_ms":%.3f,"prompt_per_token_ms":0.724,"prompt_per_second":1381.215,"predicted_n":%d,"predicted_ms":%.3f,"predicted_per_token_ms":16.35,"predicted_per_second":61.162}`,
		cacheN, promptN-cacheN, float64(promptN-cacheN)*0.724, predictedN, float64(predictedN)*16.35)
}

func llamaUsage(promptN, predictedN int) string {
	return fmt.Sprintf(`{"completion_tokens":%d,"prompt_tokens":%d,"total_tokens":%d}`, predictedN, promptN, promptN+predictedN)
}

func llamaChatFrames(promptN, cacheN int) []string {
	tail := fmt.Sprintf(`"created":%d,"id":%q,"model":%q,"system_fingerprint":%q,"object":"chat.completion.chunk"`,
		fixtureCreated, llamaChatID, llamaModel, llamaFP)
	frames := []string{
		fmt.Sprintf(`data: {"choices":[{"finish_reason":null,"index":0,"delta":{"role":"assistant","content":null}}],%s}`+"\n\n", tail),
	}
	for _, tok := range fixtureTokens {
		frames = append(frames, fmt.Sprintf(`data: {"choices":[{"finish_reason":null,"index":0,"delta":{"content":%q}}],%s}`+"\n\n", tok, tail))
	}
	frames = append(frames,
		fmt.Sprintf(`data: {"choices":[{"finish_reason":"stop","index":0,"delta":{}}],%s}`+"\n\n", tail),
		fmt.Sprintf(`data: {"choices":[],%s,"usage":%s,"timings":%s}`+"\n\n", tail,
			llamaUsage(promptN, len(fixtureTokens)), llamaTimings(promptN, cacheN, len(fixtureTokens))),
		"data: [DONE]\n\n",
	)
	return frames
}

func llamaCompletionFrames(promptN, cacheN int) []string {
	tail := fmt.Sprintf(`"created":%d,"id":%q,"model":%q,"system_fingerprint":%q,"object":"text_completion"`,
		fixtureCreated, llamaCmplID, llamaModel, llamaFP)
	var frames []string
	for _, tok := range fixtureTokens {
		frames = append(frames, fmt.Sprintf(`data: {"choices":[{"text":%q,"index":0,"logprobs":null,"finish_reason":null}],%s}`+"\n\n", tok, tail))
	}
	frames = append(frames,
		fmt.Sprintf(`data: {"choices":[{"text":"","index":0,"logprobs":null,"finish_reason":"length"}],%s}`+"\n\n", tail),
		fmt.Sprintf(`data: {"choices":[],%s,"usage":%s,"timings":%s}`+"\n\n", tail,
			llamaUsage(promptN, len(fixtureTokens)), llamaTimings(promptN, cacheN, len(fixtureTokens))),
		"data: [DONE]\n\n",
	)
	return frames
}

func ollamaChatFrames(promptN int) []string {
	head := fmt.Sprintf(`{"id":%q,"object":"chat.completion.chunk","created":%d,"model":%q,"system_fingerprint":"fp_ollama",`,
		ollamaChatID, fixtureCreated, ollamaModel)
	var frames []string
	for _, tok := range fixtureTokens {
		frames = append(frames, fmt.Sprintf(`data: %s"choices":[{"index":0,"delta":{"role":"assistant","content":%q},"finish_reason":null}]}`+"\n\n", head, tok))
	}
	frames = append(frames,
		fmt.Sprintf(`data: %s"choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":"stop"}]}`+"\n\n", head),
		fmt.Sprintf(`data: %s"choices":[],"usage":%s}`+"\n\n", head, llamaUsage(promptN, len(fixtureTokens))),
		"data: [DONE]\n\n",
	)
	return frames
}

func (b *realBackend) nonStreamBody(chat bool, promptN, cacheN int) string {
	text := strings.Join(fixtureTokens, "")
	usage := llamaUsage(promptN, len(fixtureTokens))
	switch {
	case b.kind == kindOllama:
		return fmt.Sprintf(`{"id":%q,"object":"chat.completion","created":%d,"model":%q,"system_fingerprint":"fp_ollama","choices":[{"index":0,"message":{"role":"assistant","content":%q},"finish_reason":"stop"}],"usage":%s}`+"\n",
			ollamaChatID, fixtureCreated, ollamaModel, text, usage)
	case chat:
		return fmt.Sprintf(`{"choices":[{"finish_reason":"stop","index":0,"message":{"role":"assistant","content":%q}}],"created":%d,"model":%q,"system_fingerprint":%q,"object":"chat.completion","usage":%s,"id":%q,"timings":%s}`,
			text, fixtureCreated, llamaModel, llamaFP, usage, llamaChatID, llamaTimings(promptN, cacheN, len(fixtureTokens)))
	default:
		return fmt.Sprintf(`{"choices":[{"text":%q,"index":0,"logprobs":null,"finish_reason":"length"}],"created":%d,"model":%q,"system_fingerprint":%q,"object":"text_completion","usage":%s,"id":%q,"timings":%s}`,
			text, fixtureCreated, llamaModel, llamaFP, usage, llamaCmplID, llamaTimings(promptN, cacheN, len(fixtureTokens)))
	}
}

// ---------------------------------------------------------------------------
// Cluster wiring
// ---------------------------------------------------------------------------

type realCluster struct {
	t        *testing.T
	backends []*realBackend
	dialer   *pipeDialer
	rt       *router.Router
	scraper  *metrics.Scraper
	proxySrv *httptest.Server
	client   *http.Client
	scrapeHC *http.Client
}

func newRealCluster(t *testing.T, backends []*realBackend, adapter metrics.MetricsAdapter) *realCluster {
	t.Helper()

	dialer := newPipeDialer()
	reg := metrics.NewRegistry()
	m := metrics.NewRouterMetrics(reg)
	ext := prefix.NewExtractor(prefix.ByteChunkTokenizer{BlockSize: 32, MaxChunks: 64})
	rt := router.New(router.DefaultConfig(), prefix.NewPrefixStore(prefix.StoreConfig{}), m)

	c := &realCluster{t: t, backends: backends, dialer: dialer, rt: rt}
	var srvs []*httptest.Server
	var targets []metrics.ScrapeTarget
	for _, b := range backends {
		ln := newPipeListener()
		host := b.id + ".local:80"
		dialer.register(host, ln)
		srv := httptest.NewUnstartedServer(b)
		srv.Listener = ln
		srv.Start()
		srvs = append(srvs, srv)
		rt.AddReplica(b.id, "http://"+host)
		targets = append(targets, metrics.ScrapeTarget{ID: b.id, MetricsURL: "http://" + host + "/metrics"})
	}

	upstream := &http.Transport{DialContext: dialer.DialContext, DisableCompression: true, MaxIdleConnsPerHost: 16}
	pCfg := DefaultConfig()
	pCfg.Transport = upstream
	proxy := NewServer(pCfg, rt, ext, m, reg)

	proxyLn := newPipeListener()
	c.proxySrv = httptest.NewUnstartedServer(proxy)
	c.proxySrv.Listener = proxyLn
	c.proxySrv.Start()
	c.client = &http.Client{Transport: &http.Transport{DialContext: proxyLn.DialContext, DisableCompression: true}}

	scrapeTransport := &http.Transport{DialContext: dialer.DialContext, DisableCompression: true}
	c.scrapeHC = &http.Client{Transport: scrapeTransport, Timeout: 2 * time.Second}
	c.scraper = metrics.NewScraper(targets, adapter, rt.UpdateTelemetry)
	c.scraper.Client = c.scrapeHC

	t.Cleanup(func() {
		c.client.CloseIdleConnections()
		upstream.CloseIdleConnections()
		scrapeTransport.CloseIdleConnections()
		c.proxySrv.Close()
		for _, s := range srvs {
			s.Close()
		}
	})
	return c
}

type testResponseMeta struct {
	StatusCode int
	Header     http.Header
}

func (c *realCluster) post(path, body string, hdr map[string]string) (testResponseMeta, []byte) {
	c.t.Helper()
	req, err := http.NewRequestWithContext(context.Background(), http.MethodPost, c.proxySrv.URL+path, strings.NewReader(body))
	if err != nil {
		c.t.Fatalf("new request: %v", err)
	}
	req.Header.Set("Content-Type", "application/json")
	for k, v := range hdr {
		req.Header.Set(k, v)
	}
	resp, err := c.client.Do(req)
	if err != nil {
		c.t.Fatalf("POST %s: %v", path, err)
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		c.t.Fatalf("read %s body: %v", path, err)
	}
	return testResponseMeta{StatusCode: resp.StatusCode, Header: resp.Header}, raw
}

func realBackendChatBody(system, user string, stream bool) string {
	return fmt.Sprintf(`{"model":"local","stream":%t,"stream_options":{"include_usage":true},"max_tokens":16,"temperature":0,"cache_prompt":true,"messages":[{"role":"system","content":%q},{"role":"user","content":%q}]}`,
		stream, system, user)
}

// sseUsage extracts the usage (and llama-server timings, if present) from an SSE body.
type sseSummary struct {
	dataFrames int
	sawDone    bool
	content    string
	usage      map[string]float64
	timings    map[string]float64
}

func summarizeSSE(t *testing.T, body []byte) sseSummary {
	t.Helper()
	var s sseSummary
	for _, frame := range strings.Split(string(body), "\n\n") {
		frame = strings.TrimSpace(frame)
		if frame == "" {
			continue
		}
		payload, ok := strings.CutPrefix(frame, "data: ")
		if !ok {
			t.Fatalf("unexpected SSE frame %q", frame)
		}
		if payload == "[DONE]" {
			s.sawDone = true
			continue
		}
		s.dataFrames++
		var ev struct {
			Choices []struct {
				Delta struct {
					Content *string `json:"content"`
				} `json:"delta"`
				Text string `json:"text"`
			} `json:"choices"`
			Usage   map[string]float64 `json:"usage"`
			Timings map[string]float64 `json:"timings"`
		}
		if err := json.Unmarshal([]byte(payload), &ev); err != nil {
			t.Fatalf("SSE payload is not valid JSON (%v): %q", err, payload)
		}
		for _, ch := range ev.Choices {
			if ch.Delta.Content != nil {
				s.content += *ch.Delta.Content
			}
			s.content += ch.Text
		}
		if ev.Usage != nil {
			s.usage = ev.Usage
		}
		if ev.Timings != nil {
			s.timings = ev.Timings
		}
	}
	return s
}

func assertHopByHopStripped(t *testing.T, header http.Header) {
	t.Helper()
	for _, h := range []string{"Keep-Alive", "Connection", "Transfer-Encoding"} {
		if v := header.Get(h); v != "" {
			t.Errorf("hop-by-hop header %s=%q leaked through proxy", h, v)
		}
	}
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

// TestRealBackendLlamaServerSSEPassthrough verifies byte-exact SSE relay of llama-server
// chat chunks (including final `usage` + `timings` frame), request-body fidelity, header
// hygiene, and incremental (non-buffered) delivery.
func TestRealBackendLlamaServerSSEPassthrough(t *testing.T) {
	for _, split := range []bool{false, true} {
		t.Run(fmt.Sprintf("splitFrames=%t", split), func(t *testing.T) {
			b := newRealBackend(kindLlamaServer, "llama-0")
			b.promptTokens = 37
			b.splitFrames = split
			b.gateAfter = 3 // role frame + 2 tokens, then stall until the client has seen them.
			b.gate = make(chan struct{})
			c := newRealCluster(t, []*realBackend{b}, metrics.LlamaCppAdapter{})

			reqBody := realBackendChatBody("You are a terse assistant.", "Say hello.", true)
			req, _ := http.NewRequestWithContext(context.Background(), http.MethodPost, c.proxySrv.URL+"/v1/chat/completions", strings.NewReader(reqBody))
			req.Header.Set("Content-Type", "application/json")
			req.Header.Set("Authorization", "Bearer sk-local-test")
			resp, err := c.client.Do(req)
			if err != nil {
				t.Fatalf("POST: %v", err)
			}
			defer resp.Body.Close()

			if resp.StatusCode != http.StatusOK {
				t.Fatalf("status = %d", resp.StatusCode)
			}
			if ct := resp.Header.Get("Content-Type"); ct != "text/event-stream" {
				t.Errorf("Content-Type = %q", ct)
			}
			if got := resp.Header.Get("Server"); got != "llama.cpp" {
				t.Errorf("Server header = %q, want llama.cpp (end-to-end headers preserved)", got)
			}
			if got := resp.Header.Get("Access-Control-Allow-Origin"); got != "*" {
				t.Errorf("Access-Control-Allow-Origin = %q", got)
			}
			if got := resp.Header.Get("X-KVRouter-Replica"); got != "llama-0" {
				t.Errorf("X-KVRouter-Replica = %q", got)
			}
			if resp.Header.Get("X-KVRouter-Strategy") == "" {
				t.Error("missing X-KVRouter-Strategy")
			}
			assertHopByHopStripped(t, resp.Header)

			// Incremental delivery: read the first 3 frames while the backend is stalled.
			br := bufio.NewReader(resp.Body)
			var got strings.Builder
			for i := 0; i < 3; i++ {
				got.WriteString(readSSEFrame(t, br))
			}
			close(b.gate)
			rest, err := io.ReadAll(br)
			if err != nil {
				t.Fatalf("read rest: %v", err)
			}
			got.Write(rest)

			want := strings.Join(llamaChatFrames(37, 0), "")
			if got.String() != want {
				t.Fatalf("SSE body corrupted.\n got: %q\nwant: %q", got.String(), want)
			}

			sum := summarizeSSE(t, []byte(got.String()))
			if sum.content != "Hello, world!" || !sum.sawDone {
				t.Errorf("content=%q done=%t", sum.content, sum.sawDone)
			}
			if sum.usage["prompt_tokens"] != 37 || sum.usage["completion_tokens"] != 6 || sum.usage["total_tokens"] != 43 {
				t.Errorf("usage mangled: %v", sum.usage)
			}
			if sum.timings["prompt_n"] != 37 || sum.timings["predicted_n"] != 6 || sum.timings["cache_n"] != 0 {
				t.Errorf("timings mangled: %v", sum.timings)
			}

			path, body, auth := b.lastRequest()
			if path != "/v1/chat/completions" || string(body) != reqBody || auth != "Bearer sk-local-test" {
				t.Errorf("upstream request not preserved: path=%q auth=%q body=%q", path, auth, body)
			}
		})
	}
}

func readSSEFrame(t *testing.T, br *bufio.Reader) string {
	t.Helper()
	var sb strings.Builder
	type res struct {
		s   string
		err error
	}
	done := make(chan res, 1)
	go func() {
		for {
			line, err := br.ReadString('\n')
			sb.WriteString(line)
			if err != nil {
				done <- res{sb.String(), err}
				return
			}
			if line == "\n" {
				done <- res{sb.String(), nil}
				return
			}
		}
	}()
	select {
	case r := <-done:
		if r.err != nil {
			t.Fatalf("read SSE frame: %v (partial %q)", r.err, r.s)
		}
		return r.s
	case <-time.After(3 * time.Second):
		t.Fatal("timed out waiting for SSE frame: proxy is buffering the stream")
		return ""
	}
}

// TestRealBackendLlamaServerCompletionsAndNonStream covers /v1/completions SSE (`text`
// choices) and non-streaming JSON bodies carrying `usage` + `timings`.
func TestRealBackendLlamaServerCompletionsAndNonStream(t *testing.T) {
	b := newRealBackend(kindLlamaServer, "llama-0")
	b.promptTokens = 12
	c := newRealCluster(t, []*realBackend{b}, metrics.LlamaCppAdapter{})

	t.Run("completions-sse", func(t *testing.T) {
		resp, raw := c.post("/v1/completions", `{"model":"local","prompt":"Once upon a time","stream":true,"n_predict":6}`, nil)
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status %d", resp.StatusCode)
		}
		if want := strings.Join(llamaCompletionFrames(12, 0), ""); string(raw) != want {
			t.Fatalf("completion SSE corrupted.\n got: %q\nwant: %q", raw, want)
		}
		sum := summarizeSSE(t, raw)
		if sum.content != "Hello, world!" || sum.usage["total_tokens"] != 18 {
			t.Errorf("content=%q usage=%v", sum.content, sum.usage)
		}
	})

	t.Run("chat-json", func(t *testing.T) {
		resp, raw := c.post("/v1/chat/completions", realBackendChatBody("sys", "hi", false), nil)
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status %d", resp.StatusCode)
		}
		if ct := resp.Header.Get("Content-Type"); ct != "application/json; charset=utf-8" {
			t.Errorf("Content-Type = %q", ct)
		}
		if want := b.nonStreamBody(true, 12, 0); string(raw) != want {
			t.Fatalf("JSON body corrupted.\n got: %q\nwant: %q", raw, want)
		}
		var out struct {
			Usage   map[string]float64 `json:"usage"`
			Timings map[string]float64 `json:"timings"`
		}
		if err := json.Unmarshal(raw, &out); err != nil {
			t.Fatal(err)
		}
		if out.Usage["prompt_tokens"] != 12 || out.Timings["predicted_n"] != 6 {
			t.Errorf("usage/timings mangled: %v %v", out.Usage, out.Timings)
		}
	})
}

// TestRealBackendOllamaSSEPassthrough verifies ollama's OpenAI-compatible
// /v1/chat/completions chunks (role+content deltas, empty-choices usage chunk) are
// relayed byte-exactly, with and without mid-frame TCP segmentation.
func TestRealBackendOllamaSSEPassthrough(t *testing.T) {
	for _, split := range []bool{false, true} {
		t.Run(fmt.Sprintf("splitFrames=%t", split), func(t *testing.T) {
			b := newRealBackend(kindOllama, "ollama-0")
			b.promptTokens = 31
			b.splitFrames = split
			c := newRealCluster(t, []*realBackend{b}, metrics.AutoAdapter{})

			reqBody := `{"model":"llama3.2:1b","stream":true,"stream_options":{"include_usage":true},"messages":[{"role":"user","content":"Say hello."}]}`
			resp, raw := c.post("/v1/chat/completions", reqBody, nil)
			if resp.StatusCode != http.StatusOK {
				t.Fatalf("status %d", resp.StatusCode)
			}
			if got := resp.Header.Get("Cache-Control"); got != "no-cache" {
				t.Errorf("Cache-Control = %q", got)
			}
			assertHopByHopStripped(t, resp.Header)

			if want := strings.Join(ollamaChatFrames(31), ""); string(raw) != want {
				t.Fatalf("SSE body corrupted.\n got: %q\nwant: %q", raw, want)
			}
			sum := summarizeSSE(t, raw)
			if sum.content != "Hello, world!" || !sum.sawDone || sum.dataFrames != 8 {
				t.Errorf("content=%q done=%t frames=%d", sum.content, sum.sawDone, sum.dataFrames)
			}
			if sum.usage["prompt_tokens"] != 31 || sum.usage["completion_tokens"] != 6 || sum.usage["total_tokens"] != 37 {
				t.Errorf("usage mangled: %v", sum.usage)
			}
			if _, body, _ := b.lastRequest(); string(body) != reqBody {
				t.Errorf("upstream body not preserved: %q", body)
			}
		})
	}

	t.Run("non-stream", func(t *testing.T) {
		b := newRealBackend(kindOllama, "ollama-0")
		b.promptTokens = 9
		c := newRealCluster(t, []*realBackend{b}, metrics.AutoAdapter{})
		resp, raw := c.post("/v1/chat/completions", `{"model":"llama3.2:1b","messages":[{"role":"user","content":"hi"}]}`, nil)
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status %d", resp.StatusCode)
		}
		if want := b.nonStreamBody(true, 9, 0); string(raw) != want {
			t.Fatalf("JSON corrupted.\n got: %q\nwant: %q", raw, want)
		}
	})
}

// TestRealBackendLlamaCppMetricsScrape verifies the real llama-server exposition
// (HELP/TYPE preamble, unrelated llamacpp:* series) parses via LlamaCppAdapter and
// AutoAdapter, and that scraped telemetry reaches the router replicas.
func TestRealBackendLlamaCppMetricsScrape(t *testing.T) {
	b := newRealBackend(kindLlamaServer, "llama-0")
	b.setMetrics(3, 2, 0.4375)

	for name, adapter := range map[string]metrics.MetricsAdapter{
		"LlamaCppAdapter": metrics.LlamaCppAdapter{},
		"AutoAdapter":     metrics.AutoAdapter{},
	} {
		t.Run(name, func(t *testing.T) {
			c := newRealCluster(t, []*realBackend{b}, adapter)
			c.scraper.ScrapeOnce(context.Background())

			tel := c.rt.Replicas()[0].Telemetry()
			if !tel.Healthy {
				t.Fatal("replica unhealthy after successful scrape")
			}
			if tel.Running != 3 || tel.Waiting != 2 {
				t.Errorf("running/waiting = %d/%d, want 3/2", tel.Running, tel.Waiting)
			}
			if tel.KVCacheUsage != 0.4375 {
				t.Errorf("KVCacheUsage = %v, want 0.4375", tel.KVCacheUsage)
			}
			if tel.PrefixCacheQueries != 4812 {
				t.Errorf("PrefixCacheQueries = %v, want 4812 (llamacpp:prompt_tokens_total)", tel.PrefixCacheQueries)
			}
			if tel.LastScraped.IsZero() {
				t.Error("LastScraped not set")
			}
			if got := c.rt.Replicas()[0].EffectiveLoad(); got != 5 {
				t.Errorf("EffectiveLoad = %d, want 5", got)
			}
		})
	}
}

// TestRealBackendScrapedKVPressureSteersRouting verifies live `llamacpp:*` telemetry
// feeds the router's hard admission filter: a replica at 95% KV usage receives no
// fresh (cold-prefix) traffic while a healthy peer exists.
func TestRealBackendScrapedKVPressureSteersRouting(t *testing.T) {
	hot := newRealBackend(kindLlamaServer, "llama-0")
	hot.setMetrics(1, 0, 0.95)
	cool := newRealBackend(kindLlamaServer, "llama-1")
	cool.setMetrics(0, 0, 0.10)
	c := newRealCluster(t, []*realBackend{hot, cool}, metrics.LlamaCppAdapter{})
	c.scraper.ScrapeOnce(context.Background())

	for i := 0; i < 8; i++ {
		sys := fmt.Sprintf("Distinct system prompt number %d. %s", i, strings.Repeat("filler text ", 40))
		resp, _ := c.post("/v1/chat/completions", realBackendChatBody(sys, "hi", false), nil)
		if got := resp.Header.Get("X-KVRouter-Replica"); got != "llama-1" {
			t.Fatalf("request %d routed to %q, want llama-1 (llama-0 at KV 0.95)", i, got)
		}
	}
	if hot.requestCount() != 0 || cool.requestCount() != 8 {
		t.Errorf("request counts hot=%d cool=%d", hot.requestCount(), cool.requestCount())
	}
}

// TestRealBackendPrefixAffinity verifies each shared system prompt converges on one
// replica across multi-turn traffic for both backend flavors, and that for
// llama-server the simulated prompt cache therefore reports `timings.cache_n > 0`.
func TestRealBackendPrefixAffinity(t *testing.T) {
	for _, kind := range []backendKind{kindLlamaServer, kindOllama} {
		t.Run(string(kind), func(t *testing.T) {
			var backends []*realBackend
			for i := 0; i < 3; i++ {
				backends = append(backends, newRealBackend(kind, fmt.Sprintf("%s-%d", kind, i)))
			}
			var adapter metrics.MetricsAdapter = metrics.LlamaCppAdapter{}
			if kind == kindOllama {
				adapter = metrics.AutoAdapter{}
			}
			c := newRealCluster(t, backends, adapter)
			if kind == kindLlamaServer {
				c.scraper.ScrapeOnce(context.Background())
			}
			// ollama: no /metrics, so the scraper is intentionally not run; replicas stay
			// at their default (healthy) state. See TestRealBackendOllamaHasNoMetricsEndpoint.

			systems := make([]string, 3)
			for i := range systems {
				systems[i] = fmt.Sprintf("SYSTEM PROMPT #%d: you are persona %d. ", i, i) + strings.Repeat(fmt.Sprintf("Persona %d rule: be concise and cite sources. ", i), 24)
			}

			const turns = 5
			placed := make([]map[string]int, len(systems))
			for i := range placed {
				placed[i] = map[string]int{}
			}
			cachedTurns := 0
			for turn := 0; turn < turns; turn++ {
				for i, sys := range systems {
					resp, raw := c.post("/v1/chat/completions", realBackendChatBody(sys, fmt.Sprintf("turn %d question", turn), true), nil)
					if resp.StatusCode != http.StatusOK {
						t.Fatalf("status %d", resp.StatusCode)
					}
					placed[i][resp.Header.Get("X-KVRouter-Replica")]++
					if turn > 0 {
						if reason := resp.Header.Get("X-KVRouter-Strategy"); reason != string(router.ReasonPrefixHit) {
							t.Errorf("system %d turn %d strategy = %q, want prefix_hit", i, turn, reason)
						}
					}
					sum := summarizeSSE(t, raw)
					if kind == kindLlamaServer && sum.timings["cache_n"] > 0 {
						cachedTurns++
					}
				}
			}
			for i, m := range placed {
				if len(m) != 1 {
					t.Errorf("system prompt %d scattered across replicas: %v", i, m)
				}
			}
			total := 0
			for _, b := range backends {
				total += b.requestCount()
			}
			if total != turns*len(systems) {
				t.Errorf("backends served %d requests, want %d", total, turns*len(systems))
			}
			if kind == kindLlamaServer {
				if want := (turns - 1) * len(systems); cachedTurns != want {
					t.Errorf("turns with cache_n>0 = %d, want %d (every repeat should hit a warm replica)", cachedTurns, want)
				}
			}
		})
	}
}

// TestRealBackendOllamaHasNoMetricsEndpoint documents that ollama serves no /metrics.
// The scraper therefore reports such a replica unhealthy; kvrouter fronting a bare ollama
// needs either scraping disabled or a metrics shim (scripts/ollama_shim.py does the latter).
// Routing itself works fine while health is not driven by scraping.
func TestRealBackendOllamaHasNoMetricsEndpoint(t *testing.T) {
	b := newRealBackend(kindOllama, "ollama-0")
	c := newRealCluster(t, []*realBackend{b}, metrics.AutoAdapter{})

	req, err := http.NewRequestWithContext(context.Background(), http.MethodGet, "http://ollama-0.local:80/metrics", nil)
	if err != nil {
		t.Fatal(err)
	}
	resp, err := c.scrapeHC.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusNotFound {
		t.Fatalf("ollama /metrics status = %d, want 404", resp.StatusCode)
	}

	c.scraper.ScrapeOnce(context.Background())
	t.Logf("scraper verdict for ollama (no /metrics): Healthy=%t", c.rt.Replicas()[0].IsHealthy())

	// Un-scraped (default healthy) replica still serves traffic.
	c.rt.Replicas()[0].SetHealthy(true)
	r, _ := c.post("/v1/chat/completions", `{"model":"llama3.2:1b","messages":[{"role":"user","content":"hi"}]}`, nil)
	if r.StatusCode != http.StatusOK {
		t.Fatalf("status %d routing to ollama without scraping", r.StatusCode)
	}
}
