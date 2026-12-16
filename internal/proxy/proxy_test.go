package proxy

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/dasuzuki1/kvrouter/internal/metrics"
	"github.com/dasuzuki1/kvrouter/internal/mockvllm"
	"github.com/dasuzuki1/kvrouter/internal/prefix"
	"github.com/dasuzuki1/kvrouter/internal/router"
)

func testHTTPGet(client *http.Client, url string) (*http.Response, error) {
	req, err := http.NewRequestWithContext(context.Background(), http.MethodGet, url, nil)
	if err != nil {
		return nil, err
	}
	return client.Do(req)
}

func testHTTPPost(client *http.Client, url, contentType string, body io.Reader) (*http.Response, error) {
	req, err := http.NewRequestWithContext(context.Background(), http.MethodPost, url, body)
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", contentType)
	return client.Do(req)
}

// pipeListener is an in-memory net.Listener backed by net.Pipe so real HTTP/1.1
// streaming, keep-alive, and cancellation tests run without OS socket bindings.
type pipeListener struct {
	conns  chan net.Conn
	closed chan struct{}
	once   sync.Once
}

func newPipeListener() *pipeListener {
	return &pipeListener{
		conns:  make(chan net.Conn),
		closed: make(chan struct{}),
	}
}

func (l *pipeListener) Accept() (net.Conn, error) {
	select {
	case c := <-l.conns:
		return c, nil
	case <-l.closed:
		return nil, net.ErrClosed
	}
}

func (l *pipeListener) Close() error {
	l.once.Do(func() { close(l.closed) })
	return nil
}

func (l *pipeListener) Addr() net.Addr {
	return &net.TCPAddr{IP: net.IPv4(127, 0, 0, 1), Port: 80}
}

func (l *pipeListener) DialContext(ctx context.Context, _, _ string) (net.Conn, error) {
	clientConn, serverConn := net.Pipe()
	select {
	case l.conns <- serverConn:
		return clientConn, nil
	case <-l.closed:
		clientConn.Close()
		serverConn.Close()
		return nil, &net.OpError{Op: "dial", Net: "pipe", Err: errors.New("connection refused")}
	case <-ctx.Done():
		clientConn.Close()
		serverConn.Close()
		return nil, ctx.Err()
	}
}

// pipeDialer routes in-memory dials by host:port to registered pipeListeners.
type pipeDialer struct {
	mu        sync.RWMutex
	listeners map[string]*pipeListener
}

func newPipeDialer() *pipeDialer {
	return &pipeDialer{
		listeners: make(map[string]*pipeListener),
	}
}

func (d *pipeDialer) register(addr string, ln *pipeListener) {
	d.mu.Lock()
	d.listeners[addr] = ln
	d.mu.Unlock()
}

func (d *pipeDialer) DialContext(ctx context.Context, network, addr string) (net.Conn, error) {
	d.mu.RLock()
	ln := d.listeners[addr]
	d.mu.RUnlock()
	if ln == nil {
		return nil, &net.OpError{Op: "dial", Net: network, Err: errors.New("connection refused")}
	}
	return ln.DialContext(ctx, network, addr)
}

type testCluster struct {
	t           *testing.T
	dialer      *pipeDialer
	replicas    []*mockvllm.Replica
	replicaSrvs []*httptest.Server
	replicaLns  []*pipeListener
	reg         *metrics.Registry
	metrics     *metrics.RouterMetrics
	ext         *prefix.Extractor
	store       *prefix.PrefixStore
	rt          *router.Router
	proxy       *Server
	proxySrv    *httptest.Server
	client      *http.Client
}

func newTestCluster(t *testing.T, replicaCfgs []mockvllm.Config, rCfg router.Config, pCfg Config) *testCluster {
	t.Helper()

	dialer := newPipeDialer()
	reg := metrics.NewRegistry()
	m := metrics.NewRouterMetrics(reg)
	ext := prefix.NewExtractor(prefix.ByteChunkTokenizer{
		BlockSize: 32,
		MaxChunks: 64,
	})
	store := prefix.NewPrefixStore(prefix.StoreConfig{})
	rt := router.New(rCfg, store, m)

	c := &testCluster{
		t:       t,
		dialer:  dialer,
		reg:     reg,
		metrics: m,
		ext:     ext,
		store:   store,
		rt:      rt,
	}

	for i, rc := range replicaCfgs {
		if rc.ID == "" {
			rc.ID = fmt.Sprintf("replica-%d", i)
		}
		rep := mockvllm.NewReplica(rc)
		ln := newPipeListener()
		host := fmt.Sprintf("%s.local:80", rc.ID)
		dialer.register(host, ln)

		srv := httptest.NewUnstartedServer(rep)
		srv.Listener = ln
		srv.Start()

		rt.AddReplica(rc.ID, "http://"+host)

		c.replicas = append(c.replicas, rep)
		c.replicaSrvs = append(c.replicaSrvs, srv)
		c.replicaLns = append(c.replicaLns, ln)
	}

	upstreamTransport := &http.Transport{
		DialContext:           dialer.DialContext,
		DisableCompression:    true,
		MaxIdleConnsPerHost:   64,
		IdleConnTimeout:       30 * time.Second,
		ResponseHeaderTimeout: 10 * time.Second,
	}
	if pCfg.Transport == nil {
		pCfg.Transport = upstreamTransport
	}

	c.proxy = NewServer(pCfg, rt, ext, m, reg)

	proxyLn := newPipeListener()
	c.proxySrv = httptest.NewUnstartedServer(c.proxy)
	c.proxySrv.Listener = proxyLn
	c.proxySrv.Start()

	c.client = &http.Client{
		Transport: &http.Transport{
			DialContext:        proxyLn.DialContext,
			DisableCompression: true,
		},
	}

	t.Cleanup(func() {
		c.client.CloseIdleConnections()
		upstreamTransport.CloseIdleConnections()
		c.proxySrv.Close()
		for _, srv := range c.replicaSrvs {
			srv.Close()
		}
	})

	return c
}

func (c *testCluster) getMetricsText(t *testing.T) string {
	t.Helper()
	resp, err := testHTTPGet(c.client, c.proxySrv.URL+"/metrics")
	if err != nil {
		t.Fatalf("GET /metrics failed: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /metrics status = %d, want 200", resp.StatusCode)
	}
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("read /metrics body: %v", err)
	}
	return string(raw)
}

func TestEndToEndSSEStreaming(t *testing.T) {
	c := newTestCluster(t, []mockvllm.Config{
		{
			ID:                   "replica-0",
			MaxBlocks:            64,
			BlockSize:            32,
			UncachedBlockLatency: 2 * time.Millisecond,
			CachedBlockLatency:   200 * time.Microsecond,
			DecodeTokenLatency:   2 * time.Millisecond,
		},
	}, router.DefaultConfig(), DefaultConfig())

	reqBody := `{"model":"llama-3","stream":true,"max_tokens":4,"messages":[{"role":"user","content":"stream hello world"}]}`
	resp, err := testHTTPPost(c.client, c.proxySrv.URL+"/v1/chat/completions", "application/json", strings.NewReader(reqBody))
	if err != nil {
		t.Fatalf("POST /v1/chat/completions failed: %v", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}
	if got := resp.Header.Get("X-KVRouter-Replica"); got != "replica-0" {
		t.Fatalf("X-KVRouter-Replica = %q, want replica-0", got)
	}
	if got := resp.Header.Get("X-KVRouter-Strategy"); got == "" {
		t.Fatal("X-KVRouter-Strategy header is empty")
	}
	if ct := resp.Header.Get("Content-Type"); !strings.Contains(ct, "text/event-stream") {
		t.Fatalf("Content-Type = %q, want text/event-stream", ct)
	}

	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("read SSE body: %v", err)
	}

	var dataLines []string
	for _, line := range strings.Split(strings.TrimSpace(string(raw)), "\n") {
		if strings.HasPrefix(line, "data: ") {
			dataLines = append(dataLines, strings.TrimPrefix(line, "data: "))
		}
	}
	// 4 token chunks + 1 stop chunk + [DONE] = 6 data lines.
	if len(dataLines) != 6 {
		t.Fatalf("expected 6 SSE data lines, got %d: %v", len(dataLines), dataLines)
	}
	if dataLines[len(dataLines)-1] != "[DONE]" {
		t.Fatalf("last SSE data line = %q, want [DONE]", dataLines[len(dataLines)-1])
	}

	metricsText := c.getMetricsText(t)
	for _, want := range []string{
		"kvrouter_ttft_seconds_count 1",
		"kvrouter_tpot_seconds_count 4",
		"kvrouter_routing_overhead_seconds_count 1",
		`kvrouter_requests_total{endpoint="/v1/chat/completions",status="200",replica="replica-0"`,
	} {
		if !strings.Contains(metricsText, want) {
			t.Errorf("metrics missing %q:\n%s", want, metricsText)
		}
	}
}

func TestEndToEndNonStreamingCompletions(t *testing.T) {
	c := newTestCluster(t, []mockvllm.Config{
		{
			ID:                   "replica-0",
			MaxBlocks:            64,
			BlockSize:            32,
			UncachedBlockLatency: time.Millisecond,
			CachedBlockLatency:   100 * time.Microsecond,
			DecodeTokenLatency:   time.Millisecond,
		},
	}, router.DefaultConfig(), DefaultConfig())

	reqBody := `{"model":"llama-3","stream":false,"max_tokens":3,"prompt":"once upon a time in a galaxy far away"}`
	resp, err := testHTTPPost(c.client, c.proxySrv.URL+"/v1/completions", "application/json", strings.NewReader(reqBody))
	if err != nil {
		t.Fatalf("POST /v1/completions failed: %v", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}
	if got := resp.Header.Get("X-KVRouter-Replica"); got != "replica-0" {
		t.Fatalf("X-KVRouter-Replica = %q, want replica-0", got)
	}

	var parsed struct {
		Object  string `json:"object"`
		Model   string `json:"model"`
		Choices []struct {
			Text         string `json:"text"`
			FinishReason string `json:"finish_reason"`
		} `json:"choices"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&parsed); err != nil {
		t.Fatalf("decode JSON response: %v", err)
	}
	if parsed.Object != "text_completion" || parsed.Model != "llama-3" || len(parsed.Choices) != 1 {
		t.Fatalf("unexpected completions payload: %+v", parsed)
	}
	if parsed.Choices[0].Text != "tok0 tok1 tok2 " || parsed.Choices[0].FinishReason != "stop" {
		t.Fatalf("unexpected completions choice: %+v", parsed.Choices[0])
	}

	metricsText := c.getMetricsText(t)
	for _, want := range []string{
		"kvrouter_ttft_seconds_count 1",
		"kvrouter_routing_overhead_seconds_count 1",
		`kvrouter_requests_total{endpoint="/v1/completions",status="200",replica="replica-0"`,
	} {
		if !strings.Contains(metricsText, want) {
			t.Errorf("metrics missing %q:\n%s", want, metricsText)
		}
	}
}

func TestPrefixAffinityConvergenceAcross3Replicas(t *testing.T) {
	cfgs := make([]mockvllm.Config, 3)
	for i := range cfgs {
		cfgs[i] = mockvllm.Config{
			ID:                   fmt.Sprintf("replica-%d", i),
			MaxBlocks:            128,
			BlockSize:            32,
			UncachedBlockLatency: time.Millisecond,
			CachedBlockLatency:   100 * time.Microsecond,
			DecodeTokenLatency:   time.Millisecond,
		}
	}

	c := newTestCluster(t, cfgs, router.DefaultConfig(), DefaultConfig())

	sharedSystem := strings.Repeat("You are a helpful AI assistant with a long shared system prompt. ", 4)
	var firstReplica string

	for i := 0; i < 6; i++ {
		payload, _ := json.Marshal(map[string]any{
			"model":      "llama-3",
			"stream":     false,
			"max_tokens": 2,
			"messages": []map[string]string{
				{"role": "system", "content": sharedSystem},
				{"role": "user", "content": fmt.Sprintf("user question number %d", i)},
			},
		})
		resp, err := testHTTPPost(c.client, c.proxySrv.URL+"/v1/chat/completions", "application/json", bytes.NewReader(payload))
		if err != nil {
			t.Fatalf("request %d failed: %v", i, err)
		}
		_, _ = io.Copy(io.Discard, resp.Body)
		resp.Body.Close()

		if resp.StatusCode != http.StatusOK {
			t.Fatalf("request %d status = %d, want 200", i, resp.StatusCode)
		}
		repID := resp.Header.Get("X-KVRouter-Replica")
		if i == 0 {
			firstReplica = repID
		} else if repID != firstReplica {
			t.Fatalf("request %d routed to %q, expected warm affinity replica %q", i, repID, firstReplica)
		}
	}

	if hits := c.metrics.PrefixAffinityHitsTotal.Value(); hits < 5 {
		t.Fatalf("kvrouter_prefix_affinity_hits_total = %v, want >= 5", hits)
	}

	var totalBackendHits uint64
	for _, rep := range c.replicas {
		totalBackendHits += rep.Stats().PrefixHits
	}
	if totalBackendHits == 0 {
		t.Fatal("expected backend PrefixHits > 0 across replicas")
	}
}

func TestRetryOn503BeforeFirstByte(t *testing.T) {
	c := newTestCluster(t, []mockvllm.Config{
		{
			ID:                   "replica-0",
			MaxBlocks:            64,
			BlockSize:            32,
			MaxRunning:           1,
			MaxWaiting:           1, // 3rd concurrent request immediately gets 503
			UncachedBlockLatency: 120 * time.Millisecond,
			CachedBlockLatency:   120 * time.Millisecond,
			DecodeTokenLatency:   20 * time.Millisecond,
		},
		{
			ID:                   "replica-1",
			MaxBlocks:            64,
			BlockSize:            32,
			MaxRunning:           4,
			MaxWaiting:           4,
			UncachedBlockLatency: time.Millisecond,
			CachedBlockLatency:   100 * time.Microsecond,
			DecodeTokenLatency:   time.Millisecond,
		},
	}, router.DefaultConfig(), DefaultConfig())

	// Saturate replica-0 directly via its own in-memory server (1 running + 1 waiting).
	directClient := &http.Client{
		Transport: &http.Transport{DialContext: c.replicaLns[0].DialContext},
	}
	defer directClient.CloseIdleConnections()

	var blockerWG sync.WaitGroup
	for i := 0; i < 2; i++ {
		blockerWG.Add(1)
		go func() {
			defer blockerWG.Done()
			resp, err := testHTTPPost(directClient, c.replicaSrvs[0].URL+"/v1/completions", "application/json",
				strings.NewReader(`{"model":"m","stream":false,"max_tokens":2,"prompt":"block-replica-0-slot-0123456789abcdef"}`))
			if err == nil {
				_, _ = io.Copy(io.Discard, resp.Body)
				resp.Body.Close()
			}
		}()
	}

	deadline := time.Now().Add(500 * time.Millisecond)
	for time.Now().Before(deadline) {
		st := c.replicas[0].Stats()
		if st.Running == 1 && st.Waiting == 1 {
			break
		}
		time.Sleep(2 * time.Millisecond)
	}
	if st := c.replicas[0].Stats(); st.Running != 1 || st.Waiting != 1 {
		t.Fatalf("replica-0 did not become saturated (1 running, 1 waiting): %+v", st)
	}

	// Pre-warm prefix affinity for replica-0 so the router deterministically chooses replica-0 first.
	reqBody := `{"model":"m","stream":false,"max_tokens":2,"prompt":"0123456789abcdef0123456789abcdef-retry-503"}`
	meta, err := c.ext.Extract([]byte(reqBody))
	if err != nil {
		t.Fatalf("extract: %v", err)
	}
	c.rt.RecordPrefix("replica-0", meta.Hashes)

	// Send through proxy: replica-0 returns 503, proxy transparently retries on replica-1 and returns 200 OK.
	resp, err := testHTTPPost(c.client, c.proxySrv.URL+"/v1/completions", "application/json", strings.NewReader(reqBody))
	if err != nil {
		t.Fatalf("proxy POST failed: %v", err)
	}
	defer resp.Body.Close()
	_, _ = io.Copy(io.Discard, resp.Body)

	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200 after transparent 503 failover", resp.StatusCode)
	}
	if got := resp.Header.Get("X-KVRouter-Replica"); got != "replica-1" {
		t.Fatalf("X-KVRouter-Replica = %q, want replica-1", got)
	}

	blockerWG.Wait()
}

func TestRetryOnConnectionRefusedBeforeFirstByte(t *testing.T) {
	c := newTestCluster(t, []mockvllm.Config{
		{
			ID:                   "replica-0",
			MaxBlocks:            64,
			BlockSize:            32,
			UncachedBlockLatency: time.Millisecond,
			CachedBlockLatency:   100 * time.Microsecond,
			DecodeTokenLatency:   time.Millisecond,
		},
		{
			ID:                   "replica-1",
			MaxBlocks:            64,
			BlockSize:            32,
			UncachedBlockLatency: time.Millisecond,
			CachedBlockLatency:   100 * time.Microsecond,
			DecodeTokenLatency:   time.Millisecond,
		},
	}, router.DefaultConfig(), DefaultConfig())

	// Shut down replica-0's listener so dialing replica-0 fails with connection refused.
	c.replicaLns[0].Close()

	// Pre-warm prefix affinity on replica-0 so attempt 0 deterministically targets the dead replica.
	reqBody := `{"model":"m","stream":false,"max_tokens":2,"prompt":"0123456789abcdef0123456789abcdef-conn-refused"}`
	meta, err := c.ext.Extract([]byte(reqBody))
	if err != nil {
		t.Fatalf("extract: %v", err)
	}
	c.rt.RecordPrefix("replica-0", meta.Hashes)

	resp, err := testHTTPPost(c.client, c.proxySrv.URL+"/v1/completions", "application/json", strings.NewReader(reqBody))
	if err != nil {
		t.Fatalf("proxy POST failed: %v", err)
	}
	defer resp.Body.Close()
	_, _ = io.Copy(io.Discard, resp.Body)

	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200 after connection-refused failover", resp.StatusCode)
	}
	if got := resp.Header.Get("X-KVRouter-Replica"); got != "replica-1" {
		t.Fatalf("X-KVRouter-Replica = %q, want replica-1", got)
	}

	// Verify in-flight counters on both replicas returned to 0.
	for _, rep := range c.rt.Replicas() {
		if rep.InFlight() != 0 {
			t.Fatalf("replica %s in-flight = %d, want 0", rep.ID, rep.InFlight())
		}
	}
}

func TestClientDisconnectMidSSEStreamCancelsUpstream(t *testing.T) {
	c := newTestCluster(t, []mockvllm.Config{
		{
			ID:                   "replica-0",
			MaxBlocks:            64,
			BlockSize:            32,
			MaxRunning:           2,
			MaxWaiting:           2,
			UncachedBlockLatency: time.Millisecond,
			CachedBlockLatency:   100 * time.Microsecond,
			DecodeTokenLatency:   20 * time.Millisecond,
		},
	}, router.DefaultConfig(), DefaultConfig())

	ctx, cancel := context.WithCancel(context.Background())
	reqBody := `{"model":"m","stream":true,"max_tokens":100,"messages":[{"role":"user","content":"long streaming prompt"}]}`
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.proxySrv.URL+"/v1/chat/completions", strings.NewReader(reqBody))
	if err != nil {
		t.Fatalf("new request: %v", err)
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := c.client.Do(req)
	if err != nil {
		t.Fatalf("client.Do failed: %v", err)
	}

	// Read first SSE data line to confirm stream is actively flowing.
	reader := bufio.NewReader(resp.Body)
	for {
		line, err := reader.ReadString('\n')
		if err != nil {
			t.Fatalf("read first SSE line: %v", err)
		}
		if strings.HasPrefix(line, "data: ") {
			break
		}
	}

	if c.replicas[0].Stats().Running != 1 {
		t.Fatalf("expected backend Running=1 mid-stream, got %+v", c.replicas[0].Stats())
	}

	// Disconnect client mid-stream and measure cleanup latency.
	cancelStart := time.Now()
	cancel()
	resp.Body.Close()

	routerRep := c.rt.Replicas()[0]
	deadline := cancelStart.Add(50 * time.Millisecond)
	for time.Now().Before(deadline) {
		if routerRep.InFlight() == 0 && c.replicas[0].Stats().Running == 0 {
			return
		}
		time.Sleep(time.Millisecond)
	}
	t.Fatalf("cleanup exceeded 50ms (%v): router InFlight=%d, backend Running=%d",
		time.Since(cancelStart), routerRep.InFlight(), c.replicas[0].Stats().Running)
}

func TestHealthzMetricsAndValidationErrors(t *testing.T) {
	pCfg := DefaultConfig()
	pCfg.MaxBodyBytes = 128

	c := newTestCluster(t, []mockvllm.Config{
		{ID: "replica-0", MaxBlocks: 32, BlockSize: 16},
		{ID: "replica-1", MaxBlocks: 32, BlockSize: 16},
	}, router.DefaultConfig(), pCfg)

	// Mark replica-1 unhealthy to verify healthz counts.
	c.rt.Replicas()[1].SetHealthy(false)

	hResp, err := testHTTPGet(c.client, c.proxySrv.URL+"/healthz")
	if err != nil {
		t.Fatalf("GET /healthz failed: %v", err)
	}
	defer hResp.Body.Close()
	if hResp.StatusCode != http.StatusOK {
		t.Fatalf("/healthz status = %d, want 200", hResp.StatusCode)
	}
	var health struct {
		Status   string `json:"status"`
		Replicas int    `json:"replicas"`
		Healthy  int    `json:"healthy"`
	}
	if err := json.NewDecoder(hResp.Body).Decode(&health); err != nil {
		t.Fatalf("decode /healthz: %v", err)
	}
	if health.Status != "ok" || health.Replicas != 2 || health.Healthy != 1 {
		t.Fatalf("unexpected /healthz payload: %+v", health)
	}

	// Verify /metrics exposition format.
	mText := c.getMetricsText(t)
	if !strings.Contains(mText, "# TYPE kvrouter_ttft_seconds histogram") {
		t.Fatalf("/metrics missing expected histogram header:\n%s", mText)
	}

	// 405 Method Not Allowed on GET /v1/chat/completions.
	gResp, err := testHTTPGet(c.client, c.proxySrv.URL+"/v1/chat/completions")
	if err != nil {
		t.Fatalf("GET /v1/chat/completions failed: %v", err)
	}
	gResp.Body.Close()
	if gResp.StatusCode != http.StatusMethodNotAllowed {
		t.Fatalf("GET /v1/chat/completions status = %d, want 405", gResp.StatusCode)
	}

	// 400 Bad Request on invalid JSON.
	badResp, err := testHTTPPost(c.client, c.proxySrv.URL+"/v1/completions", "application/json", strings.NewReader("{bad-json"))
	if err != nil {
		t.Fatalf("invalid JSON POST failed: %v", err)
	}
	badResp.Body.Close()
	if badResp.StatusCode != http.StatusBadRequest {
		t.Fatalf("invalid JSON status = %d, want 400", badResp.StatusCode)
	}

	// 413 Request Entity Too Large when exceeding MaxBodyBytes (128).
	bigBody := `{"prompt":"` + strings.Repeat("x", 256) + `"}`
	bigResp, err := testHTTPPost(c.client, c.proxySrv.URL+"/v1/completions", "application/json", strings.NewReader(bigBody))
	if err != nil {
		t.Fatalf("oversized POST failed: %v", err)
	}
	bigResp.Body.Close()
	if bigResp.StatusCode != http.StatusRequestEntityTooLarge {
		t.Fatalf("oversized body status = %d, want 413", bigResp.StatusCode)
	}
}

func TestHighConcurrencyRaceMixedStreamingAndNonStreaming(t *testing.T) {
	cfgs := make([]mockvllm.Config, 3)
	for i := range cfgs {
		cfgs[i] = mockvllm.Config{
			ID:                   fmt.Sprintf("replica-%d", i),
			MaxBlocks:            64,
			BlockSize:            32,
			MaxRunning:           8,
			MaxWaiting:           32,
			UncachedBlockLatency: 500 * time.Microsecond,
			CachedBlockLatency:   100 * time.Microsecond,
			DecodeTokenLatency:   300 * time.Microsecond,
		}
	}

	c := newTestCluster(t, cfgs, router.DefaultConfig(), DefaultConfig())

	const workers = 16
	const iters = 4
	var wg sync.WaitGroup

	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func(workerID int) {
			defer wg.Done()
			for i := 0; i < iters; i++ {
				stream := (workerID+i)%2 == 0
				endpoint := "/v1/chat/completions"
				var bodyMap map[string]any
				if (workerID+i)%3 == 0 {
					endpoint = "/v1/completions"
					bodyMap = map[string]any{
						"model":      "llama-3",
						"stream":     stream,
						"max_tokens": 3,
						"prompt":     strings.Repeat("shared-prefix-block-", 3) + fmt.Sprintf("w%d-i%d", workerID%4, i),
					}
				} else {
					bodyMap = map[string]any{
						"model":      "llama-3",
						"stream":     stream,
						"max_tokens": 3,
						"messages": []map[string]string{
							{"role": "system", "content": strings.Repeat("shared-system-prompt-", 3)},
							{"role": "user", "content": fmt.Sprintf("worker %d iter %d", workerID, i)},
						},
					}
				}

				payload, _ := json.Marshal(bodyMap)
				resp, err := testHTTPPost(c.client, c.proxySrv.URL+endpoint, "application/json", bytes.NewReader(payload))
				if err != nil {
					t.Errorf("worker %d iter %d post error: %v", workerID, i, err)
					return
				}
				_, _ = io.Copy(io.Discard, resp.Body)
				resp.Body.Close()
				if resp.StatusCode != http.StatusOK {
					t.Errorf("worker %d iter %d status = %d, want 200", workerID, i, resp.StatusCode)
				}
			}

			// Concurrently hit /healthz and /metrics under load.
			if hResp, err := testHTTPGet(c.client, c.proxySrv.URL+"/healthz"); err == nil {
				_, _ = io.Copy(io.Discard, hResp.Body)
				hResp.Body.Close()
			}
			if mResp, err := testHTTPGet(c.client, c.proxySrv.URL+"/metrics"); err == nil {
				_, _ = io.Copy(io.Discard, mResp.Body)
				mResp.Body.Close()
			}
		}(w)
	}

	wg.Wait()

	// All in-flight counters and backend slots must drain to 0.
	for _, rep := range c.rt.Replicas() {
		if rep.InFlight() != 0 {
			t.Fatalf("replica %s in-flight = %d, want 0", rep.ID, rep.InFlight())
		}
	}
	for i, rep := range c.replicas {
		st := rep.Stats()
		if st.Running != 0 || st.Waiting != 0 {
			t.Fatalf("backend replica-%d not drained: %+v", i, st)
		}
	}
}
