package mockvllm

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/dasuzuki1/kvrouter/internal/clock"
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

// pipeListener is an in-memory net.Listener backed by net.Pipe so HTTP
// streaming and cancellation tests work reliably without OS loopback sockets.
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
		return nil, net.ErrClosed
	case <-ctx.Done():
		clientConn.Close()
		serverConn.Close()
		return nil, ctx.Err()
	}
}

func newTestServer(t *testing.T, handler http.Handler) (*httptest.Server, *http.Client) {
	t.Helper()
	ln := newPipeListener()
	srv := httptest.NewUnstartedServer(handler)
	srv.Listener = ln
	srv.Start()
	client := &http.Client{
		Transport: &http.Transport{
			DialContext: ln.DialContext,
		},
	}
	t.Cleanup(func() {
		client.CloseIdleConnections()
		srv.Close()
	})
	return srv, client
}

func TestKVCacheLRUHitMissAndEviction(t *testing.T) {
	c := NewKVCache(4, 16)

	// Cold miss: 3 blocks inserted [1, 2, 3].
	cached, uncached := c.LookupAndInsert([]uint64{1, 2, 3})
	if cached != 0 || uncached != 3 {
		t.Fatalf("cold insert: got (%d, %d), want (0, 3)", cached, uncached)
	}
	if c.Len() != 3 {
		t.Fatalf("len after cold insert: got %d, want 3", c.Len())
	}

	// Partial prefix hit: [1, 2] hit, [4] miss -> cache has [1, 2, 3, 4] with LRU order [4, 2, 1, 3].
	cached, uncached = c.LookupAndInsert([]uint64{1, 2, 4})
	if cached != 2 || uncached != 1 {
		t.Fatalf("partial prefix hit: got (%d, %d), want (2, 1)", cached, uncached)
	}
	if c.Len() != 4 || c.Usage() != 1.0 {
		t.Fatalf("full cache: len=%d usage=%v, want 4 / 1.0", c.Len(), c.Usage())
	}

	// Inserting [5] evicts LRU block 3 (not 1 or 2 which were touched).
	cached, uncached = c.LookupAndInsert([]uint64{5})
	if cached != 0 || uncached != 1 {
		t.Fatalf("evicting insert: got (%d, %d), want (0, 1)", cached, uncached)
	}
	if c.Len() != 4 {
		t.Fatalf("len after eviction: got %d, want 4", c.Len())
	}

	// [1, 2, 3] should hit [1, 2] and miss [3] because 3 was evicted.
	cached, uncached = c.LookupAndInsert([]uint64{1, 2, 3})
	if cached != 2 || uncached != 1 {
		t.Fatalf("post-eviction lookup: got (%d, %d), want (2, 1)", cached, uncached)
	}

	// Non-contiguous match: [999, 1, 2] must have 0 prefix hits even though 1 and 2 are cached.
	cached, uncached = c.LookupAndInsert([]uint64{999, 1, 2})
	if cached != 0 || uncached != 3 {
		t.Fatalf("non-contiguous lookup: got (%d, %d), want (0, 3)", cached, uncached)
	}

	hits, queries := c.CacheStats()
	if hits != 4 || queries != 13 {
		t.Fatalf("cache stats: hits=%d queries=%d, want 4 / 13", hits, queries)
	}
}

func TestHashBlocksSharedPrefix(t *testing.T) {
	prefix := strings.Repeat("a", 64)
	h1 := HashBlocks(prefix+"suffix-one", 32)
	h2 := HashBlocks(prefix+"suffix-two", 32)

	if len(h1) != 3 || len(h2) != 3 {
		t.Fatalf("unexpected block counts: %d, %d", len(h1), len(h2))
	}
	if h1[0] != h2[0] || h1[1] != h2[1] {
		t.Fatalf("shared prefix blocks should match: %v vs %v", h1, h2)
	}
	if h1[2] == h2[2] {
		t.Fatalf("divergent suffix block should differ: %v vs %v", h1, h2)
	}
}

func TestTTFTFasterOnCacheHitThanMiss(t *testing.T) {
	rep := NewReplica(Config{
		ID:                   "ttft-test",
		MaxBlocks:            64,
		BlockSize:            32,
		MaxRunning:           4,
		MaxWaiting:           4,
		UncachedBlockLatency: 12 * time.Millisecond,
		CachedBlockLatency:   500 * time.Microsecond,
		DecodeTokenLatency:   2 * time.Millisecond,
		DefaultMaxTokens:     2,
	})
	srv, client := newTestServer(t, rep)

	// 8 blocks * 32 bytes = 256 bytes -> miss ~96ms, hit ~4ms.
	prompt := strings.Repeat("hello-world-kv-cache-prefix-data", 8)
	body := map[string]any{
		"model":      "llama-3",
		"stream":     true,
		"max_tokens": 2,
		"messages": []map[string]string{
			{"role": "user", "content": prompt},
		},
	}

	measureTTFT := func() time.Duration {
		payload, _ := json.Marshal(body)
		start := time.Now()
		resp, err := testHTTPPost(client, srv.URL+"/v1/chat/completions", "application/json", bytes.NewReader(payload))
		if err != nil {
			t.Fatalf("post failed: %v", err)
		}
		defer resp.Body.Close()

		reader := bufio.NewReader(resp.Body)
		for {
			line, err := reader.ReadString('\n')
			if err != nil {
				t.Fatalf("read first chunk failed: %v", err)
			}
			if strings.HasPrefix(line, "data: ") {
				ttft := time.Since(start)
				_, _ = io.Copy(io.Discard, reader)
				return ttft
			}
		}
	}

	missTTFT := measureTTFT()
	hitTTFT := measureTTFT()

	if hitTTFT*3 >= missTTFT {
		t.Fatalf("expected cache hit TTFT (%v) to be significantly faster than miss TTFT (%v)", hitTTFT, missTTFT)
	}

	st := rep.Stats()
	if st.PrefixHits == 0 || st.PrefixQueries == 0 {
		t.Fatalf("expected non-zero prefix hits and queries, got %+v", st)
	}
}

func TestStreamingSSEAndNonStreamingJSON(t *testing.T) {
	fc := clock.NewFakeClock(time.Unix(1700000000, 0))
	rep := NewReplica(Config{
		ID:                   "fmt-test",
		MaxBlocks:            64,
		BlockSize:            32,
		UncachedBlockLatency: time.Millisecond,
		CachedBlockLatency:   100 * time.Microsecond,
		DecodeTokenLatency:   time.Millisecond,
		Clock:                fc,
	})
	srv, client := newTestServer(t, rep)

	// 1. Streaming chat completion.
	streamReq := `{"model":"gpt-mock","stream":true,"max_tokens":3,"messages":[{"role":"user","content":"hi"}]}`
	resp, err := testHTTPPost(client, srv.URL+"/v1/chat/completions", "application/json", strings.NewReader(streamReq))
	if err != nil {
		t.Fatalf("stream post failed: %v", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		t.Fatalf("stream status = %d, want 200", resp.StatusCode)
	}
	if ct := resp.Header.Get("Content-Type"); !strings.HasPrefix(ct, "text/event-stream") {
		t.Fatalf("Content-Type = %q, want text/event-stream", ct)
	}

	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("read stream body: %v", err)
	}
	lines := strings.Split(strings.TrimSpace(string(raw)), "\n")
	var dataLines []string
	for _, line := range lines {
		if strings.HasPrefix(line, "data: ") {
			dataLines = append(dataLines, strings.TrimPrefix(line, "data: "))
		}
	}
	// Expect 3 token chunks + 1 stop chunk + [DONE] = 5 data lines.
	if len(dataLines) != 5 {
		t.Fatalf("expected 5 SSE data lines, got %d: %v", len(dataLines), dataLines)
	}
	if dataLines[len(dataLines)-1] != "[DONE]" {
		t.Fatalf("last SSE line = %q, want [DONE]", dataLines[len(dataLines)-1])
	}

	var firstChunk struct {
		Object  string `json:"object"`
		Created int64  `json:"created"`
		Model   string `json:"model"`
		Choices []struct {
			Delta struct {
				Content string `json:"content"`
			} `json:"delta"`
			FinishReason *string `json:"finish_reason"`
		} `json:"choices"`
	}
	if err := json.Unmarshal([]byte(dataLines[0]), &firstChunk); err != nil {
		t.Fatalf("unmarshal first chunk: %v", err)
	}
	if firstChunk.Object != "chat.completion.chunk" || firstChunk.Model != "gpt-mock" || firstChunk.Created != 1700000000 {
		t.Fatalf("unexpected first chunk metadata: %+v", firstChunk)
	}
	if len(firstChunk.Choices) != 1 || firstChunk.Choices[0].Delta.Content != "tok0 " || firstChunk.Choices[0].FinishReason != nil {
		t.Fatalf("unexpected first chunk choice: %+v", firstChunk.Choices)
	}

	// 2. Non-streaming chat completion.
	jsonReq := `{"model":"gpt-mock","stream":false,"max_tokens":4,"messages":[{"role":"user","content":"hello"}]}`
	resp2, err := testHTTPPost(client, srv.URL+"/v1/chat/completions", "application/json", strings.NewReader(jsonReq))
	if err != nil {
		t.Fatalf("non-stream post failed: %v", err)
	}
	defer resp2.Body.Close()

	if resp2.StatusCode != http.StatusOK {
		t.Fatalf("non-stream status = %d, want 200", resp2.StatusCode)
	}
	var chatResp struct {
		Object  string `json:"object"`
		Model   string `json:"model"`
		Choices []struct {
			Message struct {
				Role    string `json:"role"`
				Content string `json:"content"`
			} `json:"message"`
			FinishReason string `json:"finish_reason"`
		} `json:"choices"`
	}
	if err := json.NewDecoder(resp2.Body).Decode(&chatResp); err != nil {
		t.Fatalf("decode chat json: %v", err)
	}
	if chatResp.Object != "chat.completion" || len(chatResp.Choices) != 1 {
		t.Fatalf("unexpected chat response: %+v", chatResp)
	}
	if chatResp.Choices[0].Message.Content != "tok0 tok1 tok2 tok3 " || chatResp.Choices[0].FinishReason != "stop" {
		t.Fatalf("unexpected chat choice: %+v", chatResp.Choices[0])
	}

	// 3. Non-streaming /v1/completions.
	compReq := `{"model":"gpt-mock","stream":false,"max_tokens":2,"prompt":"once upon a time"}`
	resp3, err := testHTTPPost(client, srv.URL+"/v1/completions", "application/json", strings.NewReader(compReq))
	if err != nil {
		t.Fatalf("completions post failed: %v", err)
	}
	defer resp3.Body.Close()

	var compResp struct {
		Object  string `json:"object"`
		Choices []struct {
			Text         string `json:"text"`
			FinishReason string `json:"finish_reason"`
		} `json:"choices"`
	}
	if err := json.NewDecoder(resp3.Body).Decode(&compResp); err != nil {
		t.Fatalf("decode completions json: %v", err)
	}
	if compResp.Object != "text_completion" || len(compResp.Choices) != 1 || compResp.Choices[0].Text != "tok0 tok1 " {
		t.Fatalf("unexpected completions response: %+v", compResp)
	}
}

func TestClientDisconnectCancelsAndReleasesSlot(t *testing.T) {
	rep := NewReplica(Config{
		ID:                   "cancel-test",
		MaxBlocks:            64,
		BlockSize:            32,
		MaxRunning:           1,
		MaxWaiting:           1,
		UncachedBlockLatency: time.Millisecond,
		CachedBlockLatency:   100 * time.Microsecond,
		DecodeTokenLatency:   50 * time.Millisecond,
	})
	srv, client := newTestServer(t, rep)

	ctx, cancel := context.WithCancel(context.Background())
	reqBody := `{"model":"m","stream":true,"max_tokens":50,"messages":[{"role":"user","content":"long stream"}]}`
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, srv.URL+"/v1/chat/completions", strings.NewReader(reqBody))
	if err != nil {
		t.Fatalf("new request: %v", err)
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := client.Do(req)
	if err != nil {
		t.Fatalf("do request: %v", err)
	}

	// Read first chunk to confirm stream is actively running.
	reader := bufio.NewReader(resp.Body)
	if _, err := reader.ReadString('\n'); err != nil {
		t.Fatalf("read first line: %v", err)
	}
	if st := rep.Stats(); st.Running != 1 {
		t.Fatalf("expected 1 running request mid-stream, got %+v", st)
	}

	// Disconnect client mid-stream.
	cancel()
	resp.Body.Close()

	// Running slot must be released promptly (well before 50 * 50ms = 2.5s).
	deadline := time.Now().Add(500 * time.Millisecond)
	for time.Now().Before(deadline) {
		if rep.Stats().Running == 0 {
			return
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatalf("running slot not released after client disconnect: %+v", rep.Stats())
}

func TestQueueDepthAndOverload503(t *testing.T) {
	rep := NewReplica(Config{
		ID:                   "queue-test",
		MaxBlocks:            64,
		BlockSize:            32,
		MaxRunning:           1,
		MaxWaiting:           1,
		UncachedBlockLatency: 120 * time.Millisecond,
		CachedBlockLatency:   120 * time.Millisecond,
		DecodeTokenLatency:   20 * time.Millisecond,
		DefaultMaxTokens:     2,
	})
	srv, client := newTestServer(t, rep)

	reqBody := `{"model":"m","stream":false,"max_tokens":2,"messages":[{"role":"user","content":"slow-request-payload-0123456789abcdef"}]}`

	var wg sync.WaitGroup
	// Saturate 1 running + 1 waiting.
	for i := 0; i < 2; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			resp, err := testHTTPPost(client, srv.URL+"/v1/chat/completions", "application/json", strings.NewReader(reqBody))
			if err != nil {
				t.Errorf("background post error: %v", err)
				return
			}
			_, _ = io.Copy(io.Discard, resp.Body)
			resp.Body.Close()
		}()
	}

	// Wait until 1 running and 1 waiting are observed.
	deadline := time.Now().Add(500 * time.Millisecond)
	saturated := false
	for time.Now().Before(deadline) {
		st := rep.Stats()
		if st.Running == 1 && st.Waiting == 1 {
			saturated = true
			break
		}
		time.Sleep(2 * time.Millisecond)
	}
	if !saturated {
		t.Fatalf("failed to reach saturated state (1 running, 1 waiting); got %+v", rep.Stats())
	}

	// 3rd concurrent request must immediately receive 503 Service Unavailable.
	resp, err := testHTTPPost(client, srv.URL+"/v1/chat/completions", "application/json", strings.NewReader(reqBody))
	if err != nil {
		t.Fatalf("overload post error: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("expected 503 Service Unavailable when saturated, got %d", resp.StatusCode)
	}

	wg.Wait()
	if st := rep.Stats(); st.Running != 0 || st.Waiting != 0 {
		t.Fatalf("expected drained queue after completion, got %+v", st)
	}
}

func TestMetricsAndHealthz(t *testing.T) {
	rep := NewReplica(Config{
		ID:                   "metrics-replica",
		MaxBlocks:            10,
		BlockSize:            16,
		UncachedBlockLatency: time.Millisecond,
		CachedBlockLatency:   100 * time.Microsecond,
		DecodeTokenLatency:   time.Millisecond,
	})
	srv, client := newTestServer(t, rep)

	// Check /healthz.
	hResp, err := testHTTPGet(client, srv.URL+"/healthz")
	if err != nil {
		t.Fatalf("healthz failed: %v", err)
	}
	defer hResp.Body.Close()
	if hResp.StatusCode != http.StatusOK {
		t.Fatalf("healthz status = %d, want 200", hResp.StatusCode)
	}
	var health map[string]string
	if err := json.NewDecoder(hResp.Body).Decode(&health); err != nil {
		t.Fatalf("decode healthz: %v", err)
	}
	if health["status"] != "ok" || health["id"] != "metrics-replica" {
		t.Fatalf("unexpected healthz payload: %+v", health)
	}

	// Send one request to populate KV cache metrics.
	reqBody := `{"model":"m","stream":false,"max_tokens":1,"prompt":"0123456789abcdef0123456789abcdef"}`
	resp, err := testHTTPPost(client, srv.URL+"/v1/completions", "application/json", strings.NewReader(reqBody))
	if err != nil {
		t.Fatalf("post failed: %v", err)
	}
	_, _ = io.Copy(io.Discard, resp.Body)
	resp.Body.Close()

	// Check /metrics.
	mResp, err := testHTTPGet(client, srv.URL+"/metrics")
	if err != nil {
		t.Fatalf("metrics failed: %v", err)
	}
	defer mResp.Body.Close()
	if mResp.StatusCode != http.StatusOK {
		t.Fatalf("metrics status = %d, want 200", mResp.StatusCode)
	}
	raw, err := io.ReadAll(mResp.Body)
	if err != nil {
		t.Fatalf("read metrics: %v", err)
	}
	body := string(raw)

	requiredMetrics := []string{
		"vllm:gpu_cache_usage_perc",
		"vllm:kv_cache_usage_perc",
		"vllm:num_requests_waiting",
		"vllm:num_requests_running",
		"vllm:prefix_cache_hits_total",
		"vllm:prefix_cache_queries_total",
	}
	for _, metric := range requiredMetrics {
		if !strings.Contains(body, metric) {
			t.Errorf("metrics output missing %q:\n%s", metric, body)
		}
	}
}

func TestConcurrentRaceStress(t *testing.T) {
	rep := NewReplica(Config{
		ID:                   "race-test",
		MaxBlocks:            32,
		BlockSize:            16,
		MaxRunning:           4,
		MaxWaiting:           16,
		UncachedBlockLatency: 500 * time.Microsecond,
		CachedBlockLatency:   100 * time.Microsecond,
		DecodeTokenLatency:   200 * time.Microsecond,
		DefaultMaxTokens:     2,
	})
	srv, client := newTestServer(t, rep)

	var wg sync.WaitGroup
	for i := 0; i < 12; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			stream := idx%2 == 0
			payload, _ := json.Marshal(map[string]any{
				"model":      "m",
				"stream":     stream,
				"max_tokens": 2,
				"prompt":     strings.Repeat("shared-prefix-", 3) + string(rune('a'+(idx%4))),
			})
			resp, err := testHTTPPost(client, srv.URL+"/v1/completions", "application/json", bytes.NewReader(payload))
			if err != nil {
				t.Errorf("concurrent post error: %v", err)
				return
			}
			_, _ = io.Copy(io.Discard, resp.Body)
			resp.Body.Close()

			// Concurrently scrape /metrics.
			mResp, err := testHTTPGet(client, srv.URL+"/metrics")
			if err != nil {
				t.Errorf("concurrent metrics error: %v", err)
				return
			}
			_, _ = io.Copy(io.Discard, mResp.Body)
			mResp.Body.Close()
		}(i)
	}
	wg.Wait()

	if st := rep.Stats(); st.Running != 0 || st.Waiting != 0 {
		t.Fatalf("expected 0 running/waiting after stress test, got %+v", st)
	}
}
