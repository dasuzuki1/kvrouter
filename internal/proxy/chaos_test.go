package proxy

// Chaos / fault-injection tests for the reverse proxy. Every listener is an in-memory
// net.Pipe-backed pipeListener (see proxy_test.go), so no OS ports are bound and the
// scenarios are deterministic under -race.

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"log"
	"math/rand/v2"
	"net/http"
	"net/http/httptest"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/dasuzuki1/kvrouter/internal/metrics"
	"github.com/dasuzuki1/kvrouter/internal/mockvllm"
	"github.com/dasuzuki1/kvrouter/internal/prefix"
	"github.com/dasuzuki1/kvrouter/internal/router"
)

const goroutineLeakTolerance = 4

// syncBuffer is a goroutine-safe bytes.Buffer used to capture http.Server error logs.
type syncBuffer struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (b *syncBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.Write(p)
}

func (b *syncBuffer) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.String()
}

// chaosCluster is a proxy fronting arbitrary (possibly misbehaving) in-memory backends.
type chaosCluster struct {
	t        *testing.T
	ids      []string
	rt       *router.Router
	ext      *prefix.Extractor
	metrics  *metrics.RouterMetrics
	proxy    *Server
	proxySrv *httptest.Server
	srvs     []*httptest.Server
	upstream *http.Transport
	client   *http.Client
	logs     *syncBuffer
	once     sync.Once
}

// newChaosCluster starts one in-memory backend per handler (replica IDs are "replica-N")
// plus a proxy configured with headerTimeout as its upstream ResponseHeaderTimeout.
func newChaosCluster(
	t *testing.T,
	handlers []http.Handler,
	rCfg router.Config,
	pCfg Config,
	headerTimeout time.Duration,
) *chaosCluster {
	t.Helper()

	dialer := newPipeDialer()
	reg := metrics.NewRegistry()
	m := metrics.NewRouterMetrics(reg)
	ext := prefix.NewExtractor(prefix.ByteChunkTokenizer{BlockSize: 32, MaxChunks: 64})
	rt := router.New(rCfg, prefix.NewPrefixStore(prefix.StoreConfig{}), m)
	logs := &syncBuffer{}

	c := &chaosCluster{t: t, rt: rt, ext: ext, metrics: m, logs: logs}

	for i, h := range handlers {
		id := fmt.Sprintf("replica-%d", i)
		ln := newPipeListener()
		host := id + ".local:80"
		dialer.register(host, ln)

		srv := httptest.NewUnstartedServer(h)
		srv.Listener = ln
		srv.Config.ErrorLog = log.New(logs, "backend "+id+": ", 0)
		srv.Start()

		rt.AddReplica(id, "http://"+host)
		c.ids = append(c.ids, id)
		c.srvs = append(c.srvs, srv)
	}

	c.upstream = &http.Transport{
		DialContext:           dialer.DialContext,
		DisableCompression:    true,
		MaxIdleConnsPerHost:   64,
		IdleConnTimeout:       30 * time.Second,
		ResponseHeaderTimeout: headerTimeout,
	}
	pCfg.Transport = c.upstream
	c.proxy = NewServer(pCfg, rt, ext, m, reg)

	proxyLn := newPipeListener()
	c.proxySrv = httptest.NewUnstartedServer(c.proxy)
	c.proxySrv.Listener = proxyLn
	c.proxySrv.Config.ErrorLog = log.New(logs, "proxy: ", 0)
	c.proxySrv.Start()

	c.client = &http.Client{
		Transport: &http.Transport{
			DialContext:        proxyLn.DialContext,
			DisableCompression: true,
		},
	}

	t.Cleanup(c.Shutdown)
	return c
}

// Shutdown tears down every listener and idle connection. It is idempotent.
func (c *chaosCluster) Shutdown() {
	c.once.Do(func() {
		c.client.CloseIdleConnections()
		c.upstream.CloseIdleConnections()
		c.proxySrv.Close()
		for _, s := range c.srvs {
			s.Close()
		}
		c.upstream.CloseIdleConnections()
	})
}

func (c *chaosCluster) post(ctx context.Context, path, body string) (*http.Response, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.proxySrv.URL+path, strings.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	return c.client.Do(req)
}

// assertNoPanics fails if any http.Server in the cluster recovered a handler panic.
func (c *chaosCluster) assertNoPanics() {
	c.t.Helper()
	if s := c.logs.String(); strings.Contains(s, "panic") {
		c.t.Fatalf("handler panic detected in server logs:\n%s", s)
	}
}

// assertInFlightZero waits for every replica's in-flight counter to drain to 0.
func (c *chaosCluster) assertInFlightZero() {
	c.t.Helper()
	eventually(c.t, 3*time.Second, func() bool {
		for _, rep := range c.rt.Replicas() {
			if rep.InFlight() != 0 {
				return false
			}
		}
		return true
	}, func() string {
		var sb strings.Builder
		for _, rep := range c.rt.Replicas() {
			fmt.Fprintf(&sb, "%s=%d ", rep.ID, rep.InFlight())
		}
		return "InFlight did not return to 0: " + sb.String()
	})
}

func eventually(t *testing.T, timeout time.Duration, cond func() bool, msg func() string) {
	t.Helper()
	deadline := time.Now().Add(timeout)
	for {
		if cond() {
			return
		}
		if time.Now().After(deadline) {
			t.Fatal(msg())
		}
		time.Sleep(5 * time.Millisecond)
	}
}

// assertNoGoroutineLeak waits for runtime.NumGoroutine() to settle to baseline+tolerance.
func assertNoGoroutineLeak(t *testing.T, baseline int) {
	t.Helper()
	var last int
	eventually(t, 5*time.Second, func() bool {
		runtime.GC()
		last = runtime.NumGoroutine()
		return last <= baseline+goroutineLeakTolerance
	}, func() string {
		buf := make([]byte, 1<<20)
		buf = buf[:runtime.Stack(buf, true)]
		return fmt.Sprintf("goroutine leak: baseline=%d now=%d (tolerance %d)\n%s",
			baseline, last, goroutineLeakTolerance, buf)
	})
}

func fastMockReplica(id string) *mockvllm.Replica {
	return mockvllm.NewReplica(mockvllm.Config{
		ID:                   id,
		MaxBlocks:            128,
		BlockSize:            32,
		MaxRunning:           64,
		MaxWaiting:           256,
		UncachedBlockLatency: 100 * time.Microsecond,
		CachedBlockLatency:   50 * time.Microsecond,
		DecodeTokenLatency:   200 * time.Microsecond,
	})
}

func chatBody(stream bool, user string) string {
	return fmt.Sprintf(
		`{"model":"llama-3","stream":%t,"max_tokens":3,"messages":[{"role":"system","content":"%s"},{"role":"user","content":%q}]}`,
		stream, strings.Repeat("shared chaos system prompt. ", 6), user)
}

const sseFrame = "data: {\"choices\":[{\"delta\":{\"content\":\"tok\"}}]}\n\n"

// crashMidSSE answers with a valid SSE response head, writes `frames` frames, then
// abruptly closes the underlying connection without a terminating chunk or [DONE].
func crashMidSSE(hits *atomic.Int64, frames int) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		_, _ = io.Copy(io.Discard, r.Body)
		conn, brw, err := w.(http.Hijacker).Hijack()
		if err != nil {
			return
		}
		_, _ = brw.WriteString("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n")
		for i := 0; i < frames; i++ {
			_, _ = fmt.Fprintf(brw, "%x\r\n%s\r\n", len(sseFrame), sseFrame)
		}
		_ = brw.Flush()
		_ = conn.Close()
	})
}

// 1. Backend writes 2 SSE frames then kills the TCP connection.
func TestChaosMidSSEReplicaCrash(t *testing.T) {
	baseline := runtime.NumGoroutine()

	var hits atomic.Int64
	c := newChaosCluster(t,
		[]http.Handler{crashMidSSE(&hits, 2), crashMidSSE(&hits, 2)},
		router.DefaultConfig(), DefaultConfig(), 5*time.Second)

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	resp, err := c.post(ctx, "/v1/chat/completions", chatBody(true, "crash me"))
	if err != nil {
		t.Fatalf("POST failed: %v", err)
	}
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200 (response was already committed)", resp.StatusCode)
	}
	if got := resp.Header.Get("X-KVRouter-Replica"); got == "" {
		t.Fatal("missing X-KVRouter-Replica header")
	}
	// The body may end with an error or a clean EOF depending on framing; either is fine.
	raw, _ := io.ReadAll(resp.Body)
	resp.Body.Close()

	if n := strings.Count(string(raw), "data: "); n != 2 {
		t.Fatalf("client received %d SSE frames, want exactly 2: %q", n, raw)
	}
	if strings.Contains(string(raw), "[DONE]") {
		t.Fatalf("unexpected [DONE] after crash: %q", raw)
	}

	// No retry once the first byte reached the client: exactly one backend attempt.
	if got := hits.Load(); got != 1 {
		t.Fatalf("backend attempts = %d, want exactly 1 (no retry after first byte)", got)
	}

	c.assertInFlightZero()
	c.assertNoPanics()

	// The proxy must remain fully functional for subsequent requests.
	req2, err := http.NewRequestWithContext(context.Background(), http.MethodGet, c.proxySrv.URL+"/healthz", nil)
	if err != nil {
		t.Fatalf("new healthz request: %v", err)
	}
	resp2, err := c.client.Do(req2)
	if err != nil {
		t.Fatalf("healthz after crash: %v", err)
	}
	resp2.Body.Close()
	if resp2.StatusCode != http.StatusOK {
		t.Fatalf("healthz status = %d, want 200", resp2.StatusCode)
	}

	c.Shutdown()
	assertNoGoroutineLeak(t, baseline)
}

// 2. Primary replica stalls past ResponseHeaderTimeout; secondary is healthy.
func TestChaosHungUpstreamHeaderTimeout(t *testing.T) {
	baseline := runtime.NumGoroutine()
	const headerTimeout = 150 * time.Millisecond

	var (
		stallID   atomic.Value // string: replica ID that hangs ("" = none)
		stallHits atomic.Int64
		stop      = make(chan struct{})
		stopOnce  sync.Once
	)
	releaseStalled := func() { stopOnce.Do(func() { close(stop) }) }
	stallID.Store("")

	handlers := make([]http.Handler, 2)
	for i := range handlers {
		id := fmt.Sprintf("replica-%d", i)
		good := fastMockReplica(id)
		handlers[i] = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			target := stallID.Load().(string)
			if target == "all" || target == id {
				stallHits.Add(1)
				select {
				case <-r.Context().Done():
				case <-stop:
				}
				return
			}
			good.ServeHTTP(w, r)
		})
	}
	c := newChaosCluster(t, handlers, router.DefaultConfig(), DefaultConfig(), headerTimeout)
	defer releaseStalled() // runs before the t.Cleanup Shutdown so stalled handlers can exit

	body := chatBody(true, "hung upstream")
	meta, err := c.ext.Extract([]byte(body))
	if err != nil {
		t.Fatalf("extract: %v", err)
	}
	primary, err := c.rt.Route(meta.Hashes, nil)
	if err != nil {
		t.Fatalf("route: %v", err)
	}
	primaryID := primary.Replica.ID
	stallID.Store(primaryID)

	t.Run("failover_to_secondary", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()

		start := time.Now()
		resp, err := c.post(ctx, "/v1/chat/completions", body)
		if err != nil {
			t.Fatalf("POST failed: %v", err)
		}
		raw, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		elapsed := time.Since(start)

		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d, want 200 via failover; body=%q", resp.StatusCode, raw)
		}
		if got := resp.Header.Get("X-KVRouter-Replica"); got == primaryID || got == "" {
			t.Fatalf("served by %q, want the healthy secondary (primary %q stalled)", got, primaryID)
		}
		if !strings.Contains(string(raw), "[DONE]") {
			t.Fatalf("secondary stream incomplete: %q", raw)
		}
		if elapsed < headerTimeout {
			t.Fatalf("returned in %v, before the %v header timeout elapsed", elapsed, headerTimeout)
		}
		if elapsed > 5*time.Second {
			t.Fatalf("failover took %v, proxy appears to hang", elapsed)
		}
		if stallHits.Load() < 1 {
			t.Fatal("stalled primary was never contacted")
		}
		c.assertInFlightZero()
	})

	t.Run("all_replicas_hung_returns_502", func(t *testing.T) {
		stallID.Store("all")
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()

		start := time.Now()
		resp, err := c.post(ctx, "/v1/chat/completions", body)
		if err != nil {
			t.Fatalf("POST failed: %v", err)
		}
		_, _ = io.Copy(io.Discard, resp.Body)
		resp.Body.Close()
		elapsed := time.Since(start)

		if resp.StatusCode != http.StatusBadGateway && resp.StatusCode != http.StatusGatewayTimeout {
			t.Fatalf("status = %d, want 502/504", resp.StatusCode)
		}
		if elapsed > 5*time.Second {
			t.Fatalf("took %v to give up, proxy appears to hang", elapsed)
		}
		c.assertInFlightZero()
	})

	c.assertNoPanics()
	releaseStalled()
	c.Shutdown()
	assertNoGoroutineLeak(t, baseline)
}

// 3. Health/draining flap continuously while streaming requests are in flight.
func TestChaosFlappingHealthChecks(t *testing.T) {
	baseline := runtime.NumGoroutine()

	handlers := make([]http.Handler, 3)
	for i := range handlers {
		handlers[i] = fastMockReplica(fmt.Sprintf("replica-%d", i))
	}
	c := newChaosCluster(t, handlers, router.DefaultConfig(), DefaultConfig(), 5*time.Second)

	var (
		stopFlap = make(chan struct{})
		flapDone = make(chan struct{})
		flips    atomic.Int64
	)
	go func() {
		defer close(flapDone)
		rng := rand.New(rand.NewPCG(1, 2))
		for {
			select {
			case <-stopFlap:
				return
			default:
			}
			rep := c.rt.Replicas()[rng.IntN(len(handlers))]
			switch rng.IntN(4) {
			case 0:
				rep.SetHealthy(false)
			case 1:
				rep.SetHealthy(true)
			case 2:
				c.rt.SetDraining(rep.ID, true)
			case 3:
				c.rt.SetDraining(rep.ID, false)
			}
			flips.Add(1)
			time.Sleep(50 * time.Microsecond)
		}
	}()

	const (
		workers      = 16
		perWorker    = 8
		requestLimit = 20 * time.Second
	)
	var (
		wg       sync.WaitGroup
		ok200    atomic.Int64
		rejected atomic.Int64
	)
	ctx, cancel := context.WithTimeout(context.Background(), requestLimit)
	defer cancel()

	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			for i := 0; i < perWorker; i++ {
				resp, err := c.post(ctx, "/v1/chat/completions", chatBody(true, fmt.Sprintf("flap-%d-%d", w, i)))
				if err != nil {
					t.Errorf("worker %d req %d transport error: %v", w, i, err)
					return
				}
				raw, rerr := io.ReadAll(resp.Body)
				resp.Body.Close()
				switch resp.StatusCode {
				case http.StatusOK:
					if rerr != nil || !strings.Contains(string(raw), "[DONE]") {
						t.Errorf("worker %d req %d truncated stream (err=%v): %q", w, i, rerr, raw)
					}
					ok200.Add(1)
				case http.StatusServiceUnavailable, http.StatusBadGateway, http.StatusTooManyRequests:
					rejected.Add(1)
				default:
					t.Errorf("worker %d req %d unexpected status %d: %q", w, i, resp.StatusCode, raw)
				}
			}
		}(w)
	}
	wg.Wait()

	close(stopFlap)
	<-flapDone

	if flips.Load() == 0 {
		t.Fatal("flapper never ran")
	}
	if ok200.Load() == 0 {
		t.Fatalf("no request succeeded (rejected=%d)", rejected.Load())
	}
	t.Logf("flips=%d ok=%d rejected=%d", flips.Load(), ok200.Load(), rejected.Load())

	// Restore the fleet and verify the proxy recovers fully.
	for _, rep := range c.rt.Replicas() {
		rep.SetHealthy(true)
		c.rt.SetDraining(rep.ID, false)
	}
	resp, err := c.post(ctx, "/v1/chat/completions", chatBody(false, "after flap"))
	if err != nil {
		t.Fatalf("post-flap request failed: %v", err)
	}
	_, _ = io.Copy(io.Discard, resp.Body)
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("post-flap status = %d, want 200", resp.StatusCode)
	}

	c.assertInFlightZero()
	c.assertNoPanics()
	c.Shutdown()
	assertNoGoroutineLeak(t, baseline)
}

// 4. All replicas report 95% KV-cache usage under burst; admission guardrail + fallback.
func TestChaosKVCacheSaturationBurst(t *testing.T) {
	baseline := runtime.NumGoroutine()

	rCfg := router.DefaultConfig()
	rCfg.MaxQueueDepth = 4
	handlers := make([]http.Handler, 3)
	for i := range handlers {
		handlers[i] = fastMockReplica(fmt.Sprintf("replica-%d", i))
	}
	c := newChaosCluster(t, handlers, rCfg, DefaultConfig(), 5*time.Second)

	setTelemetry := func(id string, kv float64, waiting int) {
		c.rt.UpdateTelemetry(id, metrics.ReplicaTelemetry{
			KVCacheUsage: kv,
			Waiting:      waiting,
			Healthy:      true,
			LastScraped:  time.Now(),
		})
	}

	type result struct {
		status   int
		replica  string
		strategy string
	}
	burst := func(n int) []result {
		ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
		defer cancel()
		results := make([]result, n)
		var wg sync.WaitGroup
		for i := 0; i < n; i++ {
			wg.Add(1)
			go func(i int) {
				defer wg.Done()
				resp, err := c.post(ctx, "/v1/chat/completions", chatBody(i%2 == 0, fmt.Sprintf("burst-%d", i)))
				if err != nil {
					t.Errorf("burst req %d: %v", i, err)
					return
				}
				_, _ = io.Copy(io.Discard, resp.Body)
				resp.Body.Close()
				results[i] = result{
					status:   resp.StatusCode,
					replica:  resp.Header.Get("X-KVRouter-Replica"),
					strategy: resp.Header.Get("X-KVRouter-Strategy"),
				}
			}(i)
		}
		wg.Wait()
		return results
	}

	// Phase A: every replica saturated -> hard admission filter rejects all, so the router
	// must degrade to the least-loaded fallback rather than fail or panic.
	for _, id := range c.ids {
		setTelemetry(id, 0.95, 0)
	}
	for i, r := range burst(48) {
		if r.status != http.StatusOK {
			t.Errorf("phase A req %d: status=%d, want 200", i, r.status)
		}
		if r.strategy != string(router.ReasonFallback) {
			t.Errorf("phase A req %d: strategy=%q, want %q", i, r.strategy, router.ReasonFallback)
		}
	}

	// Phase B: replica-2 recovers; saturated replicas may only be used via explicit fallback.
	setTelemetry("replica-2", 0.10, 0)
	var viaHealthy int
	for i, r := range burst(48) {
		if r.status != http.StatusOK {
			t.Errorf("phase B req %d: status=%d, want 200", i, r.status)
			continue
		}
		if r.replica == "replica-2" {
			viaHealthy++
		} else if r.strategy != string(router.ReasonFallback) {
			t.Errorf("phase B req %d: saturated %s admitted via %q (guardrail bypass)", i, r.replica, r.strategy)
		}
	}
	if viaHealthy == 0 {
		t.Error("phase B: spillover never reached the healthy replica")
	}

	// Phase C: saturated KV plus queues beyond MaxQueueDepth -> load shed with 429.
	for _, id := range c.ids {
		setTelemetry(id, 0.95, 10)
	}
	for i, r := range burst(24) {
		if r.status != http.StatusTooManyRequests {
			t.Errorf("phase C req %d: status=%d, want 429", i, r.status)
		}
	}

	// Phase D: recovery.
	for _, id := range c.ids {
		setTelemetry(id, 0.30, 0)
	}
	for i, r := range burst(12) {
		if r.status != http.StatusOK {
			t.Errorf("phase D req %d: status=%d, want 200", i, r.status)
		}
	}

	c.assertInFlightZero()
	c.assertNoPanics()

	c.Shutdown()
	assertNoGoroutineLeak(t, baseline)
}
