package metrics

import (
	"bytes"
	"context"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/dasuzuki1/kvrouter/internal/clock"
)

func TestRegistryExpositionFormat(t *testing.T) {
	reg := NewRegistry()

	// Register out of alphabetical order to verify deterministic sorting.
	h := reg.NewHistogram("z_latency_seconds", "Request latency\nin seconds.", []float64{1.0, 0.1, 0.5, 0.1})
	h.Observe(0.05)
	h.Observe(0.1)
	h.Observe(0.6)
	h.Observe(2.5)
	h.Observe(math.NaN()) // ignored

	gv := reg.NewGaugeVec("m_queue_depth", "Queue depth per replica.", "replica")
	gv.WithLabelValues("r2").Set(7)
	gv.WithLabelValues("r1").Set(3)
	gv.WithLabelValues("r3").Set(99)
	gv.DeleteLabelValues("r3")

	g := reg.NewGauge("g_temperature", "Current temperature.")
	g.Set(10)
	g.Inc()
	g.Dec()
	g.Dec()
	g.Add(-2.5)
	if got := g.Value(); got != 6.5 {
		t.Fatalf("gauge value = %v, want 6.5", got)
	}

	cv := reg.NewCounterVec("b_requests_total", "Total requests.", "path", "status")
	cv.WithLabelValues("/v1/chat", "200").Add(5)
	cv.WithLabelValues("/v1/a\"b\\c\nd", "500").Inc()

	c := reg.NewCounter("a_hits_total", `Hits with \slash.`)
	c.Inc()
	c.Add(4)
	c.Add(-10) // ignored
	c.Add(math.NaN())
	if got := c.Value(); got != 5 {
		t.Fatalf("counter value = %v, want 5", got)
	}

	var buf bytes.Buffer
	if _, err := reg.WriteTo(&buf); err != nil {
		t.Fatalf("WriteTo failed: %v", err)
	}

	want := strings.Join([]string{
		`# HELP a_hits_total Hits with \\slash.`,
		`# TYPE a_hits_total counter`,
		`a_hits_total 5`,
		`# HELP b_requests_total Total requests.`,
		`# TYPE b_requests_total counter`,
		`b_requests_total{path="/v1/a\"b\\c\nd",status="500"} 1`,
		`b_requests_total{path="/v1/chat",status="200"} 5`,
		`# HELP g_temperature Current temperature.`,
		`# TYPE g_temperature gauge`,
		`g_temperature 6.5`,
		`# HELP m_queue_depth Queue depth per replica.`,
		`# TYPE m_queue_depth gauge`,
		`m_queue_depth{replica="r1"} 3`,
		`m_queue_depth{replica="r2"} 7`,
		`# HELP z_latency_seconds Request latency\nin seconds.`,
		`# TYPE z_latency_seconds histogram`,
		`z_latency_seconds_bucket{le="0.1"} 2`,
		`z_latency_seconds_bucket{le="0.5"} 2`,
		`z_latency_seconds_bucket{le="1"} 3`,
		`z_latency_seconds_bucket{le="+Inf"} 4`,
		`z_latency_seconds_sum 3.25`,
		`z_latency_seconds_count 4`,
		``,
	}, "\n")

	if got := buf.String(); got != want {
		t.Fatalf("unexpected exposition output:\n--- got ---\n%s--- want ---\n%s", got, want)
	}

	// Verify HTTP handler content-type and body.
	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodGet, "/metrics", nil)
	reg.Handler().ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200", rec.Code)
	}
	if ct := rec.Header().Get("Content-Type"); ct != "text/plain; version=0.0.4; charset=utf-8" {
		t.Fatalf("Content-Type = %q, want Prometheus 0.0.4", ct)
	}
	if rec.Body.String() != want {
		t.Fatalf("handler body mismatch")
	}
}

func TestRouterMetricsRegistration(t *testing.T) {
	reg := NewRegistry()
	rm := NewRouterMetrics(reg)

	rm.RequestsTotal.WithLabelValues("/v1/chat/completions", "200", "r1", "prefix").Inc()
	rm.PrefixAffinityHitsTotal.Inc()
	rm.SpilloversTotal.Inc()
	rm.RouteDecisionsTotal.WithLabelValues("prefix").Inc()
	rm.TTFTSeconds.Observe(0.05)
	rm.TPOTSeconds.Observe(0.02)
	rm.RoutingOverheadSeconds.Observe(0.0001)
	rm.PrefixMatchRatio.Observe(0.75)
	rm.BackendKVCacheUsage.WithLabelValues("r1").Set(0.42)
	rm.BackendQueueDepth.WithLabelValues("r1").Set(2)
	rm.InFlightRequests.WithLabelValues("r1").Set(5)

	var buf bytes.Buffer
	if _, err := reg.WriteTo(&buf); err != nil {
		t.Fatalf("WriteTo failed: %v", err)
	}
	out := buf.String()

	required := []string{
		"kvrouter_requests_total",
		"kvrouter_prefix_affinity_hits_total",
		"kvrouter_spillovers_total",
		"kvrouter_route_decisions_total",
		"kvrouter_ttft_seconds",
		"kvrouter_tpot_seconds",
		"kvrouter_routing_overhead_seconds",
		"kvrouter_prefix_match_ratio",
		"kvrouter_backend_kv_cache_usage",
		"kvrouter_backend_queue_depth",
		"kvrouter_inflight_requests",
	}
	for _, name := range required {
		if !strings.Contains(out, "# TYPE "+name+" ") {
			t.Errorf("missing metric %q in exposition output", name)
		}
	}
}

func TestRegistryConcurrency(t *testing.T) {
	reg := NewRegistry()
	rm := NewRouterMetrics(reg)

	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			replica := "r1"
			if id%2 == 0 {
				replica = "r2"
			}
			for j := 0; j < 200; j++ {
				rm.RequestsTotal.WithLabelValues("/v1/completions", "200", replica, "prefix").Inc()
				rm.PrefixAffinityHitsTotal.Inc()
				rm.TTFTSeconds.Observe(float64(j) * 0.001)
				rm.BackendQueueDepth.WithLabelValues(replica).Set(float64(j))
				if j%25 == 0 {
					_, _ = reg.WriteTo(io.Discard)
				}
			}
		}(i)
	}
	wg.Wait()

	if got := rm.PrefixAffinityHitsTotal.Value(); got != 1600 {
		t.Fatalf("PrefixAffinityHitsTotal = %v, want 1600", got)
	}
}

func TestVLLMAdapter(t *testing.T) {
	t.Run("labeled_and_scientific_notation_gpu_cache", func(t *testing.T) {
		payload := strings.Join([]string{
			`# HELP vllm:num_requests_running Number of requests currently running on GPU.`,
			`# TYPE vllm:num_requests_running gauge`,
			`vllm:num_requests_running{model_name="meta-llama/Llama-3-8B",engine="0"} 4`,
			`# HELP vllm:num_requests_waiting Number of requests waiting to be processed.`,
			`# TYPE vllm:num_requests_waiting gauge`,
			`vllm:num_requests_waiting{model_name="meta-llama/Llama-3-8B",note="has}brace\"quote"} 2.0 1700000000000`,
			`vllm:gpu_cache_usage_perc{model_name="meta-llama/Llama-3-8B"} 6.25e-01`,
			`vllm:prefix_cache_hits_total{model_name="meta-llama/Llama-3-8B"} 1.5e3`,
			`vllm:prefix_cache_queries_total{model_name="meta-llama/Llama-3-8B"} 2.0E+03`,
			`unrelated_metric{foo="bar"} 999`,
		}, "\n")

		tel, err := (VLLMAdapter{}).Parse(strings.NewReader(payload))
		if err != nil {
			t.Fatalf("Parse failed: %v", err)
		}
		if !tel.Healthy {
			t.Fatalf("Healthy = false, want true")
		}
		if tel.Running != 4 || tel.Waiting != 2 {
			t.Fatalf("Running=%d Waiting=%d, want 4, 2", tel.Running, tel.Waiting)
		}
		if math.Abs(tel.KVCacheUsage-0.625) > 1e-9 {
			t.Fatalf("KVCacheUsage = %v, want 0.625", tel.KVCacheUsage)
		}
		if tel.PrefixCacheHits != 1500 || tel.PrefixCacheQueries != 2000 {
			t.Fatalf("PrefixCache hits=%v queries=%v, want 1500, 2000", tel.PrefixCacheHits, tel.PrefixCacheQueries)
		}
	})

	t.Run("unlabeled_kv_cache_usage_perc", func(t *testing.T) {
		payload := strings.Join([]string{
			`vllm:num_requests_running 3`,
			`vllm:num_requests_waiting 1`,
			`vllm:kv_cache_usage_perc 0.85`,
			`vllm:prefix_cache_hits_total 42`,
			`vllm:prefix_cache_queries_total 100`,
		}, "\n")

		tel, err := (VLLMAdapter{}).Parse(strings.NewReader(payload))
		if err != nil {
			t.Fatalf("Parse failed: %v", err)
		}
		if tel.Running != 3 || tel.Waiting != 1 || math.Abs(tel.KVCacheUsage-0.85) > 1e-9 {
			t.Fatalf("unexpected telemetry: %+v", tel)
		}
	})

	t.Run("malformed_inputs", func(t *testing.T) {
		cases := []string{
			`vllm:num_requests_running{unclosed="label" 1`,
			`vllm:num_requests_running`,
			`vllm:num_requests_running not_a_number`,
			`<html><body>502 Bad Gateway</body></html>`,
		}
		for _, input := range cases {
			if _, err := (VLLMAdapter{}).Parse(strings.NewReader(input)); err == nil {
				t.Errorf("expected error for malformed input %q, got nil", input)
			}
		}
	})
}

func TestLlamaCppAdapter(t *testing.T) {
	payload := strings.Join([]string{
		`# HELP llamacpp:requests_processing Number of requests processing.`,
		`# TYPE llamacpp:requests_processing gauge`,
		`llamacpp:requests_processing 6`,
		`llamacpp:requests_deferred{slot="0"} 3`,
		`llamacpp:kv_cache_usage_ratio{slot="0"} 4.5e-1`,
		`llamacpp:prompt_tokens_cached_total 12000`,
		`llamacpp:prompt_tokens_total 16000`,
	}, "\n")

	tel, err := (LlamaCppAdapter{}).Parse(strings.NewReader(payload))
	if err != nil {
		t.Fatalf("Parse failed: %v", err)
	}
	if !tel.Healthy {
		t.Fatalf("Healthy = false, want true")
	}
	if tel.Running != 6 || tel.Waiting != 3 {
		t.Fatalf("Running=%d Waiting=%d, want 6, 3", tel.Running, tel.Waiting)
	}
	if math.Abs(tel.KVCacheUsage-0.45) > 1e-9 {
		t.Fatalf("KVCacheUsage = %v, want 0.45", tel.KVCacheUsage)
	}
	if tel.PrefixCacheHits != 12000 || tel.PrefixCacheQueries != 16000 {
		t.Fatalf("PrefixCache hits=%v queries=%v, want 12000, 16000", tel.PrefixCacheHits, tel.PrefixCacheQueries)
	}

	if _, err := (LlamaCppAdapter{}).Parse(strings.NewReader("llamacpp:requests_processing abc")); err == nil {
		t.Fatalf("expected error for malformed llama.cpp metric")
	}
}

func TestAutoAdapter(t *testing.T) {
	vllmPayload := "vllm:num_requests_running{engine=\"0\"} 2\nvllm:num_requests_waiting 5\nvllm:kv_cache_usage_perc{engine=\"0\"} 0.33\n"
	tel1, err := (AutoAdapter{}).Parse(strings.NewReader(vllmPayload))
	if err != nil {
		t.Fatalf("AutoAdapter vLLM failed: %v", err)
	}
	if tel1.Running != 2 || tel1.Waiting != 5 || math.Abs(tel1.KVCacheUsage-0.33) > 1e-9 {
		t.Fatalf("unexpected vLLM telemetry: %+v", tel1)
	}

	llamaPayload := "llamacpp:requests_processing 4\nllamacpp:requests_deferred 1\nllamacpp:kv_cache_usage_ratio 0.72\n"
	tel2, err := (AutoAdapter{}).Parse(strings.NewReader(llamaPayload))
	if err != nil {
		t.Fatalf("AutoAdapter llama.cpp failed: %v", err)
	}
	if tel2.Running != 4 || tel2.Waiting != 1 || math.Abs(tel2.KVCacheUsage-0.72) > 1e-9 {
		t.Fatalf("unexpected llama.cpp telemetry: %+v", tel2)
	}

	if _, err := (AutoAdapter{}).Parse(strings.NewReader("broken{a=\"b\" 1")); err == nil {
		t.Fatalf("expected error for malformed input")
	}
}

type handlerRoundTripper struct {
	handlers map[string]http.Handler
}

func (h handlerRoundTripper) RoundTrip(req *http.Request) (*http.Response, error) {
	handler, ok := h.handlers[req.URL.String()]
	if !ok {
		return nil, http.ErrServerClosed
	}
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, req)
	return rec.Result(), nil
}

func TestScraperLifecycleAndErrors(t *testing.T) {
	var failMode atomic.Bool

	okHandler := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if failMode.Load() {
			w.WriteHeader(http.StatusInternalServerError)
			_, _ = w.Write([]byte("internal error"))
			return
		}
		w.Header().Set("Content-Type", contentTypeText004)
		_, _ = io.WriteString(w, strings.Join([]string{
			`vllm:num_requests_running{engine="0"} 3`,
			`vllm:num_requests_waiting{engine="0"} 1`,
			`vllm:gpu_cache_usage_perc{engine="0"} 0.55`,
			`vllm:prefix_cache_hits_total 80`,
			`vllm:prefix_cache_queries_total 100`,
		}, "\n"))
	})

	badHandler := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, "not valid prometheus {{{")
	})

	fixedNow := time.Date(2026, 1, 2, 3, 4, 5, 0, time.UTC)
	fakeClock := clock.NewFakeClock(fixedNow)

	var (
		mu      sync.Mutex
		updates = make(map[string]ReplicaTelemetry)
		notify  = make(chan struct{}, 16)
	)

	scraper := NewScraper(
		[]ScrapeTarget{
			{ID: "replica-ok", MetricsURL: "http://replica-ok.local/metrics"},
			{ID: "replica-bad", MetricsURL: "http://replica-bad.local/metrics"},
		},
		AutoAdapter{},
		func(id string, tel ReplicaTelemetry) {
			mu.Lock()
			updates[id] = tel
			mu.Unlock()
			select {
			case notify <- struct{}{}:
			default:
			}
		},
	)
	scraper.Interval = 25 * time.Millisecond
	scraper.Timeout = 500 * time.Millisecond
	scraper.Clock = fakeClock
	scraper.Client = &http.Client{
		Transport: handlerRoundTripper{
			handlers: map[string]http.Handler{
				"http://replica-ok.local/metrics":  okHandler,
				"http://replica-bad.local/metrics": badHandler,
			},
		},
	}

	beforeGoroutines := runtime.NumGoroutine()

	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() {
		scraper.Run(ctx)
		close(done)
	}()

	// Wait for initial healthy scrape.
	deadline := time.After(2 * time.Second)
	for {
		mu.Lock()
		okTel, hasOK := updates["replica-ok"]
		badTel, hasBad := updates["replica-bad"]
		mu.Unlock()
		if hasOK && hasBad {
			if !okTel.Healthy || okTel.Running != 3 || okTel.Waiting != 1 || math.Abs(okTel.KVCacheUsage-0.55) > 1e-9 {
				t.Fatalf("unexpected okTel: %+v", okTel)
			}
			if !okTel.LastScraped.Equal(fixedNow) {
				t.Fatalf("LastScraped = %v, want %v", okTel.LastScraped, fixedNow)
			}
			if badTel.Healthy {
				t.Fatalf("expected replica-bad to be unhealthy on parse error, got %+v", badTel)
			}
			break
		}
		select {
		case <-notify:
		case <-deadline:
			t.Fatalf("timed out waiting for initial scrape updates")
		}
	}

	// Flip server to 500 and verify replica-ok becomes unhealthy.
	fakeClock.Advance(time.Second)
	failMode.Store(true)

	deadline = time.After(2 * time.Second)
	for {
		mu.Lock()
		okTel := updates["replica-ok"]
		mu.Unlock()
		if !okTel.Healthy && okTel.LastScraped.Equal(fixedNow.Add(time.Second)) {
			break
		}
		select {
		case <-notify:
		case <-deadline:
			t.Fatalf("timed out waiting for unhealthy update after HTTP 500")
		}
	}

	// Cancel context and verify clean shutdown without goroutine leaks.
	cancel()
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatalf("scraper.Run did not exit after context cancellation")
	}

	// Close idle connections so net/http transport goroutines settle.
	scraper.Client.CloseIdleConnections()
	time.Sleep(20 * time.Millisecond)

	afterGoroutines := runtime.NumGoroutine()
	if afterGoroutines > beforeGoroutines+2 {
		t.Fatalf("possible goroutine leak: before=%d after=%d", beforeGoroutines, afterGoroutines)
	}
}
