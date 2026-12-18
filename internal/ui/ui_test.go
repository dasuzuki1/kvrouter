package ui

import (
	"encoding/json"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/dasuzuki1/kvrouter/internal/metrics"
	"github.com/dasuzuki1/kvrouter/internal/router"
)

func newFixture(t *testing.T) (*Handler, *router.Router, *metrics.RouterMetrics) {
	t.Helper()
	reg := metrics.NewRegistry()
	m := metrics.NewRouterMetrics(reg)
	r := router.New(router.DefaultConfig(), nil, m)
	r.AddReplica("r1", "http://10.0.0.1:8000")
	r.AddReplica("r2", "http://10.0.0.2:8000")
	r.UpdateTelemetry("r1", metrics.ReplicaTelemetry{
		Running: 3, Waiting: 2, KVCacheUsage: 0.42,
		PrefixCacheHits: 30, PrefixCacheQueries: 40, Healthy: true,
	})
	for i := 0; i < router.UnhealthyAfterFailures; i++ {
		r.UpdateTelemetry("r2", metrics.ReplicaTelemetry{
			Running: 1, Waiting: 0, KVCacheUsage: 0.9,
			PrefixCacheHits: 10, PrefixCacheQueries: 60, Healthy: false,
		})
	}
	r.SetDraining("r2", true)
	h := NewHandler(r, m, reg, "prefix+load")
	h.now = func() time.Time { return time.Date(2026, 1, 2, 3, 4, 5, 0, time.UTC) }
	return h, r, m
}

func get(t *testing.T, h http.Handler, path string) *httptest.ResponseRecorder {
	t.Helper()
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, path, nil))
	return rec
}

func mux(h *Handler) *http.ServeMux {
	m := http.NewServeMux()
	h.Register(m)
	return m
}

func TestServeUI(t *testing.T) {
	h, _, _ := newFixture(t)
	mx := mux(h)
	for _, path := range []string{"/ui", "/ui/"} {
		rec := get(t, mx, path)
		if rec.Code != http.StatusOK {
			t.Fatalf("%s: status %d", path, rec.Code)
		}
		if ct := rec.Header().Get("Content-Type"); !strings.HasPrefix(ct, "text/html") {
			t.Fatalf("%s: content-type %q", path, ct)
		}
		body := rec.Body.String()
		for _, want := range []string{"<!DOCTYPE html>", "/api/stats", "/v1/chat/completions", "X-KVRouter-Replica", "X-KVRouter-Strategy"} {
			if !strings.Contains(body, want) {
				t.Errorf("%s: dashboard missing %q", path, want)
			}
		}
		if strings.Contains(body, "https://") || strings.Contains(body, "http://") {
			t.Errorf("%s: dashboard must not reference external resources", path)
		}
	}
	if rec := get(t, mx, "/ui/other"); rec.Code != http.StatusNotFound {
		t.Errorf("/ui/other: status %d, want 404", rec.Code)
	}
	rec := httptest.NewRecorder()
	h.ServeUI(rec, httptest.NewRequest(http.MethodPost, "/ui", nil))
	if rec.Code != http.StatusMethodNotAllowed {
		t.Errorf("POST /ui: status %d, want 405", rec.Code)
	}
}

func TestServeStatsSchemaAndValues(t *testing.T) {
	h, _, m := newFixture(t)
	const ep = "/v1/chat/completions"
	m.RequestsTotal.WithLabelValues(ep, "200", "r1", "prefix_hit").Add(7)
	m.RequestsTotal.WithLabelValues(ep, "200", "r2", "prefix_hit").Add(1)
	m.RequestsTotal.WithLabelValues(ep, "200", "r1", "consistent_hash").Add(3)
	m.RequestsTotal.WithLabelValues(ep, "200", "r2", "load_spillover").Add(2)
	m.PrefixAffinityHitsTotal.Add(8)
	m.SpilloversTotal.Add(2)
	for i := 0; i < 5; i++ {
		m.TTFTSeconds.Observe(0.03)
		m.TTFTSeconds.Observe(0.2)
	}

	rec := get(t, mux(h), "/api/stats")
	if rec.Code != http.StatusOK {
		t.Fatalf("status %d", rec.Code)
	}
	if ct := rec.Header().Get("Content-Type"); ct != "application/json" {
		t.Fatalf("content-type %q", ct)
	}

	// Strict schema check: every documented key present.
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(rec.Body.Bytes(), &raw); err != nil {
		t.Fatal(err)
	}
	for _, k := range []string{"strategy", "timestamp", "replicas", "summary"} {
		if _, ok := raw[k]; !ok {
			t.Errorf("missing top-level key %q", k)
		}
	}
	var sum map[string]json.RawMessage
	_ = json.Unmarshal(raw["summary"], &sum)
	for _, k := range []string{"total_requests", "prefix_affinity_hits", "spillovers", "aggregate_kv_hit_rate",
		"ttft_p50_ms", "ttft_p95_ms", "ttft_p99_ms", "route_decisions"} {
		if _, ok := sum[k]; !ok {
			t.Errorf("missing summary key %q", k)
		}
	}
	var reps []map[string]json.RawMessage
	_ = json.Unmarshal(raw["replicas"], &reps)
	if len(reps) != 2 {
		t.Fatalf("replicas = %d, want 2", len(reps))
	}
	for _, k := range []string{"id", "url", "healthy", "draining", "in_flight", "running", "waiting",
		"effective_load", "kv_cache_usage", "prefix_hit_rate"} {
		if _, ok := reps[0][k]; !ok {
			t.Errorf("missing replica key %q", k)
		}
	}

	var got StatsResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &got); err != nil {
		t.Fatal(err)
	}
	if got.Strategy != "prefix+load" {
		t.Errorf("strategy %q", got.Strategy)
	}
	if !got.Timestamp.Equal(time.Date(2026, 1, 2, 3, 4, 5, 0, time.UTC)) {
		t.Errorf("timestamp %v", got.Timestamp)
	}

	r1, r2 := got.Replicas[0], got.Replicas[1]
	if r1.ID != "r1" || r1.URL != "http://10.0.0.1:8000" || !r1.Healthy || r1.Draining {
		t.Errorf("r1 = %+v", r1)
	}
	if r1.Running != 3 || r1.Waiting != 2 || r1.EffectiveLoad != 5 || r1.InFlight != 0 {
		t.Errorf("r1 load = %+v", r1)
	}
	approx(t, "r1.kv", r1.KVCacheUsage, 0.42, 1e-9)
	approx(t, "r1.prefix", r1.PrefixHitRate, 0.75, 1e-9)
	if r2.Healthy || !r2.Draining {
		t.Errorf("r2 = %+v", r2)
	}
	approx(t, "r2.kv", r2.KVCacheUsage, 0.9, 1e-9)

	s := got.Summary
	approx(t, "total", s.TotalRequests, 13, 0)
	approx(t, "affinity", s.PrefixAffinityHits, 8, 0)
	approx(t, "spillovers", s.Spillovers, 2, 0)
	approx(t, "agg hit", s.AggregateKVHitRate, 40.0/100.0, 1e-9)
	wantDec := map[string]float64{"prefix_hit": 8, "consistent_hash": 3, "load_spillover": 2}
	if len(s.RouteDecisions) != len(wantDec) {
		t.Errorf("route_decisions = %v", s.RouteDecisions)
	}
	for k, v := range wantDec {
		approx(t, "decision "+k, s.RouteDecisions[k], v, 0)
	}
	// 5 obs in (0.025,0.05], 5 in (0.1,0.25]; linear interpolation inside the bucket.
	approx(t, "p50", s.TTFTP50Ms, 50, 1e-6)
	approx(t, "p95", s.TTFTP95Ms, 235, 1e-6)
	approx(t, "p99", s.TTFTP99Ms, 247, 1e-6)
}

func TestStatsEmptyAndNilDeps(t *testing.T) {
	h := NewHandler(nil, nil, nil, "round-robin")
	rec := get(t, mux(h), "/api/stats")
	if rec.Code != http.StatusOK {
		t.Fatalf("status %d", rec.Code)
	}
	body := rec.Body.String()
	if !strings.Contains(body, `"replicas":[]`) || !strings.Contains(body, `"route_decisions":{}`) {
		t.Errorf("empty collections must serialize as [] / {}: %s", body)
	}
	var got StatsResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &got); err != nil {
		t.Fatal(err)
	}
	if got.Summary.TTFTP99Ms != 0 || got.Summary.AggregateKVHitRate != 0 {
		t.Errorf("summary = %+v", got.Summary)
	}
}

func TestStatsMethodNotAllowed(t *testing.T) {
	h, _, _ := newFixture(t)
	rec := httptest.NewRecorder()
	h.ServeStats(rec, httptest.NewRequest(http.MethodPost, "/api/stats", nil))
	if rec.Code != http.StatusMethodNotAllowed {
		t.Fatalf("status %d", rec.Code)
	}
}

func TestAggregateHitRateFallsBackToAffinity(t *testing.T) {
	reg := metrics.NewRegistry()
	m := metrics.NewRouterMetrics(reg)
	r := router.New(router.DefaultConfig(), nil, m)
	r.AddReplica("a", "http://a")
	m.RouteDecisionsTotal.WithLabelValues("prefix+load").Add(10)
	m.PrefixAffinityHitsTotal.Add(4)
	got := NewHandler(r, m, reg, "prefix+load").Snapshot()
	approx(t, "fallback hit rate", got.Summary.AggregateKVHitRate, 0.4, 1e-9)
	approx(t, "total from decisions", got.Summary.TotalRequests, 10, 0)
}

func TestQuantileMs(t *testing.T) {
	inf := math.Inf(1)
	cases := []struct {
		name string
		bs   []bucket
		q    float64
		want float64
	}{
		{"empty", nil, 0.5, 0},
		{"zero total", []bucket{{0.1, 0}, {inf, 0}}, 0.5, 0},
		{"first bucket from zero", []bucket{{0.1, 10}, {inf, 10}}, 0.5, 50},
		{"unsorted input", []bucket{{inf, 10}, {0.2, 10}, {0.1, 0}}, 0.5, 150},
		{"all in +Inf clamps to top finite bound", []bucket{{1, 0}, {10, 0}, {inf, 5}}, 0.99, 10000},
		{"only +Inf", []bucket{{inf, 5}}, 0.5, 0},
	}
	for _, c := range cases {
		approx(t, c.name, quantileMs(c.bs, c.q), c.want, 1e-6)
	}
}

func TestParseSamples(t *testing.T) {
	text := `# HELP x help
# TYPE x counter
x_total{a="b\"c",d="e\\f",g="h,i}"} 1.5e1
plain 3
broken{a="b" 1
bad_value 12abc
neg{le="+Inf"} -2
`
	got := parseSamples(text)
	if len(got) != 3 {
		t.Fatalf("parsed %d samples: %+v", len(got), got)
	}
	if got[0].name != "x_total" || got[0].value != 15 ||
		got[0].labels["a"] != `b"c` || got[0].labels["d"] != `e\f` || got[0].labels["g"] != "h,i}" {
		t.Errorf("sample0 = %+v", got[0])
	}
	if got[1].name != "plain" || got[1].value != 3 || got[2].labels["le"] != "+Inf" {
		t.Errorf("samples = %+v", got)
	}
}

func TestConcurrentRequestsRace(t *testing.T) {
	h, r, m := newFixture(t)
	mx := mux(h)
	var wg sync.WaitGroup
	stop := make(chan struct{})

	// Writers mutating router + metrics while readers poll.
	for w := 0; w < 4; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			for i := 0; ; i++ {
				select {
				case <-stop:
					return
				default:
				}
				rep := r.Replicas()[w%2]
				rep.IncInFlight()
				m.TTFTSeconds.Observe(float64(i%50) / 100)
				m.RequestsTotal.WithLabelValues("/v1/chat/completions", "200", rep.ID, "prefix_hit").Inc()
				m.SpilloversTotal.Inc()
				r.SetDraining("r2", i%2 == 0)
				r.UpdateTelemetry("r1", metrics.ReplicaTelemetry{Running: i % 7, Waiting: i % 3, KVCacheUsage: 0.5, Healthy: true})
				rep.DecInFlight()
			}
		}(w)
	}

	var readers sync.WaitGroup
	for i := 0; i < 16; i++ {
		readers.Add(1)
		go func() {
			defer readers.Done()
			for j := 0; j < 50; j++ {
				for _, p := range []string{"/api/stats", "/ui"} {
					rec := httptest.NewRecorder()
					mx.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, p, nil))
					if rec.Code != http.StatusOK {
						t.Errorf("%s: status %d", p, rec.Code)
						return
					}
					if p == "/api/stats" {
						var s StatsResponse
						if err := json.Unmarshal(rec.Body.Bytes(), &s); err != nil {
							t.Errorf("bad json: %v", err)
							return
						}
					}
				}
			}
		}()
	}
	readers.Wait()
	close(stop)
	wg.Wait()
}

func approx(t *testing.T, name string, got, want, tol float64) {
	t.Helper()
	if math.Abs(got-want) > tol {
		t.Errorf("%s = %v, want %v (±%v)", name, got, want, tol)
	}
}
