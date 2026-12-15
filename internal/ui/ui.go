// Package ui serves an embedded, dependency-free live observability dashboard
// (GET /ui) and the JSON feed that powers it (GET /api/stats).
package ui

import (
	"bytes"
	_ "embed" // required for //go:embed of the dashboard HTML.
	"encoding/json"
	"math"
	"net/http"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/dasuzuki1/kvrouter/internal/metrics"
	"github.com/dasuzuki1/kvrouter/internal/router"
)

//go:embed assets/index.html
var indexHTML []byte

const (
	metricRequestsTotal  = "kvrouter_requests_total"
	metricRouteDecisions = "kvrouter_route_decisions_total"
	metricTTFTBucket     = "kvrouter_ttft_seconds_bucket"
)

// ReplicaStats is the per-replica view returned by GET /api/stats.
type ReplicaStats struct {
	ID            string  `json:"id"`
	URL           string  `json:"url"`
	Healthy       bool    `json:"healthy"`
	Draining      bool    `json:"draining"`
	InFlight      int64   `json:"in_flight"`
	Running       int     `json:"running"`
	Waiting       int     `json:"waiting"`
	EffectiveLoad int     `json:"effective_load"`
	KVCacheUsage  float64 `json:"kv_cache_usage"`
	PrefixHitRate float64 `json:"prefix_hit_rate"`
}

// Summary holds aggregate KPIs returned by GET /api/stats.
type Summary struct {
	TotalRequests      float64            `json:"total_requests"`
	PrefixAffinityHits float64            `json:"prefix_affinity_hits"`
	Spillovers         float64            `json:"spillovers"`
	AggregateKVHitRate float64            `json:"aggregate_kv_hit_rate"`
	TTFTP50Ms          float64            `json:"ttft_p50_ms"`
	TTFTP95Ms          float64            `json:"ttft_p95_ms"`
	TTFTP99Ms          float64            `json:"ttft_p99_ms"`
	RouteDecisions     map[string]float64 `json:"route_decisions"`
}

// StatsResponse is the JSON document served by GET /api/stats.
type StatsResponse struct {
	Strategy  string         `json:"strategy"`
	Timestamp time.Time      `json:"timestamp"`
	Replicas  []ReplicaStats `json:"replicas"`
	Summary   Summary        `json:"summary"`
}

// Handler serves the dashboard and stats endpoints. All dependencies may be nil.
type Handler struct {
	router   *router.Router
	metrics  *metrics.RouterMetrics
	registry *metrics.Registry
	strategy string
	now      func() time.Time
}

// NewHandler constructs a Handler reading live state from r, m and reg.
func NewHandler(r *router.Router, m *metrics.RouterMetrics, reg *metrics.Registry, strategy string) *Handler {
	return &Handler{router: r, metrics: m, registry: reg, strategy: strategy, now: time.Now}
}

// Register mounts GET /ui, GET /ui/ and GET /api/stats on mux.
func (h *Handler) Register(mux *http.ServeMux) {
	mux.HandleFunc("GET /ui", h.ServeUI)
	mux.HandleFunc("GET /ui/{$}", h.ServeUI)
	mux.HandleFunc("GET /api/stats", h.ServeStats)
}

// ServeUI serves the embedded dashboard HTML.
func (h *Handler) ServeUI(w http.ResponseWriter, req *http.Request) {
	if req.Method != http.MethodGet && req.Method != http.MethodHead {
		w.Header().Set("Allow", "GET, HEAD")
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	if p := req.URL.Path; p != "/ui" && p != "/ui/" {
		http.NotFound(w, req)
		return
	}
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.WriteHeader(http.StatusOK)
	if req.Method == http.MethodGet {
		_, _ = w.Write(indexHTML)
	}
}

// ServeStats serves the current StatsResponse as JSON.
func (h *Handler) ServeStats(w http.ResponseWriter, req *http.Request) {
	if req.Method != http.MethodGet && req.Method != http.MethodHead {
		w.Header().Set("Allow", "GET, HEAD")
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	body, err := json.Marshal(h.Snapshot())
	if err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(http.StatusOK)
	if req.Method == http.MethodGet {
		_, _ = w.Write(body)
	}
}

// Snapshot builds a StatsResponse from the router and metrics registry.
func (h *Handler) Snapshot() StatsResponse {
	resp := StatsResponse{
		Strategy:  h.strategy,
		Timestamp: h.now().UTC(),
		Replicas:  []ReplicaStats{},
		Summary:   Summary{RouteDecisions: map[string]float64{}},
	}

	var hits, queries float64
	if h.router != nil {
		for _, rep := range h.router.Replicas() {
			tel := rep.Telemetry()
			rs := ReplicaStats{
				ID:            rep.ID,
				URL:           rep.URL,
				Healthy:       rep.IsHealthy(),
				Draining:      rep.IsDraining(),
				InFlight:      rep.InFlight(),
				Running:       tel.Running,
				Waiting:       tel.Waiting,
				EffectiveLoad: rep.EffectiveLoad(),
				KVCacheUsage:  sanitize(tel.KVCacheUsage),
			}
			if tel.PrefixCacheQueries > 0 {
				rs.PrefixHitRate = clamp01(tel.PrefixCacheHits / tel.PrefixCacheQueries)
				hits += tel.PrefixCacheHits
				queries += tel.PrefixCacheQueries
			}
			resp.Replicas = append(resp.Replicas, rs)
		}
		sort.Slice(resp.Replicas, func(i, j int) bool { return resp.Replicas[i].ID < resp.Replicas[j].ID })
	}

	var samples []sample
	if h.registry != nil {
		var buf bytes.Buffer
		if _, err := h.registry.WriteTo(&buf); err == nil {
			samples = parseSamples(buf.String())
		}
	}

	var decisionTotal float64
	var buckets []bucket
	for _, s := range samples {
		switch s.name {
		case metricRequestsTotal:
			resp.Summary.TotalRequests += s.value
			// The "strategy" label on requests_total carries the per-request decision reason.
			if reason := s.labels["strategy"]; reason != "" {
				resp.Summary.RouteDecisions[reason] += s.value
			}
		case metricRouteDecisions:
			decisionTotal += s.value
		case metricTTFTBucket:
			if le, ok := parseLE(s.labels["le"]); ok {
				buckets = append(buckets, bucket{le: le, count: s.value})
			}
		}
	}
	if resp.Summary.TotalRequests == 0 {
		resp.Summary.TotalRequests = decisionTotal
	}

	if h.metrics != nil {
		if h.metrics.PrefixAffinityHitsTotal != nil {
			resp.Summary.PrefixAffinityHits = h.metrics.PrefixAffinityHitsTotal.Value()
		}
		if h.metrics.SpilloversTotal != nil {
			resp.Summary.Spillovers = h.metrics.SpilloversTotal.Value()
		}
	}

	switch {
	case queries > 0:
		resp.Summary.AggregateKVHitRate = clamp01(hits / queries)
	case decisionTotal > 0:
		// No backend prefix-cache counters scraped: fall back to router-side affinity hit ratio.
		resp.Summary.AggregateKVHitRate = clamp01(resp.Summary.PrefixAffinityHits / decisionTotal)
	}

	resp.Summary.TTFTP50Ms = quantileMs(buckets, 0.50)
	resp.Summary.TTFTP95Ms = quantileMs(buckets, 0.95)
	resp.Summary.TTFTP99Ms = quantileMs(buckets, 0.99)
	return resp
}

func sanitize(v float64) float64 {
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return 0
	}
	return v
}

func clamp01(v float64) float64 {
	v = sanitize(v)
	if v < 0 {
		return 0
	}
	if v > 1 {
		return 1
	}
	return v
}

// ---- Prometheus text parsing & histogram quantiles ----

type sample struct {
	name   string
	labels map[string]string
	value  float64
}

type bucket struct {
	le    float64
	count float64 // cumulative
}

func parseLE(s string) (float64, bool) {
	if s == "+Inf" {
		return math.Inf(1), true
	}
	v, err := strconv.ParseFloat(s, 64)
	return v, err == nil && !math.IsNaN(v)
}

// parseSamples parses Prometheus text exposition format, skipping comments and malformed lines.
func parseSamples(text string) []sample {
	var out []sample
	for _, line := range strings.Split(text, "\n") {
		line = strings.TrimSpace(line)
		if line == "" || line[0] == '#' {
			continue
		}
		if s, ok := parseSampleLine(line); ok {
			out = append(out, s)
		}
	}
	return out
}

func parseSampleLine(line string) (sample, bool) {
	i := strings.IndexAny(line, "{ \t")
	if i <= 0 {
		return sample{}, false
	}
	s := sample{name: line[:i], labels: map[string]string{}}
	rest := line[i:]
	if rest[0] == '{' {
		end, ok := parseLabels(rest, s.labels)
		if !ok {
			return sample{}, false
		}
		rest = rest[end:]
	}
	fields := strings.Fields(rest)
	if len(fields) == 0 {
		return sample{}, false
	}
	v, err := strconv.ParseFloat(fields[0], 64)
	if err != nil || math.IsNaN(v) {
		return sample{}, false
	}
	s.value = v
	return s, true
}

// parseLabels parses `{a="b",c="d"}` at the start of s into dst and returns the index after '}'.
func parseLabels(s string, dst map[string]string) (int, bool) {
	i := 1
	for {
		for i < len(s) && (s[i] == ' ' || s[i] == ',') {
			i++
		}
		if i >= len(s) {
			return 0, false
		}
		if s[i] == '}' {
			return i + 1, true
		}
		eq := strings.IndexByte(s[i:], '=')
		if eq < 0 {
			return 0, false
		}
		name := strings.TrimSpace(s[i : i+eq])
		i += eq + 1
		if i >= len(s) || s[i] != '"' {
			return 0, false
		}
		i++
		var val strings.Builder
		closed := false
		for i < len(s) {
			c := s[i]
			if c == '\\' && i+1 < len(s) {
				switch s[i+1] {
				case 'n':
					val.WriteByte('\n')
				default:
					val.WriteByte(s[i+1])
				}
				i += 2
				continue
			}
			if c == '"' {
				closed = true
				i++
				break
			}
			val.WriteByte(c)
			i++
		}
		if !closed {
			return 0, false
		}
		dst[name] = val.String()
	}
}

// quantileMs estimates the q-quantile (0..1) of a cumulative histogram in milliseconds using
// linear interpolation within the containing bucket (same method as PromQL histogram_quantile).
// Observations in the +Inf bucket resolve to the highest finite bound. Seconds are converted to ms.
func quantileMs(buckets []bucket, q float64) float64 {
	if len(buckets) == 0 {
		return 0
	}
	// Merge duplicate bounds (e.g. multiple series) and sort.
	merged := map[float64]float64{}
	for _, b := range buckets {
		merged[b.le] += b.count
	}
	bs := make([]bucket, 0, len(merged))
	for le, c := range merged {
		bs = append(bs, bucket{le: le, count: c})
	}
	sort.Slice(bs, func(i, j int) bool { return bs[i].le < bs[j].le })

	total := bs[len(bs)-1].count
	if total <= 0 {
		return 0
	}
	rank := q * total
	for i, b := range bs {
		if b.count < rank {
			continue
		}
		if math.IsInf(b.le, 1) {
			if i == 0 {
				return 0
			}
			return bs[i-1].le * 1000
		}
		lower, prev := 0.0, 0.0
		if i > 0 {
			lower, prev = bs[i-1].le, bs[i-1].count
		}
		if b.count == prev {
			return b.le * 1000
		}
		return (lower + (b.le-lower)*(rank-prev)/(b.count-prev)) * 1000
	}
	return 0
}
