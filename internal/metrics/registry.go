package metrics

import (
	"bytes"
	"fmt"
	"io"
	"math"
	"net/http"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
)

const contentTypeText004 = "text/plain; version=0.0.4; charset=utf-8"

type metricKind string

const (
	kindCounter   metricKind = "counter"
	kindGauge     metricKind = "gauge"
	kindHistogram metricKind = "histogram"
)

type collector interface {
	metricName() string
	metricHelp() string
	metricType() metricKind
	writeSamples(w io.Writer) error
}

// Registry is a thread-safe, zero-dependency Prometheus text exposition registry.
type Registry struct {
	mu         sync.RWMutex
	collectors map[string]collector
}

// NewRegistry creates an empty Registry.
func NewRegistry() *Registry {
	return &Registry{
		collectors: make(map[string]collector),
	}
}

func (r *Registry) register(c collector) {
	r.mu.Lock()
	defer r.mu.Unlock()
	name := c.metricName()
	if _, exists := r.collectors[name]; exists {
		panic(fmt.Sprintf("metrics: duplicate metric registration: %q", name))
	}
	r.collectors[name] = c
}

// NewCounter creates and registers a Counter metric.
func (r *Registry) NewCounter(name, help string) *Counter {
	c := &Counter{
		name: name,
		help: help,
	}
	r.register(c)
	return c
}

// NewCounterVec creates and registers a labeled CounterVec metric.
func (r *Registry) NewCounterVec(name, help string, labelNames ...string) *CounterVec {
	labels := append([]string(nil), labelNames...)
	cv := &CounterVec{
		name:       name,
		help:       help,
		labelNames: labels,
		series:     make(map[string]*labeledCounter),
	}
	r.register(cv)
	return cv
}

// NewGauge creates and registers a Gauge metric.
func (r *Registry) NewGauge(name, help string) *Gauge {
	g := &Gauge{
		name: name,
		help: help,
	}
	r.register(g)
	return g
}

// NewGaugeVec creates and registers a labeled GaugeVec metric.
func (r *Registry) NewGaugeVec(name, help string, labelNames ...string) *GaugeVec {
	labels := append([]string(nil), labelNames...)
	gv := &GaugeVec{
		name:       name,
		help:       help,
		labelNames: labels,
		series:     make(map[string]*labeledGauge),
	}
	r.register(gv)
	return gv
}

// NewHistogram creates and registers a Histogram metric with the given sorted upper bounds.
func (r *Registry) NewHistogram(name, help string, buckets []float64) *Histogram {
	bounds := normalizeBuckets(buckets)
	h := &Histogram{
		name:   name,
		help:   help,
		bounds: bounds,
		counts: make([]uint64, len(bounds)+1), // last slot is +Inf overflow
	}
	r.register(h)
	return h
}

// WriteTo writes all registered metrics in deterministic Prometheus text format (version 0.0.4).
// It implements io.WriterTo.
func (r *Registry) WriteTo(w io.Writer) (int64, error) {
	r.mu.RLock()
	names := make([]string, 0, len(r.collectors))
	for name := range r.collectors {
		names = append(names, name)
	}
	sort.Strings(names)
	cols := make([]collector, len(names))
	for i, name := range names {
		cols[i] = r.collectors[name]
	}
	r.mu.RUnlock()

	cw := &countingWriter{w: w}
	for _, c := range cols {
		if _, err := fmt.Fprintf(cw, "# HELP %s %s\n", c.metricName(), escapeHelp(c.metricHelp())); err != nil {
			return cw.n, err
		}
		if _, err := fmt.Fprintf(cw, "# TYPE %s %s\n", c.metricName(), c.metricType()); err != nil {
			return cw.n, err
		}
		if err := c.writeSamples(cw); err != nil {
			return cw.n, err
		}
	}
	return cw.n, nil
}

type countingWriter struct {
	w io.Writer
	n int64
}

func (cw *countingWriter) Write(p []byte) (int, error) {
	n, err := cw.w.Write(p)
	cw.n += int64(n)
	return n, err
}

// Handler returns an http.Handler that serves the registry in Prometheus text exposition format.
func (r *Registry) Handler() http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		var buf bytes.Buffer
		if _, err := r.WriteTo(&buf); err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		w.Header().Set("Content-Type", contentTypeText004)
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(buf.Bytes())
	})
}

// Counter is a monotonically increasing float64 counter.
type Counter struct {
	name string
	help string
	bits atomic.Uint64
}

// Inc increments the counter by 1.
func (c *Counter) Inc() {
	c.Add(1)
}

// Add adds v to the counter. Negative values and NaN are ignored.
func (c *Counter) Add(v float64) {
	if v <= 0 || math.IsNaN(v) {
		return
	}
	atomicAddFloat64(&c.bits, v)
}

// Value returns the current value of the counter.
func (c *Counter) Value() float64 {
	return math.Float64frombits(c.bits.Load())
}

func (c *Counter) metricName() string     { return c.name }
func (c *Counter) metricHelp() string     { return c.help }
func (c *Counter) metricType() metricKind { return kindCounter }

func (c *Counter) writeSamples(w io.Writer) error {
	_, err := fmt.Fprintf(w, "%s %s\n", c.name, formatFloat(c.Value()))
	return err
}

type labeledCounter struct {
	labels  []string
	counter *Counter
}

// CounterVec partitions a Counter by a fixed set of label names.
type CounterVec struct {
	name       string
	help       string
	labelNames []string

	mu     sync.RWMutex
	series map[string]*labeledCounter
}

// WithLabelValues returns the Counter for the given label values, creating it if needed.
func (cv *CounterVec) WithLabelValues(vals ...string) *Counter {
	if len(vals) != len(cv.labelNames) {
		panic(fmt.Sprintf("metrics: CounterVec %q expected %d label values, got %d", cv.name, len(cv.labelNames), len(vals)))
	}
	key := encodeLabelKey(vals)

	cv.mu.RLock()
	entry, ok := cv.series[key]
	cv.mu.RUnlock()
	if ok {
		return entry.counter
	}

	cv.mu.Lock()
	defer cv.mu.Unlock()
	if entry, ok = cv.series[key]; ok {
		return entry.counter
	}
	copied := append([]string(nil), vals...)
	c := &Counter{}
	cv.series[key] = &labeledCounter{labels: copied, counter: c}
	return c
}

func (cv *CounterVec) metricName() string     { return cv.name }
func (cv *CounterVec) metricHelp() string     { return cv.help }
func (cv *CounterVec) metricType() metricKind { return kindCounter }

func (cv *CounterVec) writeSamples(w io.Writer) error {
	cv.mu.RLock()
	entries := make([]*labeledCounter, 0, len(cv.series))
	for _, e := range cv.series {
		entries = append(entries, e)
	}
	cv.mu.RUnlock()

	sort.Slice(entries, func(i, j int) bool {
		return compareStringSlices(entries[i].labels, entries[j].labels) < 0
	})

	for _, e := range entries {
		if _, err := fmt.Fprintf(w, "%s%s %s\n", cv.name, formatLabels(cv.labelNames, e.labels), formatFloat(e.counter.Value())); err != nil {
			return err
		}
	}
	return nil
}

// Gauge is a float64 metric that can arbitrarily go up and down.
type Gauge struct {
	name string
	help string
	bits atomic.Uint64
}

// Set sets the gauge to v.
func (g *Gauge) Set(v float64) {
	g.bits.Store(math.Float64bits(v))
}

// Inc increments the gauge by 1.
func (g *Gauge) Inc() {
	g.Add(1)
}

// Dec decrements the gauge by 1.
func (g *Gauge) Dec() {
	g.Add(-1)
}

// Add adds v (which may be negative) to the gauge.
func (g *Gauge) Add(v float64) {
	if v == 0 {
		return
	}
	atomicAddFloat64(&g.bits, v)
}

// Value returns the current value of the gauge.
func (g *Gauge) Value() float64 {
	return math.Float64frombits(g.bits.Load())
}

func (g *Gauge) metricName() string     { return g.name }
func (g *Gauge) metricHelp() string     { return g.help }
func (g *Gauge) metricType() metricKind { return kindGauge }

func (g *Gauge) writeSamples(w io.Writer) error {
	_, err := fmt.Fprintf(w, "%s %s\n", g.name, formatFloat(g.Value()))
	return err
}

type labeledGauge struct {
	labels []string
	gauge  *Gauge
}

// GaugeVec partitions a Gauge by a fixed set of label names.
type GaugeVec struct {
	name       string
	help       string
	labelNames []string

	mu     sync.RWMutex
	series map[string]*labeledGauge
}

// WithLabelValues returns the Gauge for the given label values, creating it if needed.
func (gv *GaugeVec) WithLabelValues(vals ...string) *Gauge {
	if len(vals) != len(gv.labelNames) {
		panic(fmt.Sprintf("metrics: GaugeVec %q expected %d label values, got %d", gv.name, len(gv.labelNames), len(vals)))
	}
	key := encodeLabelKey(vals)

	gv.mu.RLock()
	entry, ok := gv.series[key]
	gv.mu.RUnlock()
	if ok {
		return entry.gauge
	}

	gv.mu.Lock()
	defer gv.mu.Unlock()
	if entry, ok = gv.series[key]; ok {
		return entry.gauge
	}
	copied := append([]string(nil), vals...)
	g := &Gauge{}
	gv.series[key] = &labeledGauge{labels: copied, gauge: g}
	return g
}

// DeleteLabelValues removes the series matching the given label values.
func (gv *GaugeVec) DeleteLabelValues(vals ...string) {
	if len(vals) != len(gv.labelNames) {
		panic(fmt.Sprintf("metrics: GaugeVec %q expected %d label values, got %d", gv.name, len(gv.labelNames), len(vals)))
	}
	key := encodeLabelKey(vals)
	gv.mu.Lock()
	delete(gv.series, key)
	gv.mu.Unlock()
}

func (gv *GaugeVec) metricName() string     { return gv.name }
func (gv *GaugeVec) metricHelp() string     { return gv.help }
func (gv *GaugeVec) metricType() metricKind { return kindGauge }

func (gv *GaugeVec) writeSamples(w io.Writer) error {
	gv.mu.RLock()
	entries := make([]*labeledGauge, 0, len(gv.series))
	for _, e := range gv.series {
		entries = append(entries, e)
	}
	gv.mu.RUnlock()

	sort.Slice(entries, func(i, j int) bool {
		return compareStringSlices(entries[i].labels, entries[j].labels) < 0
	})

	for _, e := range entries {
		if _, err := fmt.Fprintf(w, "%s%s %s\n", gv.name, formatLabels(gv.labelNames, e.labels), formatFloat(e.gauge.Value())); err != nil {
			return err
		}
	}
	return nil
}

// Histogram samples observations into configurable cumulative buckets.
type Histogram struct {
	name   string
	help   string
	bounds []float64

	mu     sync.Mutex
	counts []uint64 // per-bucket non-cumulative counts; counts[len(bounds)] is > max bound
	sum    float64
	total  uint64
}

// Observe records a single observation in the histogram.
func (h *Histogram) Observe(v float64) {
	if math.IsNaN(v) {
		return
	}
	idx := sort.SearchFloat64s(h.bounds, v)
	h.mu.Lock()
	h.counts[idx]++
	h.sum += v
	h.total++
	h.mu.Unlock()
}

func (h *Histogram) metricName() string     { return h.name }
func (h *Histogram) metricHelp() string     { return h.help }
func (h *Histogram) metricType() metricKind { return kindHistogram }

func (h *Histogram) writeSamples(w io.Writer) error {
	h.mu.Lock()
	counts := make([]uint64, len(h.counts))
	copy(counts, h.counts)
	sum := h.sum
	total := h.total
	h.mu.Unlock()

	var cumulative uint64
	for i, bound := range h.bounds {
		cumulative += counts[i]
		if _, err := fmt.Fprintf(w, "%s_bucket{le=\"%s\"} %d\n", h.name, formatFloat(bound), cumulative); err != nil {
			return err
		}
	}
	cumulative += counts[len(h.bounds)]
	if _, err := fmt.Fprintf(w, "%s_bucket{le=\"+Inf\"} %d\n", h.name, cumulative); err != nil {
		return err
	}
	if _, err := fmt.Fprintf(w, "%s_sum %s\n", h.name, formatFloat(sum)); err != nil {
		return err
	}
	_, err := fmt.Fprintf(w, "%s_count %d\n", h.name, total)
	return err
}

func atomicAddFloat64(bits *atomic.Uint64, delta float64) {
	for {
		oldBits := bits.Load()
		newVal := math.Float64frombits(oldBits) + delta
		if bits.CompareAndSwap(oldBits, math.Float64bits(newVal)) {
			return
		}
	}
}

func normalizeBuckets(buckets []float64) []float64 {
	if len(buckets) == 0 {
		return nil
	}
	filtered := make([]float64, 0, len(buckets))
	for _, b := range buckets {
		if math.IsNaN(b) || math.IsInf(b, 1) {
			continue
		}
		filtered = append(filtered, b)
	}
	sort.Float64s(filtered)
	dedup := filtered[:0]
	for _, b := range filtered {
		if len(dedup) == 0 || dedup[len(dedup)-1] != b {
			dedup = append(dedup, b)
		}
	}
	return dedup
}

func encodeLabelKey(vals []string) string {
	var b strings.Builder
	for _, v := range vals {
		b.WriteString(strconv.Itoa(len(v)))
		b.WriteByte(':')
		b.WriteString(v)
		b.WriteByte(';')
	}
	return b.String()
}

func compareStringSlices(a, b []string) int {
	for i := 0; i < len(a) && i < len(b); i++ {
		if a[i] < b[i] {
			return -1
		}
		if a[i] > b[i] {
			return 1
		}
	}
	if len(a) < len(b) {
		return -1
	}
	if len(a) > len(b) {
		return 1
	}
	return 0
}

func formatLabels(names, vals []string) string {
	if len(names) == 0 {
		return ""
	}
	var b strings.Builder
	b.WriteByte('{')
	for i, name := range names {
		if i > 0 {
			b.WriteByte(',')
		}
		b.WriteString(name)
		b.WriteString(`="`)
		b.WriteString(escapeLabelValue(vals[i]))
		b.WriteByte('"')
	}
	b.WriteByte('}')
	return b.String()
}

func escapeHelp(s string) string {
	var b strings.Builder
	b.Grow(len(s))
	for i := 0; i < len(s); i++ {
		switch s[i] {
		case '\\':
			b.WriteString(`\\`)
		case '\n':
			b.WriteString(`\n`)
		default:
			b.WriteByte(s[i])
		}
	}
	return b.String()
}

func escapeLabelValue(s string) string {
	var b strings.Builder
	b.Grow(len(s))
	for i := 0; i < len(s); i++ {
		switch s[i] {
		case '\\':
			b.WriteString(`\\`)
		case '"':
			b.WriteString(`\"`)
		case '\n':
			b.WriteString(`\n`)
		default:
			b.WriteByte(s[i])
		}
	}
	return b.String()
}

func formatFloat(v float64) string {
	return strconv.FormatFloat(v, 'g', -1, 64)
}
