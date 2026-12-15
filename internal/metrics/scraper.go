package metrics

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/dasuzuki1/kvrouter/internal/clock"
)

const (
	defaultScrapeInterval = 250 * time.Millisecond
	defaultScrapeTimeout  = 2 * time.Second
	maxScrapeBodyBytes    = 4 << 20 // 4 MiB
)

// ReplicaTelemetry holds normalized runtime telemetry scraped from a backend inference replica.
type ReplicaTelemetry struct {
	Running            int
	Waiting            int
	KVCacheUsage       float64 // 0.0 to 1.0
	PrefixCacheHits    float64
	PrefixCacheQueries float64
	Healthy            bool
	LastScraped        time.Time
}

// MetricsAdapter parses a backend's Prometheus metrics stream into ReplicaTelemetry.
type MetricsAdapter interface {
	Parse(r io.Reader) (ReplicaTelemetry, error)
}

// VLLMAdapter parses Prometheus metrics exposed by vLLM servers.
type VLLMAdapter struct{}

// Parse reads vLLM Prometheus text format metrics into ReplicaTelemetry.
func (VLLMAdapter) Parse(r io.Reader) (ReplicaTelemetry, error) {
	return parsePrometheusMetrics(r, true, false)
}

// LlamaCppAdapter parses Prometheus metrics exposed by llama.cpp servers.
type LlamaCppAdapter struct{}

// Parse reads llama.cpp Prometheus text format metrics into ReplicaTelemetry.
func (LlamaCppAdapter) Parse(r io.Reader) (ReplicaTelemetry, error) {
	return parsePrometheusMetrics(r, false, true)
}

// AutoAdapter parses both vLLM and llama.cpp Prometheus metric names in a single pass.
type AutoAdapter struct{}

// Parse reads either vLLM or llama.cpp Prometheus text format metrics into ReplicaTelemetry.
func (AutoAdapter) Parse(r io.Reader) (ReplicaTelemetry, error) {
	return parsePrometheusMetrics(r, true, true)
}

func parsePrometheusMetrics(r io.Reader, acceptVLLM, acceptLlamaCpp bool) (ReplicaTelemetry, error) {
	var (
		tel        ReplicaTelemetry
		runningSum float64
		waitingSum float64
	)

	scanner := bufio.NewScanner(r)
	// Allow lines up to 1 MiB for metrics with large label sets.
	scanner.Buffer(make([]byte, 0, 64*1024), 1024*1024)

	lineNum := 0
	for scanner.Scan() {
		lineNum++
		line := strings.TrimSpace(scanner.Text())
		if line == "" || line[0] == '#' {
			continue
		}

		name, val, err := parsePrometheusLine(line)
		if err != nil {
			return ReplicaTelemetry{}, fmt.Errorf("line %d: %w", lineNum, err)
		}
		if math.IsNaN(val) || math.IsInf(val, 0) {
			continue
		}

		if acceptVLLM {
			switch name {
			case "vllm:num_requests_waiting":
				waitingSum += val
				continue
			case "vllm:num_requests_running":
				runningSum += val
				continue
			case "vllm:gpu_cache_usage_perc", "vllm:kv_cache_usage_perc":
				clamped := clampUnit(val)
				if clamped > tel.KVCacheUsage {
					tel.KVCacheUsage = clamped
				}
				continue
			case "vllm:prefix_cache_hits_total":
				tel.PrefixCacheHits += val
				continue
			case "vllm:prefix_cache_queries_total":
				tel.PrefixCacheQueries += val
				continue
			}
		}

		if acceptLlamaCpp {
			switch name {
			case "llamacpp:requests_deferred":
				waitingSum += val
				continue
			case "llamacpp:requests_processing":
				runningSum += val
				continue
			case "llamacpp:kv_cache_usage_ratio":
				clamped := clampUnit(val)
				if clamped > tel.KVCacheUsage {
					tel.KVCacheUsage = clamped
				}
				continue
			case "llamacpp:prompt_tokens_cached_total":
				tel.PrefixCacheHits += val
				continue
			case "llamacpp:prompt_tokens_total":
				tel.PrefixCacheQueries += val
				continue
			}
		}
	}

	if err := scanner.Err(); err != nil {
		return ReplicaTelemetry{}, err
	}

	tel.Running = int(math.Round(runningSum))
	tel.Waiting = int(math.Round(waitingSum))
	tel.Healthy = true
	return tel, nil
}

// parsePrometheusLine parses a single Prometheus text exposition sample line:
//
//	metric_name [{label="value",...}] value [timestamp]
func parsePrometheusLine(line string) (string, float64, error) {
	i := 0
	n := len(line)

	// Read metric name up to '{' or whitespace.
	for i < n && line[i] != '{' && line[i] != ' ' && line[i] != '\t' {
		i++
	}
	if i == 0 {
		return "", 0, errors.New("missing metric name")
	}
	name := line[:i]

	// Skip optional label block {...}, respecting quoted label values and escapes.
	if i < n && line[i] == '{' {
		i++ // consume '{'
		inQuotes := false
		escaped := false
		closed := false
		for i < n {
			ch := line[i]
			i++
			if inQuotes {
				if escaped {
					escaped = false
					continue
				}
				if ch == '\\' {
					escaped = true
					continue
				}
				if ch == '"' {
					inQuotes = false
				}
				continue
			}
			if ch == '"' {
				inQuotes = true
				continue
			}
			if ch == '}' {
				closed = true
				break
			}
		}
		if !closed {
			return "", 0, errors.New("unclosed label block")
		}
	}

	// Must have whitespace separating metric/labels from value.
	wsStart := i
	for i < n && (line[i] == ' ' || line[i] == '\t') {
		i++
	}
	if i == wsStart || i >= n {
		return "", 0, errors.New("missing metric value")
	}

	// Read value token up to optional whitespace + timestamp.
	valStart := i
	for i < n && line[i] != ' ' && line[i] != '\t' {
		i++
	}
	valStr := line[valStart:i]

	val, err := strconv.ParseFloat(valStr, 64)
	if err != nil {
		return "", 0, fmt.Errorf("invalid metric value %q: %w", valStr, err)
	}
	return name, val, nil
}

func clampUnit(v float64) float64 {
	if v < 0 {
		return 0
	}
	if v > 1 {
		return 1
	}
	return v
}

// ScrapeTarget identifies a backend replica's metrics endpoint.
type ScrapeTarget struct {
	ID         string
	MetricsURL string
}

// Scraper periodically scrapes Prometheus metrics from backend replicas.
type Scraper struct {
	mu       sync.RWMutex
	Targets  []ScrapeTarget
	Adapter  MetricsAdapter
	Interval time.Duration
	Timeout  time.Duration
	Client   *http.Client
	Clock    clock.Clock
	OnUpdate func(id string, tel ReplicaTelemetry)
}

// SetTargets replaces the scraper's target list in a thread-safe manner.
func (s *Scraper) SetTargets(targets []ScrapeTarget) {
	copied := append([]ScrapeTarget(nil), targets...)
	s.mu.Lock()
	s.Targets = copied
	s.mu.Unlock()
}

// NewScraper constructs a Scraper with sensible defaults for omitted fields.
func NewScraper(targets []ScrapeTarget, adapter MetricsAdapter, onUpdate func(id string, tel ReplicaTelemetry)) *Scraper {
	if adapter == nil {
		adapter = AutoAdapter{}
	}
	copied := append([]ScrapeTarget(nil), targets...)
	return &Scraper{
		Targets:  copied,
		Adapter:  adapter,
		Interval: defaultScrapeInterval,
		Timeout:  defaultScrapeTimeout,
		Client:   &http.Client{Timeout: defaultScrapeTimeout},
		Clock:    clock.RealClock{},
		OnUpdate: onUpdate,
	}
}

func (s *Scraper) interval() time.Duration {
	if s.Interval > 0 {
		return s.Interval
	}
	return defaultScrapeInterval
}

func (s *Scraper) timeout() time.Duration {
	if s.Timeout > 0 {
		return s.Timeout
	}
	return defaultScrapeTimeout
}

func (s *Scraper) adapter() MetricsAdapter {
	if s.Adapter != nil {
		return s.Adapter
	}
	return AutoAdapter{}
}

func (s *Scraper) clk() clock.Clock {
	if s.Clock != nil {
		return s.Clock
	}
	return clock.RealClock{}
}

func (s *Scraper) httpClient() *http.Client {
	if s.Client != nil {
		return s.Client
	}
	return &http.Client{Timeout: s.timeout()}
}

// Run scrapes all targets immediately and then on every Interval until ctx is cancelled.
// It waits for all in-flight scrape goroutines to complete before returning.
func (s *Scraper) Run(ctx context.Context) {
	if ctx.Err() != nil {
		return
	}

	client := s.httpClient()
	s.scrapeAll(ctx, client)

	ticker := time.NewTicker(s.interval())
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			s.scrapeAll(ctx, client)
		}
	}
}

// ScrapeOnce performs a single concurrent scrape pass across all configured targets.
func (s *Scraper) ScrapeOnce(ctx context.Context) {
	s.scrapeAll(ctx, s.httpClient())
}

func (s *Scraper) scrapeAll(ctx context.Context, client *http.Client) {
	s.mu.RLock()
	targets := append([]ScrapeTarget(nil), s.Targets...)
	s.mu.RUnlock()

	var wg sync.WaitGroup
	for _, target := range targets {
		if ctx.Err() != nil {
			break
		}
		wg.Add(1)
		go func(t ScrapeTarget) {
			defer wg.Done()
			tel, ok := s.scrapeTarget(ctx, client, t)
			if !ok {
				// Parent context was cancelled; skip callback.
				return
			}
			if s.OnUpdate != nil {
				s.OnUpdate(t.ID, tel)
			}
		}(target)
	}
	wg.Wait()
}

func (s *Scraper) scrapeTarget(ctx context.Context, client *http.Client, target ScrapeTarget) (ReplicaTelemetry, bool) {
	reqCtx, cancel := context.WithTimeout(ctx, s.timeout())
	defer cancel()

	now := s.clk().Now()
	unhealthy := ReplicaTelemetry{
		Healthy:     false,
		LastScraped: now,
	}

	req, err := http.NewRequestWithContext(reqCtx, http.MethodGet, target.MetricsURL, nil)
	if err != nil {
		if ctx.Err() != nil {
			return ReplicaTelemetry{}, false
		}
		return unhealthy, true
	}

	resp, err := client.Do(req)
	if err != nil {
		if ctx.Err() != nil {
			return ReplicaTelemetry{}, false
		}
		unhealthy.LastScraped = s.clk().Now()
		return unhealthy, true
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
		unhealthy.LastScraped = s.clk().Now()
		return unhealthy, true
	}

	tel, err := s.adapter().Parse(io.LimitReader(resp.Body, maxScrapeBodyBytes))
	if err != nil {
		if ctx.Err() != nil {
			return ReplicaTelemetry{}, false
		}
		unhealthy.LastScraped = s.clk().Now()
		return unhealthy, true
	}

	tel.Healthy = true
	tel.LastScraped = s.clk().Now()
	return tel, true
}
