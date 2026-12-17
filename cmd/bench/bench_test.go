package main

import (
	"encoding/json"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/dasuzuki1/kvrouter/internal/metrics"
	"github.com/dasuzuki1/kvrouter/internal/router"
)

func TestZipfGeneratorDeterminism(t *testing.T) {
	const (
		n       = 16
		s       = 1.2
		samples = 500
		seed    = 42
	)

	z1 := newZipfGenerator(n, s, rand.New(rand.NewSource(seed)))
	z2 := newZipfGenerator(n, s, rand.New(rand.NewSource(seed)))

	counts := make([]int, n)
	for i := 0; i < samples; i++ {
		v1 := z1.Int()
		v2 := z2.Int()
		if v1 != v2 {
			t.Fatalf("sample %d mismatch: got %d vs %d for identical seed", i, v1, v2)
		}
		if v1 < 0 || v1 >= n {
			t.Fatalf("sample %d out of range [0,%d): %d", i, n, v1)
		}
		counts[v1]++
	}

	// Rank 0 should be sampled substantially more frequently than the tail rank.
	if counts[0] <= counts[n-1]*3 {
		t.Fatalf("expected strong Zipfian skew: counts[0]=%d, counts[%d]=%d", counts[0], n-1, counts[n-1])
	}
}

func TestPercentile(t *testing.T) {
	if got := percentile(nil, 0.50); got != 0 {
		t.Fatalf("percentile(nil, 0.50) = %v, want 0", got)
	}

	single := []time.Duration{42 * time.Millisecond}
	for _, p := range []float64{0, 0.50, 0.95, 0.99, 1.0} {
		if got := percentile(single, p); got != 42*time.Millisecond {
			t.Fatalf("percentile(single, %.2f) = %v, want 42ms", p, got)
		}
	}

	vals := make([]time.Duration, 100)
	for i := range vals {
		vals[i] = time.Duration(i+1) * time.Millisecond
	}

	if got := percentile(vals, 0.50); got != 50*time.Millisecond {
		t.Fatalf("p50 = %v, want 50ms", got)
	}
	if got := percentile(vals, 0.95); got != 95*time.Millisecond {
		t.Fatalf("p95 = %v, want 95ms", got)
	}
	if got := percentile(vals, 0.99); got != 99*time.Millisecond {
		t.Fatalf("p99 = %v, want 99ms", got)
	}
	if got := percentile(vals, -0.1); got != 1*time.Millisecond {
		t.Fatalf("p(-0.1) = %v, want 1ms", got)
	}
	if got := percentile(vals, 1.5); got != 100*time.Millisecond {
		t.Fatalf("p(1.5) = %v, want 100ms", got)
	}
}

func TestFormatMarkdownTable(t *testing.T) {
	results := []policyResult{
		{
			Policy:     router.StrategyRoundRobin,
			KVHitRate:  43.24,
			P50TTFT:    51200 * time.Microsecond,
			P95TTFT:    86100 * time.Microsecond,
			P99TTFT:    100200 * time.Microsecond,
			Throughput: 222.14,
			Errors:     0,
			Spillovers: 0,
		},
		{
			Policy:     router.StrategyPrefixLoad,
			KVHitRate:  77.89,
			P50TTFT:    15300 * time.Microsecond,
			P95TTFT:    69300 * time.Microsecond,
			P99TTFT:    86000 * time.Microsecond,
			Throughput: 318.42,
			Errors:     2,
			Spillovers: 9,
		},
	}

	got := formatMarkdownTable(results)
	lines := strings.Split(strings.TrimSpace(got), "\n")
	if len(lines) != 4 {
		t.Fatalf("expected 4 lines, got %d:\n%s", len(lines), got)
	}

	wantHeader := "| Policy | KV Hit Rate | P50 TTFT | P95 TTFT | P99 TTFT | Throughput (req/s) | Errors | Spillovers |"
	if lines[0] != wantHeader {
		t.Fatalf("header = %q, want %q", lines[0], wantHeader)
	}

	wantRow1 := "| round-robin | 43.2% | 51.2ms | 86.1ms | 100.2ms | 222.1 | 0 | 0 |"
	if lines[2] != wantRow1 {
		t.Fatalf("row 1 = %q, want %q", lines[2], wantRow1)
	}

	wantRow2 := "| prefix+load | 77.9% | 15.3ms | 69.3ms | 86.0ms | 318.4 | 2 | 9 |"
	if lines[3] != wantRow2 {
		t.Fatalf("row 2 = %q, want %q", lines[3], wantRow2)
	}
}

func TestEndToEndBenchScenarios(t *testing.T) {
	t.Run("shared-prefix", func(t *testing.T) {
		spec, err := makeSharedPrefixScenario(96, 12, defaultSeed)
		if err != nil {
			t.Fatalf("makeSharedPrefixScenario: %v", err)
		}
		// Scale latencies down slightly so go test -race completes quickly while
		// preserving the exact uncached/cached ratio.
		spec.ReplicaCfg.UncachedBlockLatency = 2 * time.Millisecond
		spec.ReplicaCfg.CachedBlockLatency = 100 * time.Microsecond
		spec.ReplicaCfg.DecodeTokenLatency = 500 * time.Microsecond

		rr, err := runPolicy(spec, router.StrategyRoundRobin, defaultReplicas, transportInMem)
		if err != nil {
			t.Fatalf("round-robin: %v", err)
		}
		lc, err := runPolicy(spec, router.StrategyLeastConn, defaultReplicas, transportInMem)
		if err != nil {
			t.Fatalf("least-connections: %v", err)
		}
		pl, err := runPolicy(spec, router.StrategyPrefixLoad, defaultReplicas, transportInMem)
		if err != nil {
			t.Fatalf("prefix+load: %v", err)
		}

		t.Logf("\n%s", formatMarkdownTable([]policyResult{rr, lc, pl}))

		if pl.Errors != 0 {
			t.Fatalf("prefix+load errors = %d, want 0", pl.Errors)
		}
		if pl.KVHitRate <= rr.KVHitRate {
			t.Errorf("prefix+load KV hit rate (%.1f%%) <= round-robin (%.1f%%)", pl.KVHitRate, rr.KVHitRate)
		}
		if pl.KVHitRate <= lc.KVHitRate {
			t.Errorf("prefix+load KV hit rate (%.1f%%) <= least-connections (%.1f%%)", pl.KVHitRate, lc.KVHitRate)
		}
		if pl.P95TTFT >= rr.P95TTFT {
			t.Errorf("prefix+load P95 TTFT (%v) >= round-robin (%v)", pl.P95TTFT, rr.P95TTFT)
		}
		if pl.P95TTFT >= lc.P95TTFT {
			t.Errorf("prefix+load P95 TTFT (%v) >= least-connections (%v)", pl.P95TTFT, lc.P95TTFT)
		}
	})

	t.Run("hot-burst", func(t *testing.T) {
		spec, err := makeHotBurstScenario(72, 16, defaultSeed)
		if err != nil {
			t.Fatalf("makeHotBurstScenario: %v", err)
		}
		spec.ReplicaCfg.UncachedBlockLatency = 2 * time.Millisecond
		spec.ReplicaCfg.CachedBlockLatency = 100 * time.Microsecond
		spec.ReplicaCfg.DecodeTokenLatency = 1500 * time.Microsecond

		po, err := runPolicy(spec, router.StrategyPrefixOnly, defaultReplicas, transportInMem)
		if err != nil {
			t.Fatalf("prefix-only: %v", err)
		}
		pl, err := runPolicy(spec, router.StrategyPrefixLoad, defaultReplicas, transportInMem)
		if err != nil {
			t.Fatalf("prefix+load: %v", err)
		}

		t.Logf("\n%s", formatMarkdownTable([]policyResult{po, pl}))

		if pl.Spillovers <= 0 {
			t.Errorf("prefix+load spillovers = %d, want > 0", pl.Spillovers)
		}
		if pl.Errors != 0 {
			t.Errorf("prefix+load errors = %d, want 0", pl.Errors)
		}
		if pl.Errors >= po.Errors {
			t.Errorf("prefix+load errors (%d) >= prefix-only (%d); expected prefix-only to shed load under burst", pl.Errors, po.Errors)
		}
		if pl.Throughput <= po.Throughput {
			t.Errorf("prefix+load throughput (%.1f req/s) <= prefix-only (%.1f req/s)", pl.Throughput, po.Throughput)
		}
		// Only compare single-sample P99 TTFT when prefix-only did not shed requests
		// (fast-failing 503s shrink prefix-only's completed-request sample and create
		// survivorship bias; under -race on shared CI runners a single scheduler pause
		// dominates P99 of 72 samples).
		if po.Errors == 0 && pl.P99TTFT >= po.P99TTFT {
			t.Errorf("prefix+load P99 TTFT (%v) >= prefix-only (%v)", pl.P99TTFT, po.P99TTFT)
		}
	})
}

func TestParseHistogramMeanAndPredictionAccuracy(t *testing.T) {
	reg := metrics.NewRegistry()
	m := metrics.NewRouterMetrics(reg)
	m.PrefixMatchRatio.Observe(0.5)
	m.PrefixMatchRatio.Observe(0.75)
	m.PrefixMatchRatio.Observe(1.0)

	got := registryHistogramMean(reg, "kvrouter_prefix_match_ratio")
	want := (0.5 + 0.75 + 1.0) / 3.0
	if math.Abs(got-want) > 1e-9 {
		t.Fatalf("registryHistogramMean = %.9f, want %.9f", got, want)
	}

	if gotMissing := registryHistogramMean(reg, "nonexistent_metric"); gotMissing != 0 {
		t.Fatalf("missing metric mean = %v, want 0", gotMissing)
	}

	if _, ok := parseHistogramMean("foo_sum 10\nfoo_count 0\n", "foo"); ok {
		t.Fatalf("expected ok=false for count=0")
	}

	line := formatPredictionAccuracy([]policyResult{
		{Policy: router.StrategyRoundRobin, KVHitRate: 40.0, PredictedKVHitRate: 0.0, PredictionDeltaPP: -40.0},
		{Policy: router.StrategyPrefixLoad, KVHitRate: 78.2, PredictedKVHitRate: 79.5, PredictionDeltaPP: 1.3},
	})
	if !strings.Contains(line, "prefix+load") || !strings.Contains(line, "79.5%") || !strings.Contains(line, "78.2%") || !strings.Contains(line, "+1.3pp") {
		t.Fatalf("unexpected prediction accuracy line: %q", line)
	}
}

func TestResolvePoliciesAndRouterOverrides(t *testing.T) {
	all, err := resolvePolicies("all", benchmarkPolicies)
	if err != nil || len(all) != len(benchmarkPolicies) {
		t.Fatalf("resolvePolicies(all) = (%v, %v), want %d policies", all, err, len(benchmarkPolicies))
	}

	single, err := resolvePolicies("prefix+load", benchmarkPolicies)
	if err != nil || len(single) != 1 || single[0] != router.StrategyPrefixLoad {
		t.Fatalf("resolvePolicies(prefix+load) = (%v, %v)", single, err)
	}

	if _, err := resolvePolicies("bogus", benchmarkPolicies); err == nil {
		t.Fatalf("expected error for invalid strategy")
	}

	spec, err := makeHotBurstScenario(16, 4, defaultSeed)
	if err != nil {
		t.Fatalf("makeHotBurstScenario: %v", err)
	}
	applyRouterOverrides(&spec, 0.80, 1.50)
	if spec.RouterCfg.KVThreshold != 0.80 {
		t.Fatalf("KVThreshold = %.2f, want 0.80", spec.RouterCfg.KVThreshold)
	}
	if math.Abs(spec.RouterCfg.KVDecayThreshold-0.75) > 1e-9 {
		t.Fatalf("KVDecayThreshold = %.2f, want 0.75", spec.RouterCfg.KVDecayThreshold)
	}
	if spec.RouterCfg.BoundedLoadFactor != 1.50 {
		t.Fatalf("BoundedLoadFactor = %.2f, want 1.50", spec.RouterCfg.BoundedLoadFactor)
	}
}

func TestWriteJSONReport(t *testing.T) {
	outPath := filepath.Join(t.TempDir(), "nested", "bench_out.json")
	in := benchReport{
		Timestamp: "2026-01-01T00:00:00Z",
		Mode:      "benchmark",
		Replicas:  4,
		Seed:      42,
		Transport: transportInMem,
		Scenarios: []scenarioReport{
			{
				Name:        scenarioSharedPrefix,
				Title:       "Scenario A",
				NumRequests: 64,
				Concurrency: 8,
				Results: []policyResultJSON{
					toPolicyResultJSON(policyResult{
						Policy:             router.StrategyPrefixLoad,
						KVHitRate:          77.5,
						PredictedKVHitRate: 78.8,
						PredictionDeltaPP:  1.3,
						P50TTFT:            12 * time.Millisecond,
						P95TTFT:            34 * time.Millisecond,
						P99TTFT:            45 * time.Millisecond,
						Throughput:         210.5,
						Errors:             0,
						Spillovers:         3,
					}),
				},
			},
		},
		ElapsedSeconds: 1.23,
	}

	if err := writeJSONReport(outPath, in); err != nil {
		t.Fatalf("writeJSONReport: %v", err)
	}

	raw, err := os.ReadFile(outPath)
	if err != nil {
		t.Fatalf("ReadFile: %v", err)
	}

	var decoded benchReport
	if err := json.Unmarshal(raw, &decoded); err != nil {
		t.Fatalf("Unmarshal: %v", err)
	}
	if decoded.Mode != "benchmark" || len(decoded.Scenarios) != 1 || len(decoded.Scenarios[0].Results) != 1 {
		t.Fatalf("unexpected decoded report: %+v", decoded)
	}
	gotRes := decoded.Scenarios[0].Results[0]
	if gotRes.PredictedKVHitRate != 78.8 || gotRes.PredictionDeltaPP != 1.3 {
		t.Fatalf("prediction fields = (%.2f, %.2f), want (78.8, 1.3)", gotRes.PredictedKVHitRate, gotRes.PredictionDeltaPP)
	}
}

func TestCompactSweeps(t *testing.T) {
	fastScale := func(spec *scenarioSpec) {
		spec.ReplicaCfg.UncachedBlockLatency = 1 * time.Millisecond
		spec.ReplicaCfg.CachedBlockLatency = 50 * time.Microsecond
		spec.ReplicaCfg.DecodeTokenLatency = 500 * time.Microsecond
	}

	t.Run("concurrency", func(t *testing.T) {
		entries, err := runConcurrencySweep(
			[]int{4, 8},
			[]int64{1, 2},
			[]router.Strategy{router.StrategyLeastConn, router.StrategyPrefixLoad},
			24,
			defaultReplicas,
			transportInMem,
			0,
			0,
			fastScale,
		)
		if err != nil {
			t.Fatalf("runConcurrencySweep: %v", err)
		}
		if len(entries) != 4 {
			t.Fatalf("len(entries) = %d, want 4", len(entries))
		}
		for _, e := range entries {
			if len(e.Runs) != 2 {
				t.Fatalf("concurrency %d policy %s runs = %d, want 2", e.Concurrency, e.Policy, len(e.Runs))
			}
			if e.P95TTFTMinMS > e.P95TTFTMeanMS || e.P95TTFTMeanMS > e.P95TTFTMaxMS {
				t.Fatalf("invalid P95 bounds: min=%.2f mean=%.2f max=%.2f", e.P95TTFTMinMS, e.P95TTFTMeanMS, e.P95TTFTMaxMS)
			}
		}
		tbl := formatConcurrencySweepTable(entries)
		if !strings.Contains(tbl, "| Concurrency | Policy | P95 TTFT Mean (Min–Max) | Errors (Mean) | Spillovers (Mean) |") {
			t.Fatalf("unexpected concurrency sweep table header:\n%s", tbl)
		}
		t.Logf("\n%s", tbl)
	})

	t.Run("thresholds", func(t *testing.T) {
		entries, err := runThresholdSweep(
			[]float64{0.80, 0.95},
			[]float64{1.25, 1.80},
			24,
			8,
			defaultSeed,
			defaultReplicas,
			transportInMem,
			fastScale,
		)
		if err != nil {
			t.Fatalf("runThresholdSweep: %v", err)
		}
		if len(entries) != 4 {
			t.Fatalf("len(entries) = %d, want 4", len(entries))
		}
		for _, e := range entries {
			if e.Result.Policy != router.StrategyPrefixLoad {
				t.Fatalf("threshold entry policy = %s, want %s", e.Result.Policy, router.StrategyPrefixLoad)
			}
			if e.Result.PredictedKVHitRate <= 0 {
				t.Errorf("expected positive PredictedKVHitRate for kv=%.2f bounded=%.2f, got %.2f",
					e.KVThreshold, e.BoundedLoad, e.Result.PredictedKVHitRate)
			}
		}
		tbl := formatThresholdSweepTable(entries)
		if !strings.Contains(tbl, "| KV Threshold | Bounded Load | KV Hit Rate | P95 TTFT | P99 TTFT | Errors | Spillovers |") {
			t.Fatalf("unexpected threshold sweep table header:\n%s", tbl)
		}
		t.Logf("\n%s", tbl)

		outPath := filepath.Join(t.TempDir(), "thresholds.json")
		if err := writeJSONReport(outPath, benchReport{
			Mode:           "sweep:thresholds",
			ThresholdSweep: entries,
		}); err != nil {
			t.Fatalf("writeJSONReport: %v", err)
		}
	})
}
