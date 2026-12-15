package main

import (
	"math/rand"
	"strings"
	"testing"
	"time"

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
		if pl.P99TTFT >= po.P99TTFT {
			t.Errorf("prefix+load P99 TTFT (%v) >= prefix-only (%v)", pl.P99TTFT, po.P99TTFT)
		}
		if pl.Errors > po.Errors {
			t.Errorf("prefix+load errors (%d) > prefix-only (%d)", pl.Errors, po.Errors)
		}
	})
}
