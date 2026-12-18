package router

import (
	"errors"
	"fmt"
	"math"
	"math/rand"
	"sync"
	"testing"

	"github.com/dasuzuki1/kvrouter/internal/metrics"
	"github.com/dasuzuki1/kvrouter/internal/prefix"
)

func TestHashRingDeterminismAndDistribution(t *testing.T) {
	ringA := NewHashRing(128)
	ringB := NewHashRing(128)

	ids := []string{"rep-0", "rep-1", "rep-2", "rep-3"}
	for _, id := range ids {
		ringA.Add(id)
	}
	// Add in reverse order to ringB; ring must be completely deterministic.
	for i := len(ids) - 1; i >= 0; i-- {
		ringB.Add(ids[i])
	}

	if ringA.Len() != 4 || ringB.Len() != 4 {
		t.Fatalf("expected Len() == 4, got A=%d B=%d", ringA.Len(), ringB.Len())
	}

	counts := make(map[string]int, len(ids))
	const numKeys = 10000
	for i := 0; i < numKeys; i++ {
		key := prefix.XXHash64([]byte(fmt.Sprintf("prompt-%d", i)), 0)
		a := ringA.Get(key)
		b := ringB.Get(key)
		if a != b {
			t.Fatalf("non-deterministic ring for key %d: A=%s B=%s", i, a, b)
		}
		counts[a]++
	}

	for _, id := range ids {
		share := float64(counts[id]) / float64(numKeys)
		if share < 0.15 || share > 0.35 {
			t.Errorf("unbalanced distribution for %s: %.3f (%d/%d)", id, share, counts[id], numKeys)
		}
	}
}

func TestHashRingGetNAndStability(t *testing.T) {
	ring := NewHashRing(0) // default 128
	if ring.VNodes() != DefaultVirtualNodes {
		t.Fatalf("expected default VNodes=%d, got %d", DefaultVirtualNodes, ring.VNodes())
	}
	clamped := NewHashRing(9999)
	if clamped.VNodes() != MaxVirtualNodes {
		t.Fatalf("expected clamped VNodes=%d, got %d", MaxVirtualNodes, clamped.VNodes())
	}

	if ring.Get(42) != "" {
		t.Fatalf("expected empty string on empty ring")
	}
	if got := ring.GetN(42, 3); len(got) != 0 {
		t.Fatalf("expected empty slice on empty ring, got %v", got)
	}

	ids := []string{"rep-a", "rep-b", "rep-c", "rep-d"}
	for _, id := range ids {
		ring.Add(id)
	}

	// Verify GetN returns distinct replicas in clockwise order and GetN(k, 1)[0] == Get(k).
	for i := 0; i < 200; i++ {
		key := prefix.XXHash64([]byte(fmt.Sprintf("k-%d", i)), 0)
		primary := ring.Get(key)
		order := ring.GetN(key, 10) // capped at 4
		if len(order) != 4 {
			t.Fatalf("expected 4 distinct replicas, got %d: %v", len(order), order)
		}
		if order[0] != primary {
			t.Fatalf("GetN[0]=%s != Get=%s", order[0], primary)
		}
		seen := make(map[string]bool, 4)
		for _, id := range order {
			if seen[id] {
				t.Fatalf("duplicate replica %s in GetN: %v", id, order)
			}
			seen[id] = true
		}
	}

	// Verify consistent hashing stability when removing 1 of 4 replicas.
	const sampleSize = 2000
	before := make([]string, sampleSize)
	keys := make([]uint64, sampleSize)
	for i := 0; i < sampleSize; i++ {
		keys[i] = prefix.XXHash64([]byte(fmt.Sprintf("stable-%d", i)), 0)
		before[i] = ring.Get(keys[i])
	}

	ring.Remove("rep-c")
	if ring.Len() != 3 {
		t.Fatalf("expected Len() == 3 after remove, got %d", ring.Len())
	}

	moved := 0
	for i := 0; i < sampleSize; i++ {
		after := ring.Get(keys[i])
		if after == "rep-c" {
			t.Fatalf("removed replica rep-c still returned")
		}
		if before[i] != "rep-c" && after != before[i] {
			moved++
		}
	}
	if moved != 0 {
		t.Fatalf("consistent hashing violated: %d keys not owned by removed replica moved", moved)
	}
}

func TestReplicaEffectiveLoadAndState(t *testing.T) {
	rep := NewReplica("r1", "http://127.0.0.1:8001")
	if !rep.IsHealthy() || rep.IsDraining() {
		t.Fatalf("new replica should be healthy and non-draining")
	}

	rep.UpdateTelemetry(metrics.ReplicaTelemetry{
		Running:      3,
		Waiting:      2,
		KVCacheUsage: 0.42,
		Healthy:      true,
	})
	if rep.EffectiveLoad() != 5 {
		t.Fatalf("expected EffectiveLoad=5, got %d", rep.EffectiveLoad())
	}
	if rep.QueueDepth() != 2 {
		t.Fatalf("expected QueueDepth=2, got %d", rep.QueueDepth())
	}
	if rep.KVCacheUsage() != 0.42 {
		t.Fatalf("expected KVCacheUsage=0.42, got %f", rep.KVCacheUsage())
	}

	// Local in-flight exceeds scraped running+waiting -> EffectiveLoad uses inFlight.
	for i := 0; i < 8; i++ {
		rep.IncInFlight()
	}
	if rep.InFlight() != 8 || rep.EffectiveLoad() != 8 {
		t.Fatalf("expected InFlight=8 and EffectiveLoad=8, got inFlight=%d eff=%d", rep.InFlight(), rep.EffectiveLoad())
	}

	for i := 0; i < 5; i++ {
		rep.DecInFlight()
	}
	if rep.EffectiveLoad() != 5 {
		t.Fatalf("expected EffectiveLoad back to scraped 5, got %d", rep.EffectiveLoad())
	}
}

func TestStrategyRoundRobin(t *testing.T) {
	r := New(Config{Strategy: StrategyRoundRobin}, nil, nil)
	r.AddReplica("rep-b", "http://b")
	r.AddReplica("rep-a", "http://a")
	r.AddReplica("rep-c", "http://c")

	want := []string{"rep-a", "rep-b", "rep-c", "rep-a", "rep-b", "rep-c"}
	for i, w := range want {
		dec, err := r.Route(nil, nil)
		if err != nil {
			t.Fatalf("step %d: unexpected error: %v", i, err)
		}
		if dec.Replica.ID != w {
			t.Fatalf("step %d: got %s, want %s", i, dec.Replica.ID, w)
		}
		if dec.Reason != ReasonRoundRobin {
			t.Fatalf("step %d: got reason %s, want %s", i, dec.Reason, ReasonRoundRobin)
		}
	}

	// Exclude rep-a.
	dec, err := r.Route(nil, map[string]struct{}{"rep-a": {}})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if dec.Replica.ID == "rep-a" {
		t.Fatalf("excluded replica rep-a was selected")
	}
}

func TestStrategyLeastConn(t *testing.T) {
	r := New(Config{Strategy: StrategyLeastConn}, nil, nil)
	r.AddReplica("rep-a", "http://a")
	r.AddReplica("rep-b", "http://b")
	r.AddReplica("rep-c", "http://c")

	r.UpdateTelemetry("rep-a", metrics.ReplicaTelemetry{Running: 4, Waiting: 1, Healthy: true})
	r.UpdateTelemetry("rep-b", metrics.ReplicaTelemetry{Running: 1, Waiting: 0, Healthy: true})
	r.UpdateTelemetry("rep-c", metrics.ReplicaTelemetry{Running: 2, Waiting: 1, Healthy: true})

	dec, err := r.Route(nil, nil)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if dec.Replica.ID != "rep-b" || dec.Reason != ReasonLeastConn {
		t.Fatalf("got (%s, %s), want (rep-b, %s)", dec.Replica.ID, dec.Reason, ReasonLeastConn)
	}
}

func TestStrategyPrefixOnly(t *testing.T) {
	store := prefix.NewPrefixStore(prefix.StoreConfig{})
	r := New(Config{Strategy: StrategyPrefixOnly}, store, nil)
	r.AddReplica("rep-a", "http://a")
	r.AddReplica("rep-b", "http://b")
	r.AddReplica("rep-c", "http://c")

	hashes := []uint64{1001, 2002, 3003, 4004}

	// Cold-start uses consistent hash on H_0.
	dec1, err := r.Route(hashes, nil)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if dec1.Reason != ReasonConsistentHash || dec1.MatchRatio != 0 {
		t.Fatalf("cold-start: got (%s, %.2f), want (%s, 0)", dec1.Reason, dec1.MatchRatio, ReasonConsistentHash)
	}

	// Warm rep-b with 2 chunks and rep-c with 4 chunks -> rep-c wins.
	r.RecordPrefix("rep-b", hashes[:2])
	r.RecordPrefix("rep-c", hashes)
	dec2, err := r.Route(hashes, nil)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if dec2.Replica.ID != "rep-c" || dec2.Reason != ReasonPrefixHit || dec2.MatchRatio != 1.0 {
		t.Fatalf("warm hit: got (%s, %s, %.2f), want (rep-c, %s, 1.0)", dec2.Replica.ID, dec2.Reason, dec2.MatchRatio, ReasonPrefixHit)
	}
}

func TestPrefixLoadColdStartConvergence(t *testing.T) {
	r := New(DefaultConfig(), nil, nil)
	for i := 0; i < 4; i++ {
		r.AddReplica(fmt.Sprintf("rep-%d", i), fmt.Sprintf("http://127.0.0.1:800%d", i))
	}

	hashes := []uint64{0xdeadbeefcafe0001, 0xdeadbeefcafe0002}
	first, err := r.Route(hashes, nil)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if first.Reason != ReasonConsistentHash || first.Spillover {
		t.Fatalf("expected ReasonConsistentHash without spillover, got (%s, spillover=%v)", first.Reason, first.Spillover)
	}

	for i := 0; i < 20; i++ {
		dec, err := r.Route(hashes, nil)
		if err != nil {
			t.Fatalf("iter %d: unexpected error: %v", i, err)
		}
		if dec.Replica.ID != first.Replica.ID {
			t.Fatalf("cold-start did not converge: iter %d got %s, want %s", i, dec.Replica.ID, first.Replica.ID)
		}
	}
}

func TestPrefixLoadWarmAffinity(t *testing.T) {
	r := New(DefaultConfig(), nil, nil)
	r.AddReplica("rep-0", "http://0")
	r.AddReplica("rep-1", "http://1")
	r.AddReplica("rep-2", "http://2")

	hashes := []uint64{101, 202, 303, 404}
	r.RecordPrefix("rep-2", hashes)

	dec, err := r.Route(hashes, nil)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if dec.Replica.ID != "rep-2" || dec.Reason != ReasonPrefixHit || dec.MatchRatio != 1.0 || dec.Spillover {
		t.Fatalf("got (%s, %s, %.2f, spillover=%v), want (rep-2, %s, 1.0, false)",
			dec.Replica.ID, dec.Reason, dec.MatchRatio, dec.Spillover, ReasonPrefixHit)
	}
}

func TestPrefixLoadKVThresholdSpillover(t *testing.T) {
	r := New(DefaultConfig(), nil, nil)
	r.AddReplica("rep-0", "http://0")
	r.AddReplica("rep-1", "http://1")
	r.AddReplica("rep-2", "http://2")

	hashes := []uint64{0x1234567890abcdef, 0x2234567890abcdef}
	ringOrder := r.ring.GetN(hashes[0], 3)
	primary := ringOrder[0]
	expectedSpill := ringOrder[1]

	// Warm the primary replica, then push its KV cache usage to 0.90 (>= threshold).
	r.RecordPrefix(primary, hashes)
	r.UpdateTelemetry(primary, metrics.ReplicaTelemetry{KVCacheUsage: 0.90, Healthy: true})

	dec, err := r.Route(hashes, nil)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if dec.Replica.ID != expectedSpill {
		t.Fatalf("expected deterministic ring spillover to %s, got %s (ring=%v)", expectedSpill, dec.Replica.ID, ringOrder)
	}
	if dec.Reason != ReasonLoadSpillover || !dec.Spillover {
		t.Fatalf("expected (%s, spillover=true), got (%s, spillover=%v)", ReasonLoadSpillover, dec.Reason, dec.Spillover)
	}
}

func TestPrefixLoadBoundedLoadSpillover(t *testing.T) {
	r := New(DefaultConfig(), nil, nil)
	r.AddReplica("rep-0", "http://0")
	r.AddReplica("rep-1", "http://1")
	r.AddReplica("rep-2", "http://2")

	hashes := []uint64{0xabcdef0123456789, 0xabcdef0123456790}
	ringOrder := r.ring.GetN(hashes[0], 3)
	primary := ringOrder[0]
	expectedSpill := ringOrder[1]

	// avgLoad = (10 + 0 + 0)/3 = 3.33 -> loadCap = ceil(1.25 * 3.33) = 5.
	// Primary has effLoad = 10 > 5 -> must spill to next ring replica!
	r.RecordPrefix(primary, hashes)
	r.UpdateTelemetry(primary, metrics.ReplicaTelemetry{Running: 6, Waiting: 4, KVCacheUsage: 0.30, Healthy: true})

	dec, err := r.Route(hashes, nil)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if dec.Replica.ID != expectedSpill {
		t.Fatalf("expected spillover to %s, got %s (ring=%v)", expectedSpill, dec.Replica.ID, ringOrder)
	}
	if dec.Reason != ReasonLoadSpillover || !dec.Spillover {
		t.Fatalf("expected (%s, spillover=true), got (%s, spillover=%v)", ReasonLoadSpillover, dec.Reason, dec.Spillover)
	}
}

func TestPrefixLoadColdStartSpillover(t *testing.T) {
	r := New(DefaultConfig(), nil, nil)
	r.AddReplica("rep-0", "http://0")
	r.AddReplica("rep-1", "http://1")
	r.AddReplica("rep-2", "http://2")

	hashes := []uint64{0xfeedface12345678}
	ringOrder := r.ring.GetN(hashes[0], 3)
	primary := ringOrder[0]
	expectedSpill := ringOrder[1]

	// Overload cold-start ring owner via KV cache.
	r.UpdateTelemetry(primary, metrics.ReplicaTelemetry{KVCacheUsage: 0.95, Healthy: true})

	dec, err := r.Route(hashes, nil)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if dec.Replica.ID != expectedSpill || dec.Reason != ReasonLoadSpillover || !dec.Spillover {
		t.Fatalf("got (%s, %s, spillover=%v), want (%s, %s, true)",
			dec.Replica.ID, dec.Reason, dec.Spillover, expectedSpill, ReasonLoadSpillover)
	}
}

func TestPrefixLoadAllOverloadedFallbackAndErrOverloaded(t *testing.T) {
	// Case 1: All replicas exceed KVThreshold (MaxQueueDepth disabled) -> fallback to least-loaded.
	r := New(DefaultConfig(), nil, nil)
	r.AddReplica("rep-0", "http://0")
	r.AddReplica("rep-1", "http://1")
	r.UpdateTelemetry("rep-0", metrics.ReplicaTelemetry{Running: 8, KVCacheUsage: 0.95, Healthy: true})
	r.UpdateTelemetry("rep-1", metrics.ReplicaTelemetry{Running: 2, KVCacheUsage: 0.92, Healthy: true})

	dec, err := r.Route([]uint64{1, 2}, nil)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if dec.Replica.ID != "rep-1" || dec.Reason != ReasonFallback || !dec.Spillover {
		t.Fatalf("got (%s, %s, spillover=%v), want (rep-1, %s, true)",
			dec.Replica.ID, dec.Reason, dec.Spillover, ReasonFallback)
	}

	// Case 2: MaxQueueDepth > 0 and all replicas exceed it -> ErrOverloaded.
	cfg := DefaultConfig()
	cfg.MaxQueueDepth = 5
	r2 := New(cfg, nil, nil)
	r2.AddReplica("rep-0", "http://0")
	r2.AddReplica("rep-1", "http://1")
	r2.UpdateTelemetry("rep-0", metrics.ReplicaTelemetry{Waiting: 5, KVCacheUsage: 0.2, Healthy: true})
	r2.UpdateTelemetry("rep-1", metrics.ReplicaTelemetry{Waiting: 7, KVCacheUsage: 0.2, Healthy: true})

	_, err = r2.Route([]uint64{1, 2}, nil)
	if !errors.Is(err, ErrOverloaded) {
		t.Fatalf("expected ErrOverloaded, got %v", err)
	}

	// Case 3: No healthy replicas -> ErrNoHealthyReplicas.
	r3 := New(DefaultConfig(), nil, nil)
	_, err = r3.Route([]uint64{1, 2}, nil)
	if !errors.Is(err, ErrNoHealthyReplicas) {
		t.Fatalf("expected ErrNoHealthyReplicas, got %v", err)
	}
}

func TestPrefixLoadEvictionDecayPenalty(t *testing.T) {
	r := New(DefaultConfig(), nil, nil)
	r.AddReplica("rep-a", "http://a")
	r.AddReplica("rep-b", "http://b")

	hashes := []uint64{10, 20, 30, 40, 50}
	// rep-a has 100% match ratio (5/5) but KV usage = 0.89 (above 0.85 decay threshold, below 0.90 hard cap).
	// effMatch(a) = 1.0 * (1 - (0.89 - 0.85)/(1.0 - 0.85)) = 0.7333 -> score ~ 0.55*0.7333 - 0.15*0.89 = 0.270
	// rep-b has 80% match ratio (4/5) and KV usage = 0.10 -> score ~ 0.55*0.80 - 0.15*0.10 = 0.425
	r.RecordPrefix("rep-a", hashes)
	r.RecordPrefix("rep-b", hashes[:4])
	r.UpdateTelemetry("rep-a", metrics.ReplicaTelemetry{KVCacheUsage: 0.89, Healthy: true})
	r.UpdateTelemetry("rep-b", metrics.ReplicaTelemetry{KVCacheUsage: 0.10, Healthy: true})

	dec, err := r.Route(hashes, nil)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if dec.Replica.ID != "rep-b" {
		t.Fatalf("expected eviction decay penalty to prefer rep-b over high-KV rep-a, got %s", dec.Replica.ID)
	}
	if dec.Reason != ReasonPrefixHit {
		t.Fatalf("expected ReasonPrefixHit, got %s", dec.Reason)
	}
}

func TestDrainingUnhealthyAndPrefixEviction(t *testing.T) {
	store := prefix.NewPrefixStore(prefix.StoreConfig{})
	r := New(DefaultConfig(), store, nil)
	r.AddReplica("rep-0", "http://0")
	r.AddReplica("rep-1", "http://1")

	hashes := []uint64{777, 888}
	r.RecordPrefix("rep-0", hashes)
	if store.Len() != 2 {
		t.Fatalf("expected 2 entries in PrefixStore, got %d", store.Len())
	}

	// Draining rep-0 must exclude it from routing, remove from ring, and evict its prefixes.
	r.SetDraining("rep-0", true)
	if store.Len() != 0 {
		t.Fatalf("expected PrefixStore evicted on drain, got Len=%d", store.Len())
	}
	if r.ring.Len() != 1 {
		t.Fatalf("expected ring Len=1 after drain, got %d", r.ring.Len())
	}
	dec, err := r.Route(hashes, nil)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if dec.Replica.ID != "rep-1" {
		t.Fatalf("draining replica rep-0 was selected")
	}

	// Un-drain rep-0, then mark rep-1 unhealthy via telemetry.
	r.SetDraining("rep-0", false)
	for i := 0; i < UnhealthyAfterFailures; i++ {
		r.UpdateTelemetry("rep-1", metrics.ReplicaTelemetry{Healthy: false})
	}
	dec, err = r.Route(hashes, nil)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if dec.Replica.ID != "rep-0" {
		t.Fatalf("unhealthy replica rep-1 was selected, got %s", dec.Replica.ID)
	}

	// RemoveReplica evicts prefixes and removes from pool.
	r.RecordPrefix("rep-0", hashes)
	r.RemoveReplica("rep-0")
	if store.Len() != 0 {
		t.Fatalf("expected PrefixStore evicted on RemoveReplica, got %d", store.Len())
	}
	if len(r.Replicas()) != 1 {
		t.Fatalf("expected 1 replica remaining, got %d", len(r.Replicas()))
	}
}

func TestRouterMetricsRecording(t *testing.T) {
	reg := metrics.NewRegistry()
	rm := metrics.NewRouterMetrics(reg)
	r := New(DefaultConfig(), nil, rm)
	r.AddReplica("rep-0", "http://0")
	r.AddReplica("rep-1", "http://1")

	r.UpdateTelemetry("rep-0", metrics.ReplicaTelemetry{Waiting: 3, KVCacheUsage: 0.95, Healthy: true})
	r.UpdateTelemetry("rep-1", metrics.ReplicaTelemetry{Waiting: 1, KVCacheUsage: 0.25, Healthy: true})

	if got := rm.BackendKVCacheUsage.WithLabelValues("rep-0").Value(); got != 0.95 {
		t.Fatalf("expected BackendKVCacheUsage(rep-0)=0.95, got %f", got)
	}
	if got := rm.BackendQueueDepth.WithLabelValues("rep-0").Value(); got != 3 {
		t.Fatalf("expected BackendQueueDepth(rep-0)=3, got %f", got)
	}

	hashes := []uint64{11, 22}
	r.RecordPrefix("rep-0", hashes)
	r.RecordPrefix("rep-1", hashes[:1])

	// rep-0 is overloaded (KV 0.95 >= 0.90), so routes to rep-1 (warm spillover).
	dec, err := r.Route(hashes, nil)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !dec.Spillover || dec.MatchRatio != 0.5 {
		t.Fatalf("expected spillover with 0.5 match ratio, got (spillover=%v, ratio=%.2f)", dec.Spillover, dec.MatchRatio)
	}

	if got := rm.RouteDecisionsTotal.WithLabelValues(string(StrategyPrefixLoad)).Value(); got != 1 {
		t.Fatalf("expected RouteDecisionsTotal=1, got %f", got)
	}
	if got := rm.PrefixAffinityHitsTotal.Value(); got != 1 {
		t.Fatalf("expected PrefixAffinityHitsTotal=1, got %f", got)
	}
	if got := rm.SpilloversTotal.Value(); got != 1 {
		t.Fatalf("expected SpilloversTotal=1, got %f", got)
	}
}

func TestPropertyBoundedLoadAndKVGuardrailInvariant(t *testing.T) {
	rng := rand.New(rand.NewSource(20261215))
	cfg := DefaultConfig()

	for iter := 0; iter < 2000; iter++ {
		numReplicas := 2 + rng.Intn(7) // 2..8 replicas
		r := New(cfg, nil, nil)

		loads := make([]int, numReplicas)
		kvs := make([]float64, numReplicas)
		totalLoad := 0

		for i := 0; i < numReplicas; i++ {
			id := fmt.Sprintf("rep-%d", i)
			rep := r.AddReplica(id, fmt.Sprintf("http://127.0.0.1:%d", 8000+i))
			running := rng.Intn(12)
			waiting := rng.Intn(8)
			inFlight := rng.Intn(15)
			kv := rng.Float64()

			r.UpdateTelemetry(id, metrics.ReplicaTelemetry{
				Running:      running,
				Waiting:      waiting,
				KVCacheUsage: kv,
				Healthy:      true,
			})
			for k := 0; k < inFlight; k++ {
				rep.IncInFlight()
			}

			eff := running + waiting
			if inFlight > eff {
				eff = inFlight
			}
			loads[i] = eff
			kvs[i] = kv
			totalLoad += eff
		}

		hashes := []uint64{rng.Uint64(), rng.Uint64(), rng.Uint64(), rng.Uint64()}
		// Randomly warm 0..numReplicas replicas with random prefix lengths.
		for i := 0; i < numReplicas; i++ {
			if rng.Intn(2) == 0 {
				n := 1 + rng.Intn(len(hashes))
				r.RecordPrefix(fmt.Sprintf("rep-%d", i), hashes[:n])
			}
		}

		avgLoad := float64(totalLoad) / float64(numReplicas)
		loadCap := int(math.Ceil(cfg.BoundedLoadFactor * avgLoad))
		if loadCap < cfg.MinBoundedCap {
			loadCap = cfg.MinBoundedCap
		}

		anyEligible := false
		for i := 0; i < numReplicas; i++ {
			if kvs[i] < cfg.KVThreshold && loads[i] <= loadCap {
				anyEligible = true
				break
			}
		}

		dec, err := r.Route(hashes, nil)
		if err != nil {
			t.Fatalf("iter %d: unexpected error: %v", iter, err)
		}

		if anyEligible {
			if dec.Replica.KVCacheUsage() >= cfg.KVThreshold {
				t.Fatalf("iter %d: INVARIANT VIOLATION: picked replica %s with KV=%.3f >= %.3f when eligible replica existed",
					iter, dec.Replica.ID, dec.Replica.KVCacheUsage(), cfg.KVThreshold)
			}
			if dec.Replica.EffectiveLoad() > loadCap {
				t.Fatalf("iter %d: INVARIANT VIOLATION: picked replica %s with effLoad=%d > loadCap=%d when eligible replica existed",
					iter, dec.Replica.ID, dec.Replica.EffectiveLoad(), loadCap)
			}
		} else if dec.Reason != ReasonFallback {
			t.Fatalf("iter %d: expected ReasonFallback when no replica is eligible, got %s", iter, dec.Reason)
		}
	}
}

func TestRouterConcurrentRace(t *testing.T) {
	reg := metrics.NewRegistry()
	rm := metrics.NewRouterMetrics(reg)
	r := New(DefaultConfig(), nil, rm)

	for i := 0; i < 6; i++ {
		r.AddReplica(fmt.Sprintf("rep-%d", i), fmt.Sprintf("http://127.0.0.1:%d", 9000+i))
	}

	var wg sync.WaitGroup
	const workers = 8
	const opsPerWorker = 300

	// Concurrent routers.
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func(seed int64) {
			defer wg.Done()
			rng := rand.New(rand.NewSource(seed))
			for i := 0; i < opsPerWorker; i++ {
				hashes := []uint64{uint64(rng.Intn(32)), uint64(rng.Intn(32) + 100)}
				dec, err := r.Route(hashes, nil)
				if err == nil && dec.Replica != nil {
					dec.Replica.IncInFlight()
					r.RecordPrefix(dec.Replica.ID, hashes)
					dec.Replica.DecInFlight()
				}
			}
		}(int64(w + 1))
	}

	// Concurrent telemetry updater.
	wg.Add(1)
	go func() {
		defer wg.Done()
		rng := rand.New(rand.NewSource(999))
		for i := 0; i < opsPerWorker; i++ {
			id := fmt.Sprintf("rep-%d", rng.Intn(6))
			r.UpdateTelemetry(id, metrics.ReplicaTelemetry{
				Running:      rng.Intn(10),
				Waiting:      rng.Intn(5),
				KVCacheUsage: rng.Float64(),
				Healthy:      rng.Intn(10) != 0,
			})
		}
	}()

	// Concurrent topology/drain mutator on a dynamic replica.
	wg.Add(1)
	go func() {
		defer wg.Done()
		for i := 0; i < 100; i++ {
			r.AddReplica("rep-dyn", "http://127.0.0.1:9999")
			r.SetDraining("rep-dyn", true)
			r.SetDraining("rep-dyn", false)
			r.RemoveReplica("rep-dyn")
		}
	}()

	wg.Wait()
}

func TestLeastConnFairTieBreaking(t *testing.T) {
	cfg := DefaultConfig()
	cfg.Strategy = StrategyLeastConn
	r := New(cfg, nil, nil)
	for i := 0; i < 4; i++ {
		r.AddReplica(fmt.Sprintf("rep-%d", i), fmt.Sprintf("http://127.0.0.1:%d", 8000+i))
	}

	// All replicas tied at effLoad == 0: 40 routes must split 10/10/10/10, not 40/0/0/0.
	counts := make(map[string]int, 4)
	for i := 0; i < 40; i++ {
		dec, err := r.Route(nil, nil)
		if err != nil {
			t.Fatalf("Route %d failed: %v", i, err)
		}
		if dec.Reason != ReasonLeastConn {
			t.Fatalf("got reason %s, want %s", dec.Reason, ReasonLeastConn)
		}
		counts[dec.Replica.ID]++
	}
	for i := 0; i < 4; i++ {
		id := fmt.Sprintf("rep-%d", i)
		if counts[id] != 10 {
			t.Errorf("replica %s got %d tied routes, want 10 (all counts=%v)", id, counts[id], counts)
		}
	}

	// Strictly lower-load replica must still win regardless of rotation offset.
	for i := 0; i < 4; i++ {
		running := 5
		if i == 2 {
			running = 1
		}
		r.UpdateTelemetry(fmt.Sprintf("rep-%d", i), metrics.ReplicaTelemetry{
			Running:      running,
			KVCacheUsage: 0.2,
			Healthy:      true,
		})
	}
	for i := 0; i < 8; i++ {
		dec, err := r.Route(nil, nil)
		if err != nil {
			t.Fatalf("Route failed: %v", err)
		}
		if dec.Replica.ID != "rep-2" {
			t.Fatalf("iter %d: got %s, want rep-2 (lowest load)", i, dec.Replica.ID)
		}
	}
}

func BenchmarkRoute(b *testing.B) {
	r := New(DefaultConfig(), nil, nil)
	for i := 0; i < 8; i++ {
		id := fmt.Sprintf("rep-%d", i)
		r.AddReplica(id, fmt.Sprintf("http://127.0.0.1:%d", 8000+i))
		r.UpdateTelemetry(id, metrics.ReplicaTelemetry{
			Running:      i % 4,
			Waiting:      i % 2,
			KVCacheUsage: 0.35 + float64(i)*0.05,
			Healthy:      true,
		})
	}

	warmHashes := make([]uint64, 16)
	coldHashes := make([]uint64, 16)
	for i := 0; i < 16; i++ {
		warmHashes[i] = prefix.XXHash64([]byte(fmt.Sprintf("warm-chunk-%d", i)), uint64(i))
		coldHashes[i] = prefix.XXHash64([]byte(fmt.Sprintf("cold-chunk-%d", i)), uint64(i))
	}
	r.RecordPrefix("rep-2", warmHashes)
	r.RecordPrefix("rep-5", warmHashes[:8])

	b.Run("WarmPrefixHit", func(b *testing.B) {
		b.ReportAllocs()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			_, err := r.Route(warmHashes, nil)
			if err != nil {
				b.Fatal(err)
			}
		}
	})

	b.Run("ColdStartConsistentHash", func(b *testing.B) {
		b.ReportAllocs()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			_, err := r.Route(coldHashes, nil)
			if err != nil {
				b.Fatal(err)
			}
		}
	})
}

func TestReplicaHealthDebounce(t *testing.T) {
	rep := NewReplica("r1", "http://127.0.0.1:8001")
	rep.UpdateTelemetry(metrics.ReplicaTelemetry{Running: 3, KVCacheUsage: 0.4, Healthy: true})

	for i := 1; i < UnhealthyAfterFailures; i++ {
		rep.UpdateTelemetry(metrics.ReplicaTelemetry{Healthy: false})
		if !rep.IsHealthy() {
			t.Fatalf("replica marked unhealthy after %d failure(s); want >= %d", i, UnhealthyAfterFailures)
		}
		if got := rep.Telemetry(); got.Running != 3 || got.KVCacheUsage != 0.4 {
			t.Fatalf("last good telemetry not retained during transient failure: %+v", got)
		}
	}

	rep.UpdateTelemetry(metrics.ReplicaTelemetry{Healthy: true, Running: 1})
	rep.UpdateTelemetry(metrics.ReplicaTelemetry{Healthy: false})
	if !rep.IsHealthy() {
		t.Fatalf("a successful scrape must reset the failure count")
	}

	for i := 0; i < UnhealthyAfterFailures; i++ {
		rep.UpdateTelemetry(metrics.ReplicaTelemetry{Healthy: false})
	}
	if rep.IsHealthy() {
		t.Fatalf("replica still healthy after %d consecutive failures", UnhealthyAfterFailures+1)
	}

	rep.UpdateTelemetry(metrics.ReplicaTelemetry{Healthy: true})
	if !rep.IsHealthy() {
		t.Fatalf("replica should recover on the next successful scrape")
	}
}
