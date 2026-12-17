package router

import (
	"errors"
	"math"
	"sort"
	"sync"
	"sync/atomic"

	"github.com/dasuzuki1/kvrouter/internal/metrics"
	"github.com/dasuzuki1/kvrouter/internal/prefix"
)

// Strategy selects the routing algorithm used by Router.
type Strategy string

const (
	StrategyPrefixLoad Strategy = "prefix+load"
	StrategyPrefixOnly Strategy = "prefix-only"
	StrategyRoundRobin Strategy = "round-robin"
	StrategyLeastConn  Strategy = "least-connections"
)

// DecisionReason explains why a particular replica was selected by Route.
type DecisionReason string

const (
	ReasonPrefixHit      DecisionReason = "prefix_hit"
	ReasonConsistentHash DecisionReason = "consistent_hash"
	ReasonLoadSpillover  DecisionReason = "load_spillover"
	ReasonFallback       DecisionReason = "fallback"
	ReasonRoundRobin     DecisionReason = "round_robin"
	ReasonLeastConn      DecisionReason = "least_connections"
)

var (
	// ErrNoHealthyReplicas is returned when no healthy, non-draining, non-excluded replica is available.
	ErrNoHealthyReplicas = errors.New("router: no healthy replicas available")
	// ErrOverloaded is returned when MaxQueueDepth > 0 and all healthy non-draining replicas exceed it.
	ErrOverloaded = errors.New("router: all replicas overloaded")
)

// Config configures Router scoring weights, overload guardrails, and consistent hashing.
type Config struct {
	Strategy          Strategy
	WPrefix           float64
	WQueue            float64
	WKV               float64
	KVThreshold       float64
	KVDecayThreshold  float64
	BoundedLoadFactor float64
	MinBoundedCap     int
	MaxQueueDepth     int
	VirtualNodes      int
}

// DefaultConfig returns a Config populated with production defaults.
func DefaultConfig() Config {
	return Config{
		Strategy:          StrategyPrefixLoad,
		WPrefix:           0.55,
		WQueue:            0.30,
		WKV:               0.15,
		KVThreshold:       0.90,
		KVDecayThreshold:  0.85,
		BoundedLoadFactor: 1.25,
		MinBoundedCap:     2,
		MaxQueueDepth:     0,
		VirtualNodes:      DefaultVirtualNodes,
	}
}

func normalizeConfig(cfg Config) Config {
	def := DefaultConfig()
	if cfg.Strategy == "" {
		cfg.Strategy = def.Strategy
	}
	if cfg.WPrefix == 0 && cfg.WQueue == 0 && cfg.WKV == 0 {
		cfg.WPrefix = def.WPrefix
		cfg.WQueue = def.WQueue
		cfg.WKV = def.WKV
	}
	if cfg.KVThreshold <= 0 {
		cfg.KVThreshold = def.KVThreshold
	}
	if cfg.KVDecayThreshold <= 0 {
		cfg.KVDecayThreshold = def.KVDecayThreshold
	}
	if cfg.BoundedLoadFactor <= 0 {
		cfg.BoundedLoadFactor = def.BoundedLoadFactor
	}
	if cfg.MinBoundedCap <= 0 {
		cfg.MinBoundedCap = def.MinBoundedCap
	}
	if cfg.VirtualNodes <= 0 {
		cfg.VirtualNodes = def.VirtualNodes
	}
	return cfg
}

// Decision captures the outcome of a single routing call.
type Decision struct {
	Replica    *Replica
	MatchRatio float64
	Reason     DecisionReason
	Spillover  bool
}

// Router selects backend inference replicas using prefix-cache affinity,
// bounded-load consistent hashing, and KV-cache / queue-depth guardrails.
type Router struct {
	cfg     Config
	store   *prefix.PrefixStore
	ring    *HashRing
	metrics *metrics.RouterMetrics

	mu       sync.RWMutex
	replicas []*Replica // maintained sorted by ID for deterministic iteration
	byID     map[string]*Replica

	rrCounter atomic.Uint64
}

// New constructs a Router with the given Config, PrefixStore, and optional RouterMetrics.
func New(cfg Config, store *prefix.PrefixStore, m *metrics.RouterMetrics) *Router {
	cfg = normalizeConfig(cfg)
	if store == nil {
		store = prefix.NewPrefixStore(prefix.StoreConfig{})
	}
	return &Router{
		cfg:     cfg,
		store:   store,
		ring:    NewHashRing(cfg.VirtualNodes),
		metrics: m,
		byID:    make(map[string]*Replica),
	}
}

// AddReplica registers a new backend replica (or updates an existing replica's URL)
// and adds it to the consistent hash ring.
func (r *Router) AddReplica(id, rawURL string) *Replica {
	r.mu.Lock()
	if existing, ok := r.byID[id]; ok {
		existing.URL = rawURL
		draining := existing.IsDraining()
		r.mu.Unlock()
		if !draining {
			r.ring.Add(id)
		}
		return existing
	}

	rep := NewReplica(id, rawURL)
	r.byID[id] = rep
	r.replicas = append(r.replicas, rep)
	sort.Slice(r.replicas, func(i, j int) bool {
		return r.replicas[i].ID < r.replicas[j].ID
	})
	r.mu.Unlock()

	r.ring.Add(id)
	return rep
}

// RemoveReplica removes a replica from the pool and hash ring and evicts all of its
// cached prefix entries from PrefixStore.
func (r *Router) RemoveReplica(id string) {
	r.mu.Lock()
	if _, ok := r.byID[id]; !ok {
		r.mu.Unlock()
		return
	}
	delete(r.byID, id)
	for i, rep := range r.replicas {
		if rep.ID == id {
			copy(r.replicas[i:], r.replicas[i+1:])
			r.replicas[len(r.replicas)-1] = nil
			r.replicas = r.replicas[:len(r.replicas)-1]
			break
		}
	}
	r.mu.Unlock()

	r.ring.Remove(id)
	r.store.EvictReplica(id)
}

// SetDraining marks a replica as draining or active.
// When draining is true, the replica is removed from the hash ring and evicted from PrefixStore.
// When draining is false, the replica is re-added to the hash ring.
func (r *Router) SetDraining(id string, draining bool) {
	r.mu.RLock()
	rep := r.byID[id]
	r.mu.RUnlock()
	if rep == nil {
		return
	}

	rep.SetDraining(draining)
	if draining {
		r.ring.Remove(id)
		r.store.EvictReplica(id)
	} else {
		r.ring.Add(id)
	}
}

// UpdateTelemetry updates a replica's scraped telemetry and exports backend gauges if metrics are configured.
func (r *Router) UpdateTelemetry(id string, tel metrics.ReplicaTelemetry) {
	r.mu.RLock()
	rep := r.byID[id]
	r.mu.RUnlock()
	if rep == nil {
		return
	}

	rep.UpdateTelemetry(tel)
	if r.metrics != nil {
		r.metrics.BackendKVCacheUsage.WithLabelValues(id).Set(tel.KVCacheUsage)
		r.metrics.BackendQueueDepth.WithLabelValues(id).Set(float64(tel.Waiting))
	}
}

// Replicas returns a snapshot slice of all registered replicas sorted by ID.
func (r *Router) Replicas() []*Replica {
	r.mu.RLock()
	out := make([]*Replica, len(r.replicas))
	copy(out, r.replicas)
	r.mu.RUnlock()
	return out
}

// Strategy returns the configured routing strategy.
func (r *Router) Strategy() Strategy {
	return r.cfg.Strategy
}

// RecordPrefix records prefix chunk hashes as cached on replicaID.
func (r *Router) RecordPrefix(replicaID string, hashes []uint64) {
	r.store.Record(replicaID, hashes)
}

// Route selects a backend replica according to the configured Strategy, prefix hashes,
// and optional exclusion set (e.g. replicas that already failed on a retry attempt).
func (r *Router) Route(hashes []uint64, exclude map[string]struct{}) (Decision, error) {
	r.mu.RLock()
	candidates := make([]replicaSnapshot, 0, len(r.replicas))
	for _, rep := range r.replicas {
		if len(exclude) > 0 {
			if _, excluded := exclude[rep.ID]; excluded {
				continue
			}
		}
		effLoad, kvUsage, queueDepth, healthy, draining := rep.snapshot()
		if !healthy || draining {
			continue
		}
		candidates = append(candidates, replicaSnapshot{
			rep:        rep,
			effLoad:    effLoad,
			kvUsage:    kvUsage,
			queueDepth: queueDepth,
		})
	}
	r.mu.RUnlock()

	if len(candidates) == 0 {
		return Decision{}, ErrNoHealthyReplicas
	}

	var (
		dec Decision
		err error
	)

	switch r.cfg.Strategy {
	case StrategyRoundRobin:
		dec, err = r.routeRoundRobin(candidates)
	case StrategyLeastConn:
		dec, err = r.routeLeastConn(candidates)
	case StrategyPrefixOnly:
		dec, err = r.routePrefixOnly(candidates, hashes)
	case StrategyPrefixLoad:
		dec, err = r.routePrefixLoad(candidates, hashes)
	default:
		dec, err = r.routePrefixLoad(candidates, hashes)
	}

	if err != nil {
		return Decision{}, err
	}

	r.recordDecisionMetrics(dec)
	return dec, nil
}

func (r *Router) routeRoundRobin(candidates []replicaSnapshot) (Decision, error) {
	if r.allQueueOverloaded(candidates) {
		return Decision{}, ErrOverloaded
	}
	idx := r.rrCounter.Add(1) - 1
	chosen := candidates[idx%uint64(len(candidates))]
	return Decision{
		Replica: chosen.rep,
		Reason:  ReasonRoundRobin,
	}, nil
}

func (r *Router) routeLeastConn(candidates []replicaSnapshot) (Decision, error) {
	if r.allQueueOverloaded(candidates) {
		return Decision{}, ErrOverloaded
	}
	best := r.pickLeastLoaded(candidates, false, false)
	return Decision{
		Replica: best.rep,
		Reason:  ReasonLeastConn,
	}, nil
}

// pickLeastLoaded selects the replica with the lowest effLoad (and optionally
// lowest kvUsage on equal effLoad), rotating the starting offset via rrCounter
// so equal-load ties distribute evenly instead of biasing toward candidates[0].
func (r *Router) pickLeastLoaded(candidates []replicaSnapshot, eligibleOnly, breakByKV bool) replicaSnapshot {
	n := len(candidates)
	start := int((r.rrCounter.Add(1) - 1) % uint64(n))
	bestIdx := -1
	for offset := 0; offset < n; offset++ {
		idx := (start + offset) % n
		c := candidates[idx]
		if eligibleOnly && !c.eligible {
			continue
		}
		if bestIdx == -1 ||
			c.effLoad < candidates[bestIdx].effLoad ||
			(breakByKV && c.effLoad == candidates[bestIdx].effLoad && c.kvUsage < candidates[bestIdx].kvUsage) {
			bestIdx = idx
		}
	}
	return candidates[bestIdx]
}

func (r *Router) routePrefixOnly(candidates []replicaSnapshot, hashes []uint64) (Decision, error) {
	if r.allQueueOverloaded(candidates) {
		return Decision{}, ErrOverloaded
	}

	if len(hashes) > 0 {
		matches := r.store.Match(hashes)
		if len(matches) > 0 {
			bestIdx := -1
			bestLen := 0
			for i := range candidates {
				mLen := matches[candidates[i].rep.ID]
				if mLen <= 0 {
					continue
				}
				if bestIdx == -1 || mLen > bestLen || (mLen == bestLen && candidates[i].effLoad < candidates[bestIdx].effLoad) {
					bestIdx = i
					bestLen = mLen
				}
			}
			if bestIdx != -1 {
				return Decision{
					Replica:    candidates[bestIdx].rep,
					MatchRatio: float64(bestLen) / float64(len(hashes)),
					Reason:     ReasonPrefixHit,
				}, nil
			}
		}

		// Cold-start consistent hash on H_0.
		if chosen, ok := r.firstOnRing(hashes[0], candidates, false); ok {
			return Decision{
				Replica: chosen.rep,
				Reason:  ReasonConsistentHash,
			}, nil
		}
	}

	best := r.pickLeastLoaded(candidates, false, false)
	return Decision{
		Replica: best.rep,
		Reason:  ReasonConsistentHash,
	}, nil
}

func (r *Router) routePrefixLoad(candidates []replicaSnapshot, hashes []uint64) (Decision, error) {
	// 1. Compute average effective load and bounded load cap.
	totalLoad := 0
	for i := range candidates {
		totalLoad += candidates[i].effLoad
	}
	avgLoad := float64(totalLoad) / float64(len(candidates))
	loadCap := int(math.Ceil(r.cfg.BoundedLoadFactor * avgLoad))
	if loadCap < r.cfg.MinBoundedCap {
		loadCap = r.cfg.MinBoundedCap
	}

	// 2. Match prefix hashes in PrefixStore.
	var matches map[string]int
	if len(hashes) > 0 {
		matches = r.store.Match(hashes)
		invLen := 1.0 / float64(len(hashes))
		for i := range candidates {
			if mLen := matches[candidates[i].rep.ID]; mLen > 0 {
				candidates[i].matchRatio = float64(mLen) * invLen
			}
		}
	}

	// 3. Hard admission filter.
	eligibleCount := 0
	for i := range candidates {
		c := &candidates[i]
		withinKV := c.kvUsage < r.cfg.KVThreshold
		withinLoad := c.effLoad <= loadCap
		withinQueue := r.cfg.MaxQueueDepth <= 0 || c.queueDepth < r.cfg.MaxQueueDepth
		if withinKV && withinLoad && withinQueue {
			c.eligible = true
			eligibleCount++
		}
	}

	// Compute ring order once for H_0 (used for primary cold-start owner, spillover, and tie-breaking).
	var ringOrder []string
	if len(hashes) > 0 {
		ringOrder = r.ring.GetN(hashes[0], r.ring.Len())
	}

	// 4. Determine whether the primary affinity replica was filtered out due to overload.
	primaryWarmIdx := -1
	for i := range candidates {
		if candidates[i].matchRatio <= 0 {
			continue
		}
		if primaryWarmIdx == -1 ||
			candidates[i].matchRatio > candidates[primaryWarmIdx].matchRatio ||
			(candidates[i].matchRatio == candidates[primaryWarmIdx].matchRatio && candidates[i].effLoad < candidates[primaryWarmIdx].effLoad) {
			primaryWarmIdx = i
		}
	}

	spilledOver := false
	if primaryWarmIdx != -1 {
		if !candidates[primaryWarmIdx].eligible {
			spilledOver = true
		}
	} else if len(ringOrder) > 0 {
		if primaryRing, ok := firstInRingOrder(ringOrder, candidates, false); ok && !primaryRing.eligible {
			spilledOver = true
		}
	}

	// 5. If no replicas pass the admission filter:
	if eligibleCount == 0 {
		if r.allQueueOverloaded(candidates) {
			return Decision{}, ErrOverloaded
		}
		best := r.pickLeastLoaded(candidates, false, true)
		return Decision{
			Replica:    best.rep,
			MatchRatio: best.matchRatio,
			Reason:     ReasonFallback,
			Spillover:  true,
		}, nil
	}

	// Check whether any eligible replica has a warm prefix match.
	hasWarmEligible := false
	maxEligibleLoad := 1
	for i := range candidates {
		if !candidates[i].eligible {
			continue
		}
		if candidates[i].matchRatio > 0 {
			hasWarmEligible = true
		}
		if candidates[i].effLoad > maxEligibleLoad {
			maxEligibleLoad = candidates[i].effLoad
		}
	}

	// 6 & 7. Warm eligible scoring with eviction decay penalty.
	if hasWarmEligible {
		var ringRank map[string]int
		if len(ringOrder) > 0 {
			ringRank = make(map[string]int, len(ringOrder))
			for idx, id := range ringOrder {
				ringRank[id] = idx
			}
		}

		bestIdx := -1
		bestScore := math.Inf(-1)
		invMaxLoad := 1.0 / float64(maxEligibleLoad)

		for i := range candidates {
			c := candidates[i]
			if !c.eligible {
				continue
			}

			effMatch := c.matchRatio
			if effMatch > 0 && c.kvUsage > r.cfg.KVDecayThreshold {
				denom := 1.0 - r.cfg.KVDecayThreshold
				if denom <= 0 {
					effMatch = 0
				} else {
					decay := 1.0 - (c.kvUsage-r.cfg.KVDecayThreshold)/denom
					if decay < 0 {
						decay = 0
					}
					effMatch *= decay
				}
			}

			score := r.cfg.WPrefix*effMatch -
				r.cfg.WQueue*(float64(c.effLoad)*invMaxLoad) -
				r.cfg.WKV*c.kvUsage

			if bestIdx == -1 || score > bestScore {
				bestIdx = i
				bestScore = score
			} else if score == bestScore {
				if tieBreakBetter(c.rep.ID, candidates[bestIdx].rep.ID, ringRank) {
					bestIdx = i
				}
			}
		}

		chosen := candidates[bestIdx]
		reason := ReasonPrefixHit
		if spilledOver {
			reason = ReasonLoadSpillover
		}
		return Decision{
			Replica:    chosen.rep,
			MatchRatio: chosen.matchRatio,
			Reason:     reason,
			Spillover:  spilledOver,
		}, nil
	}

	// 8. Cold-start (or hot-prefix spillover when no other eligible replica is warm):
	// pick the first eligible replica in clockwise consistent hash ring order for H_0.
	reason := ReasonConsistentHash
	if spilledOver {
		reason = ReasonLoadSpillover
	}
	if len(ringOrder) > 0 {
		if chosen, ok := firstInRingOrder(ringOrder, candidates, true); ok {
			return Decision{
				Replica:    chosen.rep,
				MatchRatio: chosen.matchRatio,
				Reason:     reason,
				Spillover:  spilledOver,
			}, nil
		}
	}

	// Fallback when len(hashes) == 0 or ring has no matching eligible replica: least-loaded eligible.
	chosen := r.pickLeastLoaded(candidates, true, false)
	return Decision{
		Replica:    chosen.rep,
		MatchRatio: chosen.matchRatio,
		Reason:     reason,
		Spillover:  spilledOver,
	}, nil
}

func (r *Router) allQueueOverloaded(candidates []replicaSnapshot) bool {
	if r.cfg.MaxQueueDepth <= 0 {
		return false
	}
	for i := range candidates {
		if candidates[i].queueDepth < r.cfg.MaxQueueDepth {
			return false
		}
	}
	return true
}

func (r *Router) firstOnRing(key uint64, candidates []replicaSnapshot, eligibleOnly bool) (replicaSnapshot, bool) {
	ringOrder := r.ring.GetN(key, r.ring.Len())
	return firstInRingOrder(ringOrder, candidates, eligibleOnly)
}

func firstInRingOrder(ringOrder []string, candidates []replicaSnapshot, eligibleOnly bool) (replicaSnapshot, bool) {
	for _, id := range ringOrder {
		for i := range candidates {
			if candidates[i].rep.ID == id {
				if eligibleOnly && !candidates[i].eligible {
					break
				}
				return candidates[i], true
			}
		}
	}
	return replicaSnapshot{}, false
}

func tieBreakBetter(candidateID, currentBestID string, ringRank map[string]int) bool {
	if len(ringRank) > 0 {
		rCand, okCand := ringRank[candidateID]
		rBest, okBest := ringRank[currentBestID]
		if okCand && okBest && rCand != rBest {
			return rCand < rBest
		}
		if okCand != okBest {
			return okCand
		}
	}
	return candidateID < currentBestID
}

func (r *Router) recordDecisionMetrics(dec Decision) {
	if r.metrics == nil {
		return
	}
	r.metrics.RouteDecisionsTotal.WithLabelValues(string(r.cfg.Strategy)).Inc()
	r.metrics.PrefixMatchRatio.Observe(dec.MatchRatio)
	if dec.MatchRatio > 0 {
		r.metrics.PrefixAffinityHitsTotal.Inc()
	}
	if dec.Spillover {
		r.metrics.SpilloversTotal.Inc()
	}
}
