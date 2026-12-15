package prefix

import (
	"sync"
	"sync/atomic"
	"time"

	"github.com/dasuzuki1/kvrouter/internal/clock"
)

const (
	numShards         = 64
	shardMask         = numShards - 1
	DefaultMaxEntries = 100_000
	DefaultTTL        = 5 * time.Minute
)

// StoreConfig configures a PrefixStore.
type StoreConfig struct {
	// MaxEntries is the strict upper bound on total (hash, replicaID) entries across all shards.
	// Defaults to DefaultMaxEntries (100,000) if <= 0.
	MaxEntries int
	// TTL is how long an entry remains valid after its last Record.
	// Defaults to DefaultTTL (5 minutes) if <= 0.
	TTL time.Duration
	// Clock supplies wall-clock timestamps. Defaults to clock.RealClock{} if nil.
	Clock clock.Clock
}

// PrefixStore is a 64-way sharded, TTL-aware, LRU-bounded index mapping
// chained prefix chunk hashes to the replicas that have cached them.
type PrefixStore struct {
	shards     [numShards]prefixShard
	maxEntries int
	ttl        time.Duration
	clock      clock.Clock
	total      atomic.Int64

	// smallCap is true only when maxEntries < numShards; in that edge case,
	// smallCapMu serializes global eviction across shards so any hash can be
	// stored while strictly maintaining Len() <= maxEntries.
	smallCap   bool
	smallCapMu sync.Mutex
}

type prefixShard struct {
	mu         sync.Mutex
	maxEntries int
	count      int
	byHash     map[uint64]map[string]*lruEntry
	byReplica  map[string]*lruEntry
	head       *lruEntry // MRU
	tail       *lruEntry // LRU
}

type lruEntry struct {
	hash      uint64
	replicaID string
	lastSeen  time.Time

	prev *lruEntry
	next *lruEntry

	repPrev *lruEntry
	repNext *lruEntry
}

// NewPrefixStore creates a new sharded PrefixStore with the given configuration.
func NewPrefixStore(cfg StoreConfig) *PrefixStore {
	maxEntries := cfg.MaxEntries
	if maxEntries <= 0 {
		maxEntries = DefaultMaxEntries
	}
	ttl := cfg.TTL
	if ttl <= 0 {
		ttl = DefaultTTL
	}
	clk := cfg.Clock
	if clk == nil {
		clk = clock.RealClock{}
	}

	s := &PrefixStore{
		maxEntries: maxEntries,
		ttl:        ttl,
		clock:      clk,
		smallCap:   maxEntries < numShards,
	}

	base := maxEntries / numShards
	rem := maxEntries % numShards

	for i := 0; i < numShards; i++ {
		capForShard := maxEntries
		if !s.smallCap {
			capForShard = base
			if i < rem {
				capForShard++
			}
		}
		s.shards[i] = prefixShard{
			maxEntries: capForShard,
			byHash:     make(map[uint64]map[string]*lruEntry),
			byReplica:  make(map[string]*lruEntry),
		}
	}

	return s
}

// Record records or refreshes all prefix hashes for replicaID, evicting LRU entries
// if needed to stay strictly within MaxEntries.
func (s *PrefixStore) Record(replicaID string, hashes []uint64) {
	if replicaID == "" || len(hashes) == 0 {
		return
	}

	now := s.clock.Now()
	if s.smallCap {
		s.recordSmallCap(replicaID, hashes, now)
		return
	}

	for _, h := range hashes {
		sh := &s.shards[h&shardMask]
		sh.mu.Lock()
		delta := sh.recordLocked(h, replicaID, now)
		if delta != 0 {
			s.total.Add(delta)
		}
		sh.mu.Unlock()
	}
}

func (s *PrefixStore) recordSmallCap(replicaID string, hashes []uint64, now time.Time) {
	s.smallCapMu.Lock()
	defer s.smallCapMu.Unlock()

	for _, h := range hashes {
		sh := &s.shards[h&shardMask]
		sh.mu.Lock()
		if replicas := sh.byHash[h]; replicas != nil {
			if e, ok := replicas[replicaID]; ok {
				e.lastSeen = now
				sh.moveToFront(e)
				sh.mu.Unlock()
				continue
			}
		}
		sh.mu.Unlock()

		// Need to insert a new entry; evict global oldest if at capacity.
		for int(s.total.Load()) >= s.maxEntries {
			if !s.evictGlobalOldest() {
				break
			}
		}

		sh.mu.Lock()
		delta := sh.recordLocked(h, replicaID, now)
		if delta != 0 {
			s.total.Add(delta)
		}
		sh.mu.Unlock()
	}
}

func (s *PrefixStore) evictGlobalOldest() bool {
	oldestShard := -1
	var oldestTime time.Time

	for i := 0; i < numShards; i++ {
		sh := &s.shards[i]
		sh.mu.Lock()
		if sh.tail != nil {
			if oldestShard == -1 || sh.tail.lastSeen.Before(oldestTime) {
				oldestShard = i
				oldestTime = sh.tail.lastSeen
			}
		}
		sh.mu.Unlock()
	}

	if oldestShard == -1 {
		return false
	}

	sh := &s.shards[oldestShard]
	sh.mu.Lock()
	if sh.tail != nil {
		sh.deleteEntry(sh.tail)
		s.total.Add(-1)
		sh.mu.Unlock()
		return true
	}
	sh.mu.Unlock()
	return false
}

// Match walks hashes from longest (len-1) down to 0 and returns a map of
// replicaID -> longestMatchedPrefixLen (in [1, len(hashes)]).
// Entries older than TTL are ignored and lazily removed.
func (s *PrefixStore) Match(hashes []uint64) map[string]int {
	if len(hashes) == 0 {
		return nil
	}

	now := s.clock.Now()
	var matches map[string]int

	for i := len(hashes) - 1; i >= 0; i-- {
		h := hashes[i]
		sh := &s.shards[h&shardMask]

		sh.mu.Lock()
		replicas := sh.byHash[h]
		if len(replicas) > 0 {
			var expired []*lruEntry
			for replicaID, e := range replicas {
				if now.Sub(e.lastSeen) >= s.ttl {
					expired = append(expired, e)
					continue
				}
				if matches == nil {
					matches = make(map[string]int, len(replicas))
				}
				if _, exists := matches[replicaID]; !exists {
					matches[replicaID] = i + 1
				}
			}
			if len(expired) > 0 {
				for _, e := range expired {
					sh.deleteEntry(e)
				}
				s.total.Add(-int64(len(expired)))
			}
		}
		sh.mu.Unlock()
	}

	return matches
}

// EvictReplica removes all cached prefix entries belonging to replicaID across all shards.
func (s *PrefixStore) EvictReplica(replicaID string) {
	if replicaID == "" {
		return
	}

	for i := 0; i < numShards; i++ {
		sh := &s.shards[i]
		sh.mu.Lock()
		var removed int64
		for e := sh.byReplica[replicaID]; e != nil; {
			next := e.repNext
			sh.deleteEntry(e)
			removed++
			e = next
		}
		if removed > 0 {
			s.total.Add(-removed)
		}
		sh.mu.Unlock()
	}
}

// Len returns the total number of entries currently stored across all shards.
func (s *PrefixStore) Len() int {
	return int(s.total.Load())
}

// recordLocked inserts or refreshes (hash, replicaID) in the shard.
// Returns the net change in entry count (+1, 0, or negative if multiple evictions occurred).
func (sh *prefixShard) recordLocked(hash uint64, replicaID string, now time.Time) int64 {
	if replicas := sh.byHash[hash]; replicas != nil {
		if e, ok := replicas[replicaID]; ok {
			e.lastSeen = now
			sh.moveToFront(e)
			return 0
		}
	}

	var delta int64
	for sh.count >= sh.maxEntries && sh.tail != nil {
		sh.deleteEntry(sh.tail)
		delta--
	}

	e := &lruEntry{
		hash:      hash,
		replicaID: replicaID,
		lastSeen:  now,
	}

	replicas := sh.byHash[hash]
	if replicas == nil {
		replicas = make(map[string]*lruEntry, 2)
		sh.byHash[hash] = replicas
	}
	replicas[replicaID] = e

	sh.pushFront(e)
	sh.addReplicaEntry(e)
	sh.count++
	delta++

	return delta
}

func (sh *prefixShard) deleteEntry(e *lruEntry) {
	sh.removeLRU(e)
	sh.removeReplicaEntry(e)
	if replicas := sh.byHash[e.hash]; replicas != nil {
		delete(replicas, e.replicaID)
		if len(replicas) == 0 {
			delete(sh.byHash, e.hash)
		}
	}
	sh.count--
}

func (sh *prefixShard) pushFront(e *lruEntry) {
	e.prev = nil
	e.next = sh.head
	if sh.head != nil {
		sh.head.prev = e
	} else {
		sh.tail = e
	}
	sh.head = e
}

func (sh *prefixShard) removeLRU(e *lruEntry) {
	if e.prev != nil {
		e.prev.next = e.next
	} else {
		sh.head = e.next
	}
	if e.next != nil {
		e.next.prev = e.prev
	} else {
		sh.tail = e.prev
	}
	e.prev = nil
	e.next = nil
}

func (sh *prefixShard) moveToFront(e *lruEntry) {
	if sh.head == e {
		return
	}
	sh.removeLRU(e)
	sh.pushFront(e)
}

func (sh *prefixShard) addReplicaEntry(e *lruEntry) {
	head := sh.byReplica[e.replicaID]
	e.repPrev = nil
	e.repNext = head
	if head != nil {
		head.repPrev = e
	}
	sh.byReplica[e.replicaID] = e
}

func (sh *prefixShard) removeReplicaEntry(e *lruEntry) {
	if e.repPrev != nil {
		e.repPrev.repNext = e.repNext
	} else {
		if e.repNext == nil {
			delete(sh.byReplica, e.replicaID)
		} else {
			sh.byReplica[e.replicaID] = e.repNext
		}
	}
	if e.repNext != nil {
		e.repNext.repPrev = e.repPrev
	}
	e.repPrev = nil
	e.repNext = nil
}
