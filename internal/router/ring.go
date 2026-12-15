package router

import (
	"sort"
	"strconv"
	"sync"

	"github.com/dasuzuki1/kvrouter/internal/prefix"
)

const (
	// DefaultVirtualNodes is the default number of virtual nodes per replica on the hash ring.
	DefaultVirtualNodes = 128
	// MaxVirtualNodes bounds virtual nodes per replica to prevent unbounded memory growth.
	MaxVirtualNodes = 512
)

type ringNode struct {
	hash uint64
	id   string
}

// HashRing is a thread-safe consistent hash ring using bounded virtual nodes
// hashed deterministically with prefix.XXHash64.
type HashRing struct {
	mu       sync.RWMutex
	vnodes   int
	nodes    []ringNode
	replicas map[string]struct{}
}

// NewHashRing constructs a HashRing with the given number of virtual nodes per replica.
// Values <= 0 default to DefaultVirtualNodes; values > MaxVirtualNodes are clamped to MaxVirtualNodes.
func NewHashRing(vnodes int) *HashRing {
	if vnodes <= 0 {
		vnodes = DefaultVirtualNodes
	}
	if vnodes > MaxVirtualNodes {
		vnodes = MaxVirtualNodes
	}
	return &HashRing{
		vnodes:   vnodes,
		replicas: make(map[string]struct{}),
	}
}

// VNodes returns the configured number of virtual nodes per replica.
func (r *HashRing) VNodes() int {
	return r.vnodes
}

// Add inserts a replica ID and its virtual nodes into the ring.
// Adding an empty ID or an already-present ID is a no-op.
func (r *HashRing) Add(id string) {
	if id == "" {
		return
	}

	r.mu.Lock()
	defer r.mu.Unlock()

	if _, exists := r.replicas[id]; exists {
		return
	}
	r.replicas[id] = struct{}{}

	// Reuse a small stack buffer to format "<id>#<i>" without per-vnode allocations.
	buf := make([]byte, 0, len(id)+12)
	for i := 0; i < r.vnodes; i++ {
		buf = buf[:0]
		buf = append(buf, id...)
		buf = append(buf, '#')
		buf = strconv.AppendInt(buf, int64(i), 10)
		h := prefix.XXHash64(buf, 0)
		r.nodes = append(r.nodes, ringNode{hash: h, id: id})
	}

	sort.Slice(r.nodes, func(i, j int) bool {
		if r.nodes[i].hash != r.nodes[j].hash {
			return r.nodes[i].hash < r.nodes[j].hash
		}
		return r.nodes[i].id < r.nodes[j].id
	})
}

// Remove deletes a replica ID and all of its virtual nodes from the ring.
func (r *HashRing) Remove(id string) {
	if id == "" {
		return
	}

	r.mu.Lock()
	defer r.mu.Unlock()

	if _, exists := r.replicas[id]; !exists {
		return
	}
	delete(r.replicas, id)

	// Filter in-place to preserve sorted order without re-sorting.
	dst := r.nodes[:0]
	for _, n := range r.nodes {
		if n.id != id {
			dst = append(dst, n)
		}
	}
	// Clear trailing references for GC.
	for i := len(dst); i < len(r.nodes); i++ {
		r.nodes[i] = ringNode{}
	}
	r.nodes = dst
}

// Get returns the primary replica ID owning key in clockwise ring order,
// or "" if the ring is empty.
func (r *HashRing) Get(key uint64) string {
	r.mu.RLock()
	defer r.mu.RUnlock()

	if len(r.nodes) == 0 {
		return ""
	}
	idx := r.searchLocked(key)
	return r.nodes[idx].id
}

// GetN returns up to n distinct replica IDs in clockwise ring order starting from key.
// Used for cold-start consistent hashing and deterministic hot-prefix spillover.
func (r *HashRing) GetN(key uint64, n int) []string {
	if n <= 0 {
		return nil
	}

	r.mu.RLock()
	defer r.mu.RUnlock()

	totalReplicas := len(r.replicas)
	if totalReplicas == 0 || len(r.nodes) == 0 {
		return nil
	}
	if n > totalReplicas {
		n = totalReplicas
	}

	start := r.searchLocked(key)
	result := make([]string, 0, n)

	// For small n, linear duplicate check avoids map allocation on the hot path.
	if n <= 16 {
		numNodes := len(r.nodes)
		for step := 0; step < numNodes && len(result) < n; step++ {
			id := r.nodes[(start+step)%numNodes].id
			seen := false
			for _, existing := range result {
				if existing == id {
					seen = true
					break
				}
			}
			if !seen {
				result = append(result, id)
			}
		}
		return result
	}

	seen := make(map[string]struct{}, n)
	numNodes := len(r.nodes)
	for step := 0; step < numNodes && len(result) < n; step++ {
		id := r.nodes[(start+step)%numNodes].id
		if _, ok := seen[id]; ok {
			continue
		}
		seen[id] = struct{}{}
		result = append(result, id)
	}
	return result
}

// Len returns the number of distinct replicas currently in the ring.
func (r *HashRing) Len() int {
	r.mu.RLock()
	defer r.mu.RUnlock()
	return len(r.replicas)
}

func (r *HashRing) searchLocked(key uint64) int {
	idx := sort.Search(len(r.nodes), func(i int) bool {
		return r.nodes[i].hash >= key
	})
	if idx == len(r.nodes) {
		return 0
	}
	return idx
}
