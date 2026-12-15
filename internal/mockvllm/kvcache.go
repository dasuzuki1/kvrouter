package mockvllm

import (
	"container/list"
	"encoding/binary"
	"hash/fnv"
	"sync"
)

const (
	defaultMaxBlocks = 512
	defaultBlockSize = 256
)

// KVCache is a thread-safe, finite-capacity exact LRU KV-block cache.
type KVCache struct {
	mu        sync.Mutex
	maxBlocks int
	blockSize int
	entries   map[uint64]*list.Element
	lru       *list.List // front = most recently used, back = least recently used
	hits      uint64
	queries   uint64
}

// NewKVCache creates a new KVCache with the given capacity and block size in bytes.
func NewKVCache(maxBlocks, blockSize int) *KVCache {
	if maxBlocks <= 0 {
		maxBlocks = defaultMaxBlocks
	}
	if blockSize <= 0 {
		blockSize = defaultBlockSize
	}
	return &KVCache{
		maxBlocks: maxBlocks,
		blockSize: blockSize,
		entries:   make(map[uint64]*list.Element, maxBlocks),
		lru:       list.New(),
	}
}

// MaxBlocks returns the configured maximum number of cached blocks.
func (c *KVCache) MaxBlocks() int {
	return c.maxBlocks
}

// BlockSize returns the configured block size in bytes.
func (c *KVCache) BlockSize() int {
	return c.blockSize
}

// HashPrompt splits a canonicalized prompt into BlockSize-byte chunks and returns
// chained 64-bit FNV-1a block hashes. Identical prefixes of length >= BlockSize
// always produce identical leading block hashes.
func (c *KVCache) HashPrompt(prompt string) []uint64 {
	return HashBlocks(prompt, c.blockSize)
}

// HashBlocks computes chained 64-bit FNV-1a hashes over blockSize-byte chunks of s.
func HashBlocks(s string, blockSize int) []uint64 {
	if len(s) == 0 {
		return nil
	}
	if blockSize <= 0 {
		blockSize = defaultBlockSize
	}
	nBlocks := (len(s) + blockSize - 1) / blockSize
	hashes := make([]uint64, 0, nBlocks)

	var prev uint64
	var prevBuf [8]byte
	h := fnv.New64a()

	for off := 0; off < len(s); off += blockSize {
		end := off + blockSize
		if end > len(s) {
			end = len(s)
		}
		h.Reset()
		binary.LittleEndian.PutUint64(prevBuf[:], prev)
		_, _ = h.Write(prevBuf[:])
		_, _ = h.Write([]byte(s[off:end]))
		prev = h.Sum64()
		hashes = append(hashes, prev)
	}
	return hashes
}

// LookupAndInsert computes the longest contiguous prefix of blockHashes currently
// present in the cache (touching matched blocks in LRU order), then inserts all
// remaining uncached blocks (evicting least-recently-used blocks if over MaxBlocks).
func (c *KVCache) LookupAndInsert(blockHashes []uint64) (cachedBlocks int, uncachedBlocks int) {
	c.mu.Lock()
	defer c.mu.Unlock()

	c.queries += uint64(len(blockHashes))

	// 1. Longest contiguous prefix match, touching matched blocks in LRU order.
	for _, bh := range blockHashes {
		if elem, ok := c.entries[bh]; ok {
			c.lru.MoveToFront(elem)
			cachedBlocks++
		} else {
			break
		}
	}
	c.hits += uint64(cachedBlocks)

	// 2. Insert all remaining blocks after the prefix match.
	for i := cachedBlocks; i < len(blockHashes); i++ {
		bh := blockHashes[i]
		uncachedBlocks++
		if elem, ok := c.entries[bh]; ok {
			c.lru.MoveToFront(elem)
			continue
		}
		elem := c.lru.PushFront(bh)
		c.entries[bh] = elem
		if c.lru.Len() > c.maxBlocks {
			oldest := c.lru.Back()
			if oldest != nil {
				c.lru.Remove(oldest)
				delete(c.entries, oldest.Value.(uint64))
			}
		}
	}

	return cachedBlocks, uncachedBlocks
}

// Len returns the current number of cached blocks.
func (c *KVCache) Len() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.lru.Len()
}

// Usage returns the fraction of KV cache capacity currently occupied (0.0..1.0).
func (c *KVCache) Usage() float64 {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.maxBlocks <= 0 {
		return 0
	}
	return float64(c.lru.Len()) / float64(c.maxBlocks)
}

// CacheStats returns the cumulative prefix cache hits and queries.
func (c *KVCache) CacheStats() (hits uint64, queries uint64) {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.hits, c.queries
}
