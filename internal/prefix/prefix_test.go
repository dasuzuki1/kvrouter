package prefix

import (
	"bytes"
	"fmt"
	"math/rand"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/dasuzuki1/kvrouter/internal/clock"
)

func fillXXHashSanityBuffer(n int) []byte {
	const (
		sanityPrime32 uint64 = 2654435761
		sanityPrime64 uint64 = 11400714785074694797
	)
	buf := make([]byte, n)
	byteGen := sanityPrime32
	for i := 0; i < n; i++ {
		buf[i] = byte(byteGen >> 56)
		byteGen *= sanityPrime64
	}
	return buf
}

func TestXXHash64OfficialVectors(t *testing.T) {
	const prime32 uint64 = 2654435761

	sanityBuf := fillXXHashSanityBuffer(222)

	sanityCases := []struct {
		name string
		data []byte
		seed uint64
		want uint64
	}{
		{"empty_seed0", nil, 0, 0xEF46DB3751D8E999},
		{"empty_prime32", nil, prime32, 0xAC75FDA2929B17EF},
		{"sanity_1_seed0", sanityBuf[:1], 0, 0xE934A84ADB052768},
		{"sanity_1_prime32", sanityBuf[:1], prime32, 0x5014607643A9B4C3},
		{"sanity_4_seed0", sanityBuf[:4], 0, 0x9136A0DCA57457EE},
		{"sanity_14_seed0", sanityBuf[:14], 0, 0x8282DCC4994E35C8},
		{"sanity_14_prime32", sanityBuf[:14], prime32, 0xC3BD6BF63DEB6DF0},
		{"sanity_222_seed0", sanityBuf[:222], 0, 0xB641AE8CB691C174},
		{"sanity_222_prime32", sanityBuf[:222], prime32, 0x20CB8AB7AE10C14A},
		{"ascii_a", []byte("a"), 0, 0xD24EC4F1A98C6E5B},
		{"ascii_abc", []byte("abc"), 0, 0x44BC2CF5AD770999},
		{"ascii_spammish", []byte("Nobody inspects the spammish repetition"), 0, 0xFBCEA83C8A378BF1},
		{"ascii_fox", []byte("The quick brown fox jumps over the lazy dog"), 0, 0x0B242D361FDA71BC},
	}

	for _, tc := range sanityCases {
		t.Run(tc.name, func(t *testing.T) {
			got := XXHash64(tc.data, tc.seed)
			if got != tc.want {
				t.Fatalf("XXHash64(%s, 0x%x) = 0x%016x, want 0x%016x", tc.name, tc.seed, got, tc.want)
			}
		})
	}
}

func TestXXHash64ZeroAllocAndChain(t *testing.T) {
	data := bytes.Repeat([]byte("kvrouter-prefix-block-"), 16)

	allocs := testing.AllocsPerRun(100, func() {
		_ = XXHash64(data, 0)
	})
	if allocs != 0 {
		t.Fatalf("XXHash64 allocated %v times, want 0", allocs)
	}

	allocsChain := testing.AllocsPerRun(100, func() {
		h := XXHash64Chain(0, data[:64])
		_ = XXHash64Chain(h, data[64:128])
	})
	if allocsChain != 0 {
		t.Fatalf("XXHash64Chain allocated %v times, want 0", allocsChain)
	}

	h1 := XXHash64Chain(0, []byte("chunk-a"))
	h2 := XXHash64Chain(h1, []byte("chunk-b"))
	h2DiffPrev := XXHash64Chain(h1^1, []byte("chunk-b"))
	if h2 == h2DiffPrev {
		t.Fatalf("XXHash64Chain did not incorporate previous hash")
	}
}

func TestExtractorChatCompletions(t *testing.T) {
	ext := NewExtractor(ByteChunkTokenizer{BlockSize: 64, MaxChunks: 16})

	sysPrompt := strings.Repeat("You are a helpful systems engineering assistant. ", 6)
	body := []byte(fmt.Sprintf(`{
		"model": "meta-llama/Llama-3.1-70B-Instruct",
		"stream": true,
		"max_tokens": 512,
		"messages": [
			{"role": "system", "content": %q},
			{"role": "user", "content": "Explain KV cache prefix routing."}
		]
	}`, sysPrompt))

	orig := append([]byte(nil), body...)

	meta, err := ext.Extract(body)
	if err != nil {
		t.Fatalf("Extract failed: %v", err)
	}

	if !bytes.Equal(body, orig) {
		t.Fatalf("Extract mutated input body")
	}
	if meta.Model != "meta-llama/Llama-3.1-70B-Instruct" {
		t.Fatalf("Model = %q, want Llama-3.1-70B-Instruct", meta.Model)
	}
	if !meta.Stream {
		t.Fatalf("Stream = false, want true")
	}
	if meta.MaxTokens != 512 {
		t.Fatalf("MaxTokens = %d, want 512", meta.MaxTokens)
	}
	if len(meta.Hashes) < 4 {
		t.Fatalf("expected >= 4 hashes, got %d", len(meta.Hashes))
	}

	// Determinism check.
	meta2, err := ext.Extract(body)
	if err != nil {
		t.Fatalf("second Extract failed: %v", err)
	}
	if !bytes.Equal(meta.Canonical, meta2.Canonical) {
		t.Fatalf("canonical bytes not deterministic")
	}
	if len(meta.Hashes) != len(meta2.Hashes) {
		t.Fatalf("hash count mismatch: %d vs %d", len(meta.Hashes), len(meta2.Hashes))
	}
	for i := range meta.Hashes {
		if meta.Hashes[i] != meta2.Hashes[i] {
			t.Fatalf("hash[%d] mismatch: %x vs %x", i, meta.Hashes[i], meta2.Hashes[i])
		}
	}

	// Shared prefix check: different user suffix should preserve leading hashes.
	bodyDiffUser := []byte(fmt.Sprintf(`{
		"model": "meta-llama/Llama-3.1-70B-Instruct",
		"stream": false,
		"max_completion_tokens": 1024,
		"messages": [
			{"role": "system", "content": %q},
			{"role": "user", "content": "Completely different question at the end."}
		]
	}`, sysPrompt))

	metaDiff, err := ext.Extract(bodyDiffUser)
	if err != nil {
		t.Fatalf("Extract(diffUser) failed: %v", err)
	}
	if metaDiff.MaxTokens != 1024 {
		t.Fatalf("MaxTokens = %d, want 1024 (from max_completion_tokens)", metaDiff.MaxTokens)
	}
	if metaDiff.Stream {
		t.Fatalf("Stream = true, want false")
	}

	shared := 0
	for i := 0; i < len(meta.Hashes) && i < len(metaDiff.Hashes); i++ {
		if meta.Hashes[i] == metaDiff.Hashes[i] {
			shared++
		} else {
			break
		}
	}
	if shared < 4 {
		t.Fatalf("expected >= 4 shared prefix hashes, got %d", shared)
	}
}

func TestExtractorMultipartAndTools(t *testing.T) {
	ext := NewExtractor(ByteChunkTokenizer{BlockSize: 64, MaxChunks: 32})

	pretty := []byte(`{
		"model": "gpt-4o",
		"messages": [
			{
				"role": "user",
				"content": [
					{ "type": "text", "text": "What is in this architecture diagram?" },
					{ "type": "image_url", "image_url": { "url": "https://example.com/img.png" } }
				]
			}
		],
		"tools": [
			{
				"type": "function",
				"function": { "name": "lookup_pod", "parameters": { "type": "object" } }
			}
		]
	}`)

	compact := []byte(`{"model":"gpt-4o","messages":[{"role":"user","content":[{"type":"text","text":"What is in this architecture diagram?"},{"type":"image_url","image_url":{"url":"https://example.com/img.png"}}]}],"tools":[{"type":"function","function":{"name":"lookup_pod","parameters":{"type":"object"}}}]}`)

	mPretty, err := ext.Extract(pretty)
	if err != nil {
		t.Fatalf("Extract(pretty) failed: %v", err)
	}
	mCompact, err := ext.Extract(compact)
	if err != nil {
		t.Fatalf("Extract(compact) failed: %v", err)
	}

	if !bytes.Equal(mPretty.Canonical, mCompact.Canonical) {
		t.Fatalf("canonical mismatch between pretty and compact JSON:\npretty:  %q\ncompact: %q", mPretty.Canonical, mCompact.Canonical)
	}
	if len(mPretty.Hashes) == 0 || len(mPretty.Hashes) != len(mCompact.Hashes) {
		t.Fatalf("unexpected hashes: pretty=%d compact=%d", len(mPretty.Hashes), len(mCompact.Hashes))
	}
	for i := range mPretty.Hashes {
		if mPretty.Hashes[i] != mCompact.Hashes[i] {
			t.Fatalf("hash[%d] mismatch between pretty and compact", i)
		}
	}

	// Without tools, canonical bytes must differ.
	noTools := []byte(`{"model":"gpt-4o","messages":[{"role":"user","content":[{"type":"text","text":"What is in this architecture diagram?"},{"type":"image_url","image_url":{"url":"https://example.com/img.png"}}]}]}`)
	mNoTools, err := ext.Extract(noTools)
	if err != nil {
		t.Fatalf("Extract(noTools) failed: %v", err)
	}
	if bytes.Equal(mPretty.Canonical, mNoTools.Canonical) {
		t.Fatalf("expected tools to affect canonical bytes")
	}
}

func TestExtractorCompletionsAndShortPrompts(t *testing.T) {
	ext := NewExtractor(ByteChunkTokenizer{BlockSize: 256, MaxChunks: 4})

	// Short string prompt (< BlockSize) should still emit 1 hash H_0.
	shortBody := []byte(`{"model": "llama-3", "prompt": "Hello world"}`)
	meta, err := ext.Extract(shortBody)
	if err != nil {
		t.Fatalf("Extract(short) failed: %v", err)
	}
	if string(meta.Canonical) != "Hello world" {
		t.Fatalf("Canonical = %q, want %q", meta.Canonical, "Hello world")
	}
	if len(meta.Hashes) != 1 {
		t.Fatalf("len(Hashes) = %d, want 1 for short prompt", len(meta.Hashes))
	}

	// Array-of-strings prompt.
	arrBody := []byte(`{"model": "llama-3", "prompt": ["first prompt", "second prompt"]}`)
	metaArr, err := ext.Extract(arrBody)
	if err != nil {
		t.Fatalf("Extract(array prompt) failed: %v", err)
	}
	if string(metaArr.Canonical) != "first prompt\x1esecond prompt" {
		t.Fatalf("Canonical = %q, want %q", metaArr.Canonical, "first prompt\x1esecond prompt")
	}
	if len(metaArr.Hashes) != 1 {
		t.Fatalf("len(Hashes) = %d, want 1", len(metaArr.Hashes))
	}

	// Long prompt capped by MaxChunks (4).
	longPrompt := strings.Repeat("a", 256*10+37)
	longBody := []byte(fmt.Sprintf(`{"model":"llama-3","prompt":%q}`, longPrompt))
	metaLong, err := ext.Extract(longBody)
	if err != nil {
		t.Fatalf("Extract(long) failed: %v", err)
	}
	if len(metaLong.Hashes) != 4 {
		t.Fatalf("len(Hashes) = %d, want 4 (MaxChunks)", len(metaLong.Hashes))
	}

	// Invalid JSON and empty body return errors.
	if _, err := ext.Extract(nil); err == nil {
		t.Fatalf("expected error for empty body")
	}
	if _, err := ext.Extract([]byte("{not-json")); err == nil {
		t.Fatalf("expected error for invalid JSON")
	}
}

func TestPrefixStoreMatchAndOverlap(t *testing.T) {
	clk := clock.NewFakeClock(time.Unix(1_700_000_000, 0))
	store := NewPrefixStore(StoreConfig{
		MaxEntries: 1000,
		TTL:        5 * time.Minute,
		Clock:      clk,
	})

	hashes := []uint64{101, 202, 303, 404, 505}
	store.Record("pod-a", hashes[:4]) // prefix length 4
	store.Record("pod-b", hashes[:2]) // prefix length 2
	store.Record("pod-c", []uint64{999, 888})

	if got := store.Len(); got != 8 {
		t.Fatalf("Len() = %d, want 8", got)
	}

	matches := store.Match(hashes)
	if len(matches) != 2 {
		t.Fatalf("len(matches) = %d, want 2 (%v)", len(matches), matches)
	}
	if matches["pod-a"] != 4 {
		t.Fatalf("matches[pod-a] = %d, want 4", matches["pod-a"])
	}
	if matches["pod-b"] != 2 {
		t.Fatalf("matches[pod-b] = %d, want 2", matches["pod-b"])
	}
	if _, ok := matches["pod-c"]; ok {
		t.Fatalf("unexpected match for pod-c")
	}
}

func TestPrefixStoreTTLExpiration(t *testing.T) {
	clk := clock.NewFakeClock(time.Unix(1_700_000_000, 0))
	store := NewPrefixStore(StoreConfig{
		MaxEntries: 1000,
		TTL:        2 * time.Minute,
		Clock:      clk,
	})

	hashes := []uint64{11, 22, 33}
	store.Record("pod-1", hashes)

	// Refresh only prefix[:2] at t+1m.
	clk.Advance(1 * time.Minute)
	store.Record("pod-1", hashes[:2])

	// At t+2m, hashes[2] is expired (age 2m >= TTL), while hashes[:2] are still valid (age 1m < TTL).
	clk.Advance(1 * time.Minute)
	matches := store.Match(hashes)
	if matches["pod-1"] != 2 {
		t.Fatalf("matches[pod-1] = %d, want 2 after partial expiration", matches["pod-1"])
	}
	// Expired entry should have been lazily removed.
	if store.Len() != 2 {
		t.Fatalf("Len() = %d, want 2 after lazy TTL eviction", store.Len())
	}

	// At t+3m, all entries are expired.
	clk.Advance(1 * time.Minute)
	matches = store.Match(hashes)
	if len(matches) != 0 {
		t.Fatalf("expected 0 matches after full TTL expiration, got %v", matches)
	}
	if store.Len() != 0 {
		t.Fatalf("Len() = %d, want 0 after all entries expired", store.Len())
	}
}

func TestPrefixStoreEvictReplica(t *testing.T) {
	clk := clock.NewFakeClock(time.Unix(1_700_000_000, 0))
	store := NewPrefixStore(StoreConfig{
		MaxEntries: 1000,
		TTL:        5 * time.Minute,
		Clock:      clk,
	})

	hashes := []uint64{1, 2, 3, 4, 5, 6, 7, 8}
	store.Record("pod-1", hashes)
	store.Record("pod-2", hashes[:4])

	if store.Len() != 12 {
		t.Fatalf("Len() = %d, want 12", store.Len())
	}

	store.EvictReplica("pod-1")
	if store.Len() != 4 {
		t.Fatalf("Len() = %d, want 4 after evicting pod-1", store.Len())
	}

	matches := store.Match(hashes)
	if len(matches) != 1 || matches["pod-2"] != 4 {
		t.Fatalf("matches = %v, want map[pod-2:4]", matches)
	}
}

func TestPrefixStoreStrictMaxEntriesProperty(t *testing.T) {
	caps := []int{1, 10, 32, 63, 64, 100, 257}

	for _, maxEntries := range caps {
		t.Run(fmt.Sprintf("cap_%d", maxEntries), func(t *testing.T) {
			clk := clock.NewFakeClock(time.Unix(1_700_000_000, 0))
			store := NewPrefixStore(StoreConfig{
				MaxEntries: maxEntries,
				TTL:        10 * time.Minute,
				Clock:      clk,
			})

			rng := rand.New(rand.NewSource(int64(42 + maxEntries)))
			replicas := []string{"pod-0", "pod-1", "pod-2", "pod-3", "pod-4"}

			for step := 0; step < 2000; step++ {
				clk.Advance(time.Millisecond)
				op := rng.Intn(10)
				switch {
				case op < 7:
					// Record 1..6 hashes.
					rep := replicas[rng.Intn(len(replicas))]
					n := 1 + rng.Intn(6)
					hashes := make([]uint64, n)
					for i := 0; i < n; i++ {
						hashes[i] = uint64(rng.Intn(maxEntries * 4))
					}
					store.Record(rep, hashes)
				case op < 9:
					// Match 1..4 hashes.
					n := 1 + rng.Intn(4)
					hashes := make([]uint64, n)
					for i := 0; i < n; i++ {
						hashes[i] = uint64(rng.Intn(maxEntries * 4))
					}
					_ = store.Match(hashes)
				default:
					// Evict a replica.
					rep := replicas[rng.Intn(len(replicas))]
					store.EvictReplica(rep)
				}

				if got := store.Len(); got > maxEntries {
					t.Fatalf("step %d: Len() = %d exceeded MaxEntries = %d", step, got, maxEntries)
				}
				if got := store.Len(); got < 0 {
					t.Fatalf("step %d: Len() = %d is negative", step, got)
				}
			}

			// Verify sum of shard counts matches store.Len().
			shardSum := 0
			for i := 0; i < numShards; i++ {
				sh := &store.shards[i]
				sh.mu.Lock()
				shardSum += sh.count
				sh.mu.Unlock()
			}
			if shardSum != store.Len() {
				t.Fatalf("shardSum = %d != store.Len() = %d", shardSum, store.Len())
			}
		})
	}
}

func TestPrefixStoreConcurrentRace(t *testing.T) {
	store := NewPrefixStore(StoreConfig{
		MaxEntries: 512,
		TTL:        5 * time.Minute,
	})

	const workers = 16
	const iters = 400

	var wg sync.WaitGroup
	wg.Add(workers)
	for w := 0; w < workers; w++ {
		w := w
		go func() {
			defer wg.Done()
			rng := rand.New(rand.NewSource(int64(1000 + w)))
			replicas := []string{"pod-a", "pod-b", "pod-c", "pod-d", "pod-e", "pod-f"}
			hashes := make([]uint64, 8)

			for i := 0; i < iters; i++ {
				for j := range hashes {
					hashes[j] = uint64(rng.Intn(2048))
				}
				switch i % 10 {
				case 0:
					store.EvictReplica(replicas[rng.Intn(len(replicas))])
				case 1, 2, 3:
					_ = store.Match(hashes)
				default:
					store.Record(replicas[rng.Intn(len(replicas))], hashes)
				}
				if l := store.Len(); l > 512 {
					t.Errorf("concurrent Len() = %d exceeded MaxEntries 512", l)
				}
			}
		}()
	}
	wg.Wait()
}

func BenchmarkExtract(b *testing.B) {
	ext := NewExtractor(ByteChunkTokenizer{BlockSize: 256, MaxChunks: 64})
	sysPrompt := strings.Repeat("You are an expert distributed systems engineer helping debug Kubernetes networking and LLM inference routing. ", 20)
	body := []byte(fmt.Sprintf(`{
		"model": "meta-llama/Llama-3.1-70B-Instruct",
		"stream": true,
		"max_tokens": 512,
		"messages": [
			{"role": "system", "content": %q},
			{"role": "user", "content": "How does prefix-aware KV cache routing reduce time to first token?"}
		]
	}`, sysPrompt))

	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		meta, err := ext.Extract(body)
		if err != nil || len(meta.Hashes) == 0 {
			b.Fatalf("unexpected Extract result: err=%v hashes=%d", err, len(meta.Hashes))
		}
	}
}

func BenchmarkStoreMatch(b *testing.B) {
	store := NewPrefixStore(StoreConfig{
		MaxEntries: 100_000,
		TTL:        5 * time.Minute,
	})

	hashes := make([]uint64, 16)
	var prev uint64
	for i := range hashes {
		prev = XXHash64Chain(prev, []byte(fmt.Sprintf("block-%04d-%s", i, strings.Repeat("x", 240))))
		hashes[i] = prev
	}

	store.Record("pod-1", hashes)
	store.Record("pod-2", hashes[:12])
	store.Record("pod-3", hashes[:8])
	store.Record("pod-4", hashes[:4])

	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		m := store.Match(hashes)
		if m["pod-1"] != 16 {
			b.Fatalf("unexpected match: %v", m)
		}
	}
}

func BenchmarkStoreRecord(b *testing.B) {
	store := NewPrefixStore(StoreConfig{
		MaxEntries: 100_000,
		TTL:        5 * time.Minute,
	})

	hashes := make([]uint64, 16)
	var prev uint64
	for i := range hashes {
		prev = XXHash64Chain(prev, []byte(fmt.Sprintf("block-%04d-%s", i, strings.Repeat("y", 240))))
		hashes[i] = prev
	}

	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		store.Record("pod-1", hashes)
	}
}
