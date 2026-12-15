package prefix

import (
	"bytes"
	"slices"
	"testing"
)

// FuzzExtract hammers Extractor.Extract with arbitrary request bodies and asserts:
//   - no panics,
//   - determinism (two calls yield identical results),
//   - the input slice is never mutated (and returned buffers never alias it),
//   - structural invariants between Canonical and Hashes.
func FuzzExtract(f *testing.F) {
	seeds := []string{
		// Valid chat completions.
		`{"model":"llama-3","stream":true,"max_tokens":16,"messages":[{"role":"system","content":"You are helpful."},{"role":"user","content":"Hello, world!"}]}`,
		`{"model":"m","max_completion_tokens":128,"max_tokens":4,"messages":[{"role":"user","content":"hi"}]}`,
		// Multipart content.
		`{"model":"gpt-4o","messages":[{"role":"user","content":[{"type":"text","text":"describe"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}]}]}`,
		// Tools (with and without messages).
		`{"model":"m","messages":[{"role":"user","content":"weather?"}],"tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]}`,
		`{"model":"m","tools":[{"type":"function","function":{"name":"f"}}]}`,
		// Legacy completions: string, array, and non-string prompts.
		`{"model":"m","prompt":"once upon a time in a galaxy far away","max_tokens":8}`,
		`{"model":"m","prompt":["a","b","c"]}`,
		`{"model":"m","prompt":[1,2,3,4]}`,
		`{"model":"m","prompt":null}`,
		// Long prompt exceeding several blocks.
		`{"model":"m","messages":[{"role":"user","content":"` + longString(4096) + `"}]}`,
		// Short / empty payloads.
		``,
		` `,
		`{}`,
		`[]`,
		`null`,
		`0`,
		`"`,
		`{"messages":[]}`,
		`{"messages":[{"role":"user"}]}`,
		`{"messages":[{"role":"user","content":null}]}`,
		// Malformed JSON.
		`{`,
		`{"model":`,
		`{"messages":[{"role":"user","content":"unterminated}]}`,
		`{"messages":"not-an-array"}`,
		`{"messages":[{"role":1,"content":2}]}`,
		`{"max_tokens":"ten"}`,
		`{"stream":"yes"}`,
		"{\"model\":\"\xff\xfe\",\"messages\":[{\"role\":\"user\",\"content\":\"\xc3\x28\"}]}",
		`{"messages":[{"role":"user","content":"\ud800"}]}`,
		"\x00\x01\x02",
	}
	for _, s := range seeds {
		f.Add([]byte(s))
	}

	extractors := []*Extractor{
		NewExtractor(nil),
		NewExtractor(ByteChunkTokenizer{BlockSize: 8, MaxChunks: 4}),
	}

	f.Fuzz(func(t *testing.T, body []byte) {
		original := slices.Clone(body)

		for _, e := range extractors {
			meta1, err1 := e.Extract(body)
			meta2, err2 := e.Extract(body)

			if !bytes.Equal(body, original) {
				t.Fatalf("Extract mutated input slice:\n got  %q\n want %q", body, original)
			}

			if (err1 == nil) != (err2 == nil) {
				t.Fatalf("non-deterministic error: first=%v second=%v", err1, err2)
			}
			if err1 != nil {
				if err1.Error() != err2.Error() {
					t.Fatalf("non-deterministic error text: %q vs %q", err1, err2)
				}
				if len(meta1.Hashes) != 0 || len(meta1.Canonical) != 0 {
					t.Fatalf("error result carried data: %+v", meta1)
				}
				continue
			}

			if meta1.Model != meta2.Model || meta1.Stream != meta2.Stream || meta1.MaxTokens != meta2.MaxTokens {
				t.Fatalf("non-deterministic scalar metadata: %+v vs %+v", meta1, meta2)
			}
			if !bytes.Equal(meta1.Canonical, meta2.Canonical) {
				t.Fatalf("non-deterministic canonical bytes: %q vs %q", meta1.Canonical, meta2.Canonical)
			}
			if !slices.Equal(meta1.Hashes, meta2.Hashes) {
				t.Fatalf("non-deterministic hashes: %v vs %v", meta1.Hashes, meta2.Hashes)
			}

			// Structural invariants: hashes mirror the tokenizer output and chain from H_{-1}=0.
			chunks := e.tokenizer.Tokenize(meta1.Canonical)
			if len(meta1.Hashes) != len(chunks) {
				t.Fatalf("len(Hashes)=%d, want %d chunks", len(meta1.Hashes), len(chunks))
			}
			if len(chunks) == 0 && meta1.Hashes != nil {
				t.Fatalf("expected nil hashes for empty canonical, got %v", meta1.Hashes)
			}
			var prev uint64
			for i, c := range chunks {
				prev = XXHash64Chain(prev, c)
				if meta1.Hashes[i] != prev {
					t.Fatalf("hash[%d]=%#x, want %#x", i, meta1.Hashes[i], prev)
				}
			}

			// Returned buffers must not alias the caller's input.
			for i := range meta1.Canonical {
				meta1.Canonical[i] ^= 0xff
			}
			if !bytes.Equal(body, original) {
				t.Fatal("mutating returned Canonical corrupted the input slice")
			}
		}
	})
}

func longString(n int) string {
	return string(bytes.Repeat([]byte("abcdefghij"), n/10+1)[:n])
}
