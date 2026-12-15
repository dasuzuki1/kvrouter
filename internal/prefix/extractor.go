package prefix

import (
	"bytes"
	"encoding/json"
	"errors"
)

const (
	// DefaultBlockSize is the default canonical byte chunk size for prefix hashing.
	DefaultBlockSize = 256
	// DefaultMaxChunks is the default maximum number of prefix chunks hashed per request.
	DefaultMaxChunks = 64
)

// PrefixTokenizer splits canonicalized prompt bytes into prefix-aligned chunks.
type PrefixTokenizer interface {
	Tokenize(canonical []byte) [][]byte
}

// ByteChunkTokenizer splits canonical bytes into fixed-size blocks for prefix hashing.
//
// Chunking semantics:
//   - Empty input returns nil.
//   - Short inputs (< BlockSize) emit a single chunk containing the entire input so
//     short prompts still receive H_0 for consistent-hash fallback.
//   - Inputs >= BlockSize emit only full BlockSize-byte chunks up to MaxChunks.
//     Trailing partial bytes are omitted so minor suffix differences do not
//     invalidate the final partial block across otherwise identical prefixes.
type ByteChunkTokenizer struct {
	BlockSize int
	MaxChunks int
}

// Tokenize splits canonical into fixed-size byte chunks according to ByteChunkTokenizer rules.
func (t ByteChunkTokenizer) Tokenize(canonical []byte) [][]byte {
	if len(canonical) == 0 {
		return nil
	}

	blockSize := t.BlockSize
	if blockSize <= 0 {
		blockSize = DefaultBlockSize
	}
	maxChunks := t.MaxChunks
	if maxChunks <= 0 {
		maxChunks = DefaultMaxChunks
	}

	if len(canonical) < blockSize {
		return [][]byte{canonical}
	}

	n := len(canonical) / blockSize
	if n > maxChunks {
		n = maxChunks
	}

	chunks := make([][]byte, n)
	for i := 0; i < n; i++ {
		start := i * blockSize
		chunks[i] = canonical[start : start+blockSize]
	}
	return chunks
}

// RequestMeta holds extracted routing metadata and chained prefix hashes for an inference request.
type RequestMeta struct {
	Model     string
	Stream    bool
	MaxTokens int
	Canonical []byte
	Hashes    []uint64
}

// Extractor parses OpenAI-compatible request payloads, canonicalizes the prompt prefix,
// and computes chained XXHash64 prefix hashes.
type Extractor struct {
	tokenizer PrefixTokenizer
}

// NewExtractor constructs an Extractor with the given PrefixTokenizer.
// If tokenizer is nil, a default ByteChunkTokenizer is used.
func NewExtractor(tokenizer PrefixTokenizer) *Extractor {
	if tokenizer == nil {
		tokenizer = ByteChunkTokenizer{
			BlockSize: DefaultBlockSize,
			MaxChunks: DefaultMaxChunks,
		}
	}
	return &Extractor{tokenizer: tokenizer}
}

type partialRequest struct {
	Model               string          `json:"model"`
	Stream              bool            `json:"stream"`
	MaxTokens           int             `json:"max_tokens"`
	MaxCompletionTokens int             `json:"max_completion_tokens"`
	Messages            []chatMessage   `json:"messages"`
	Tools               json.RawMessage `json:"tools"`
	Prompt              json.RawMessage `json:"prompt"`
}

type chatMessage struct {
	Role    string          `json:"role"`
	Content json.RawMessage `json:"content"`
}

// Extract parses body without mutating it, canonicalizes the chat messages or completion prompt,
// and computes chained prefix hashes H_k = XXHash64Chain(H_{k-1}, chunk_k) with H_{-1} = 0.
func (e *Extractor) Extract(body []byte) (RequestMeta, error) {
	if len(bytes.TrimSpace(body)) == 0 {
		return RequestMeta{}, errors.New("prefix: empty request body")
	}

	var req partialRequest
	if err := json.Unmarshal(body, &req); err != nil {
		return RequestMeta{}, err
	}

	maxTokens := req.MaxTokens
	if req.MaxCompletionTokens > 0 {
		maxTokens = req.MaxCompletionTokens
	}

	var buf bytes.Buffer
	buf.Grow(len(body))

	if len(req.Messages) > 0 {
		for _, msg := range req.Messages {
			buf.WriteString(msg.Role)
			buf.WriteByte(0x00)
			if err := writeCanonicalContent(&buf, msg.Content); err != nil {
				return RequestMeta{}, err
			}
			buf.WriteByte(0x1e)
		}
		if err := writeCanonicalTools(&buf, req.Tools); err != nil {
			return RequestMeta{}, err
		}
	} else if !isJSONEmptyOrNull(req.Prompt) {
		if err := writeCanonicalPrompt(&buf, req.Prompt); err != nil {
			return RequestMeta{}, err
		}
		if err := writeCanonicalTools(&buf, req.Tools); err != nil {
			return RequestMeta{}, err
		}
	} else if !isJSONEmptyOrNull(req.Tools) {
		if err := writeCanonicalTools(&buf, req.Tools); err != nil {
			return RequestMeta{}, err
		}
	}

	canonical := buf.Bytes()
	chunks := e.tokenizer.Tokenize(canonical)

	var hashes []uint64
	if len(chunks) > 0 {
		hashes = make([]uint64, len(chunks))
		var prev uint64
		for i, chunk := range chunks {
			prev = XXHash64Chain(prev, chunk)
			hashes[i] = prev
		}
	}

	return RequestMeta{
		Model:     req.Model,
		Stream:    req.Stream,
		MaxTokens: maxTokens,
		Canonical: canonical,
		Hashes:    hashes,
	}, nil
}

func isJSONEmptyOrNull(raw json.RawMessage) bool {
	trimmed := bytes.TrimSpace(raw)
	return len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null"))
}

func writeCanonicalContent(buf *bytes.Buffer, raw json.RawMessage) error {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return nil
	}
	if trimmed[0] == '"' {
		var s string
		if err := json.Unmarshal(trimmed, &s); err != nil {
			return err
		}
		buf.WriteString(s)
		return nil
	}
	return json.Compact(buf, trimmed)
}

func writeCanonicalPrompt(buf *bytes.Buffer, raw json.RawMessage) error {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return nil
	}
	if trimmed[0] == '"' {
		var s string
		if err := json.Unmarshal(trimmed, &s); err != nil {
			return err
		}
		buf.WriteString(s)
		return nil
	}
	if trimmed[0] == '[' {
		var parts []string
		if err := json.Unmarshal(trimmed, &parts); err == nil {
			for i, p := range parts {
				if i > 0 {
					buf.WriteByte(0x1e)
				}
				buf.WriteString(p)
			}
			return nil
		}
	}
	return json.Compact(buf, trimmed)
}

func writeCanonicalTools(buf *bytes.Buffer, raw json.RawMessage) error {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return nil
	}
	buf.WriteByte(0x1d)
	return json.Compact(buf, trimmed)
}
