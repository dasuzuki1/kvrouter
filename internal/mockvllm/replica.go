package mockvllm

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/dasuzuki1/kvrouter/internal/clock"
)

const (
	defaultMaxRunning           = 4
	defaultMaxWaiting           = 16
	defaultUncachedBlockLatency = 8 * time.Millisecond
	defaultCachedBlockLatency   = 500 * time.Microsecond
	defaultDecodeTokenLatency   = 5 * time.Millisecond
	defaultMaxTokens            = 16
	defaultModelName            = "mock-model"
)

// Config configures a simulated vLLM Replica.
type Config struct {
	ID                   string
	MaxBlocks            int
	BlockSize            int
	MaxRunning           int
	MaxWaiting           int
	UncachedBlockLatency time.Duration
	CachedBlockLatency   time.Duration
	DecodeTokenLatency   time.Duration
	DefaultMaxTokens     int
	Clock                clock.Clock
}

func (c Config) withDefaults() Config {
	if c.ID == "" {
		c.ID = "replica-0"
	}
	if c.MaxBlocks <= 0 {
		c.MaxBlocks = defaultMaxBlocks
	}
	if c.BlockSize <= 0 {
		c.BlockSize = defaultBlockSize
	}
	if c.MaxRunning <= 0 {
		c.MaxRunning = defaultMaxRunning
	}
	if c.MaxWaiting <= 0 {
		c.MaxWaiting = defaultMaxWaiting
	}
	if c.UncachedBlockLatency <= 0 {
		c.UncachedBlockLatency = defaultUncachedBlockLatency
	}
	if c.CachedBlockLatency <= 0 {
		c.CachedBlockLatency = defaultCachedBlockLatency
	}
	if c.DecodeTokenLatency <= 0 {
		c.DecodeTokenLatency = defaultDecodeTokenLatency
	}
	if c.DefaultMaxTokens <= 0 {
		c.DefaultMaxTokens = defaultMaxTokens
	}
	if c.Clock == nil {
		c.Clock = clock.RealClock{}
	}
	return c
}

// Stats captures a point-in-time snapshot of a Replica's internal state.
type Stats struct {
	Running       int
	Waiting       int
	KVCacheUsage  float64
	PrefixHits    uint64
	PrefixQueries uint64
}

// Replica simulates a single vLLM inference server with an exact LRU KV cache,
// bounded running/waiting queues, prefix-aware prefill latency, and SSE streaming.
type Replica struct {
	cfg   Config
	clk   clock.Clock
	cache *KVCache
	mux   *http.ServeMux

	sem     chan struct{}
	waitMu  sync.Mutex
	waiting int
	running atomic.Int64
	reqSeq  atomic.Uint64
}

// NewReplica creates a new mock vLLM Replica.
func NewReplica(cfg Config) *Replica {
	cfg = cfg.withDefaults()
	r := &Replica{
		cfg:   cfg,
		clk:   cfg.Clock,
		cache: NewKVCache(cfg.MaxBlocks, cfg.BlockSize),
		mux:   http.NewServeMux(),
		sem:   make(chan struct{}, cfg.MaxRunning),
	}
	r.mux.HandleFunc("/v1/chat/completions", r.handleChatCompletions)
	r.mux.HandleFunc("/v1/completions", r.handleCompletions)
	r.mux.HandleFunc("/metrics", r.handleMetrics)
	r.mux.HandleFunc("/healthz", r.handleHealthz)
	return r
}

// ServeHTTP dispatches incoming HTTP requests.
func (r *Replica) ServeHTTP(w http.ResponseWriter, req *http.Request) {
	r.mux.ServeHTTP(w, req)
}

// Cache returns the underlying KVCache for inspection in tests.
func (r *Replica) Cache() *KVCache {
	return r.cache
}

// Stats returns a snapshot of the replica's current queue and KV cache statistics.
func (r *Replica) Stats() Stats {
	r.waitMu.Lock()
	waiting := r.waiting
	r.waitMu.Unlock()

	hits, queries := r.cache.CacheStats()
	return Stats{
		Running:       int(r.running.Load()),
		Waiting:       waiting,
		KVCacheUsage:  r.cache.Usage(),
		PrefixHits:    hits,
		PrefixQueries: queries,
	}
}

func (r *Replica) tryEnterWaitQueue() bool {
	r.waitMu.Lock()
	defer r.waitMu.Unlock()
	if r.waiting >= r.cfg.MaxWaiting {
		return false
	}
	r.waiting++
	return true
}

func (r *Replica) leaveWaitQueue() {
	r.waitMu.Lock()
	if r.waiting > 0 {
		r.waiting--
	}
	r.waitMu.Unlock()
}

// acquireSlot implements queue admission + semaphore acquisition.
// Returns (acquired, overloaded).
func (r *Replica) acquireSlot(ctx context.Context) (acquired bool, overloaded bool) {
	// Fast path: immediately take a running slot if one is available.
	select {
	case r.sem <- struct{}{}:
		r.running.Add(1)
		return true, false
	default:
	}

	// Otherwise enter the waiting queue if capacity permits.
	if !r.tryEnterWaitQueue() {
		return false, true
	}

	select {
	case r.sem <- struct{}{}:
		r.leaveWaitQueue()
		r.running.Add(1)
		return true, false
	case <-ctx.Done():
		r.leaveWaitQueue()
		return false, false
	}
}

func (r *Replica) releaseSlot() {
	r.running.Add(-1)
	<-r.sem
}

type completionRequest struct {
	Model     string          `json:"model"`
	Stream    bool            `json:"stream"`
	MaxTokens int             `json:"max_tokens"`
	Messages  []chatMessage   `json:"messages"`
	Prompt    json.RawMessage `json:"prompt"`
}

type chatMessage struct {
	Role    string          `json:"role"`
	Content json.RawMessage `json:"content"`
}

func (r *Replica) handleChatCompletions(w http.ResponseWriter, req *http.Request) {
	r.handleInference(w, req, true)
}

func (r *Replica) handleCompletions(w http.ResponseWriter, req *http.Request) {
	r.handleInference(w, req, false)
}

func (r *Replica) handleInference(w http.ResponseWriter, req *http.Request, isChat bool) {
	if req.Method != http.MethodPost {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}

	var parsed completionRequest
	if err := json.NewDecoder(req.Body).Decode(&parsed); err != nil {
		http.Error(w, "invalid json body", http.StatusBadRequest)
		return
	}

	model := parsed.Model
	if model == "" {
		model = defaultModelName
	}
	maxTokens := parsed.MaxTokens
	if maxTokens <= 0 {
		maxTokens = r.cfg.DefaultMaxTokens
	}

	promptText := canonicalizePrompt(parsed, isChat)

	acquired, overloaded := r.acquireSlot(req.Context())
	if overloaded {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusServiceUnavailable)
		_, _ = w.Write([]byte(`{"error":{"message":"replica overloaded: waiting queue full","type":"server_error"}}`))
		return
	}
	if !acquired {
		return
	}
	defer r.releaseSlot()

	// KV cache lookup and prefix-aware prefill latency.
	blockHashes := r.cache.HashPrompt(promptText)
	cachedBlocks, uncachedBlocks := r.cache.LookupAndInsert(blockHashes)
	prefillLatency := time.Duration(cachedBlocks)*r.cfg.CachedBlockLatency +
		time.Duration(uncachedBlocks)*r.cfg.UncachedBlockLatency

	if !sleepCtx(req.Context(), prefillLatency) {
		return
	}

	reqID := r.nextRequestID(isChat)
	created := r.clk.Now().Unix()

	if parsed.Stream {
		r.writeStreamResponse(w, req.Context(), reqID, model, created, maxTokens, isChat)
		return
	}
	r.writeJSONResponse(w, req.Context(), reqID, model, created, len(blockHashes), maxTokens, isChat)
}

func (r *Replica) nextRequestID(isChat bool) string {
	seq := r.reqSeq.Add(1)
	if isChat {
		return fmt.Sprintf("chatcmpl-%s-%d", r.cfg.ID, seq)
	}
	return fmt.Sprintf("cmpl-%s-%d", r.cfg.ID, seq)
}

func (r *Replica) writeStreamResponse(
	w http.ResponseWriter,
	ctx context.Context,
	reqID, model string,
	created int64,
	maxTokens int,
	isChat bool,
) {
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.Header().Set("X-Accel-Buffering", "no")
	w.WriteHeader(http.StatusOK)

	flusher, canFlush := w.(http.Flusher)
	if canFlush {
		flusher.Flush()
	}

	for i := 0; i < maxTokens; i++ {
		if i > 0 {
			if !sleepCtx(ctx, r.cfg.DecodeTokenLatency) {
				return
			}
		} else if ctx.Err() != nil {
			return
		}

		tok := fmt.Sprintf("tok%d ", i)
		chunk, err := marshalStreamChunk(reqID, model, created, tok, nil, isChat)
		if err != nil {
			return
		}
		if _, err := fmt.Fprintf(w, "data: %s\n\n", chunk); err != nil {
			return
		}
		if canFlush {
			flusher.Flush()
		}
	}

	if ctx.Err() != nil {
		return
	}

	stopReason := "stop"
	stopChunk, err := marshalStreamChunk(reqID, model, created, "", &stopReason, isChat)
	if err != nil {
		return
	}
	if _, err := fmt.Fprintf(w, "data: %s\n\n", stopChunk); err != nil {
		return
	}
	_, _ = w.Write([]byte("data: [DONE]\n\n"))
	if canFlush {
		flusher.Flush()
	}
}

func (r *Replica) writeJSONResponse(
	w http.ResponseWriter,
	ctx context.Context,
	reqID, model string,
	created int64,
	promptBlocks, maxTokens int,
	isChat bool,
) {
	decodeLatency := time.Duration(maxTokens) * r.cfg.DecodeTokenLatency
	if !sleepCtx(ctx, decodeLatency) {
		return
	}

	var sb strings.Builder
	for i := 0; i < maxTokens; i++ {
		fmt.Fprintf(&sb, "tok%d ", i)
	}
	content := sb.String()

	var resp any
	if isChat {
		resp = map[string]any{
			"id":      reqID,
			"object":  "chat.completion",
			"created": created,
			"model":   model,
			"choices": []map[string]any{
				{
					"index": 0,
					"message": map[string]any{
						"role":    "assistant",
						"content": content,
					},
					"finish_reason": "stop",
				},
			},
			"usage": map[string]any{
				"prompt_tokens":     promptBlocks,
				"completion_tokens": maxTokens,
				"total_tokens":      promptBlocks + maxTokens,
			},
		}
	} else {
		resp = map[string]any{
			"id":      reqID,
			"object":  "text_completion",
			"created": created,
			"model":   model,
			"choices": []map[string]any{
				{
					"index":         0,
					"text":          content,
					"finish_reason": "stop",
				},
			},
			"usage": map[string]any{
				"prompt_tokens":     promptBlocks,
				"completion_tokens": maxTokens,
				"total_tokens":      promptBlocks + maxTokens,
			},
		}
	}

	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	_ = json.NewEncoder(w).Encode(resp)
}

func marshalStreamChunk(
	reqID, model string,
	created int64,
	content string,
	finishReason *string,
	isChat bool,
) ([]byte, error) {
	if isChat {
		delta := map[string]any{}
		if content != "" {
			delta["content"] = content
		}
		payload := map[string]any{
			"id":      reqID,
			"object":  "chat.completion.chunk",
			"created": created,
			"model":   model,
			"choices": []map[string]any{
				{
					"index":         0,
					"delta":         delta,
					"finish_reason": finishReason,
				},
			},
		}
		return json.Marshal(payload)
	}

	payload := map[string]any{
		"id":      reqID,
		"object":  "text_completion",
		"created": created,
		"model":   model,
		"choices": []map[string]any{
			{
				"index":         0,
				"text":          content,
				"finish_reason": finishReason,
			},
		},
	}
	return json.Marshal(payload)
}

func (r *Replica) handleMetrics(w http.ResponseWriter, req *http.Request) {
	if req.Method != http.MethodGet {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	st := r.Stats()
	w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
	w.WriteHeader(http.StatusOK)
	fmt.Fprintf(w,
		"# HELP vllm:gpu_cache_usage_perc GPU KV-cache usage. 1 means 100 percent usage.\n"+
			"# TYPE vllm:gpu_cache_usage_perc gauge\n"+
			"vllm:gpu_cache_usage_perc %.6f\n"+
			"# HELP vllm:kv_cache_usage_perc KV-cache usage. 1 means 100 percent usage.\n"+
			"# TYPE vllm:kv_cache_usage_perc gauge\n"+
			"vllm:kv_cache_usage_perc %.6f\n"+
			"# HELP vllm:num_requests_waiting Number of requests waiting to be processed.\n"+
			"# TYPE vllm:num_requests_waiting gauge\n"+
			"vllm:num_requests_waiting %d\n"+
			"# HELP vllm:num_requests_running Number of requests currently running on GPU.\n"+
			"# TYPE vllm:num_requests_running gauge\n"+
			"vllm:num_requests_running %d\n"+
			"# HELP vllm:prefix_cache_hits_total Number of prefix cache hits.\n"+
			"# TYPE vllm:prefix_cache_hits_total counter\n"+
			"vllm:prefix_cache_hits_total %d\n"+
			"# HELP vllm:prefix_cache_queries_total Number of prefix cache queries.\n"+
			"# TYPE vllm:prefix_cache_queries_total counter\n"+
			"vllm:prefix_cache_queries_total %d\n",
		st.KVCacheUsage,
		st.KVCacheUsage,
		st.Waiting,
		st.Running,
		st.PrefixHits,
		st.PrefixQueries,
	)
}

func (r *Replica) handleHealthz(w http.ResponseWriter, req *http.Request) {
	if req.Method != http.MethodGet {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	_ = json.NewEncoder(w).Encode(map[string]string{
		"status": "ok",
		"id":     r.cfg.ID,
	})
}

func canonicalizePrompt(req completionRequest, isChat bool) string {
	if isChat && len(req.Messages) > 0 {
		var sb strings.Builder
		for _, m := range req.Messages {
			sb.WriteString(m.Role)
			sb.WriteString(": ")
			sb.WriteString(extractText(m.Content))
			sb.WriteByte('\n')
		}
		return sb.String()
	}
	if len(req.Prompt) > 0 {
		return extractPrompt(req.Prompt)
	}
	return ""
}

func extractText(raw json.RawMessage) string {
	if len(raw) == 0 {
		return ""
	}
	var s string
	if err := json.Unmarshal(raw, &s); err == nil {
		return s
	}
	var parts []struct {
		Type string `json:"type"`
		Text string `json:"text"`
	}
	if err := json.Unmarshal(raw, &parts); err == nil {
		var sb strings.Builder
		for _, p := range parts {
			if p.Text != "" {
				sb.WriteString(p.Text)
			}
		}
		return sb.String()
	}
	return string(raw)
}

func extractPrompt(raw json.RawMessage) string {
	var s string
	if err := json.Unmarshal(raw, &s); err == nil {
		return s
	}
	var arr []string
	if err := json.Unmarshal(raw, &arr); err == nil {
		return strings.Join(arr, "\n")
	}
	return string(raw)
}

func sleepCtx(ctx context.Context, d time.Duration) bool {
	if d <= 0 {
		return ctx.Err() == nil
	}
	timer := time.NewTimer(d)
	defer timer.Stop()
	select {
	case <-timer.C:
		return true
	case <-ctx.Done():
		return false
	}
}
