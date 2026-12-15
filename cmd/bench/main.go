package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"math/rand"
	"net"
	"net/http"
	"os"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/dasuzuki1/kvrouter/internal/metrics"
	"github.com/dasuzuki1/kvrouter/internal/mockvllm"
	"github.com/dasuzuki1/kvrouter/internal/prefix"
	"github.com/dasuzuki1/kvrouter/internal/proxy"
	"github.com/dasuzuki1/kvrouter/internal/router"
)

const (
	transportInMem = "inmem"
	transportTCP   = "tcp"

	scenarioAll          = "all"
	scenarioSharedPrefix = "shared-prefix"
	scenarioHotBurst     = "hot-burst"

	defaultReplicas              = 4
	defaultSeed            int64 = 42
	defaultScrapeInterval        = 25 * time.Millisecond
	defaultBlockSize             = 256
	defaultSharedPrefixReq       = 160
	defaultSharedPrefixC         = 12
	defaultHotBurstReq           = 120
	defaultHotBurstC             = 16
)

var benchmarkPolicies = []router.Strategy{
	router.StrategyRoundRobin,
	router.StrategyLeastConn,
	router.StrategyPrefixOnly,
	router.StrategyPrefixLoad,
}

// pipeListener is an in-memory net.Listener backed by net.Pipe so real HTTP/1.1
// streaming runs deterministically without OS socket bindings or port conflicts.
type pipeListener struct {
	conns  chan net.Conn
	closed chan struct{}
	once   sync.Once
}

func newPipeListener() *pipeListener {
	return &pipeListener{
		conns:  make(chan net.Conn),
		closed: make(chan struct{}),
	}
}

func (l *pipeListener) Accept() (net.Conn, error) {
	select {
	case c := <-l.conns:
		return c, nil
	case <-l.closed:
		return nil, net.ErrClosed
	}
}

func (l *pipeListener) Close() error {
	l.once.Do(func() { close(l.closed) })
	return nil
}

func (l *pipeListener) Addr() net.Addr {
	return &net.TCPAddr{IP: net.IPv4(127, 0, 0, 1), Port: 80}
}

func (l *pipeListener) DialContext(ctx context.Context, _, _ string) (net.Conn, error) {
	clientConn, serverConn := net.Pipe()
	select {
	case l.conns <- serverConn:
		return clientConn, nil
	case <-l.closed:
		_ = clientConn.Close()
		_ = serverConn.Close()
		return nil, &net.OpError{Op: "dial", Net: "pipe", Err: errors.New("connection refused")}
	case <-ctx.Done():
		_ = clientConn.Close()
		_ = serverConn.Close()
		return nil, ctx.Err()
	}
}

// pipeDialer routes in-memory dials by host:port to registered pipeListeners.
type pipeDialer struct {
	mu        sync.RWMutex
	listeners map[string]*pipeListener
}

func newPipeDialer() *pipeDialer {
	return &pipeDialer{
		listeners: make(map[string]*pipeListener),
	}
}

func (d *pipeDialer) register(addr string, ln *pipeListener) {
	d.mu.Lock()
	d.listeners[addr] = ln
	d.mu.Unlock()
}

func (d *pipeDialer) DialContext(ctx context.Context, network, addr string) (net.Conn, error) {
	d.mu.RLock()
	ln := d.listeners[addr]
	d.mu.RUnlock()
	if ln == nil {
		return nil, &net.OpError{Op: "dial", Net: network, Err: errors.New("connection refused")}
	}
	return ln.DialContext(ctx, network, addr)
}

// zipfGenerator samples indices in [0, n-1] with P(k) proportional to 1/(k+1)^s.
type zipfGenerator struct {
	cdf []float64
	rng *rand.Rand
}

func newZipfGenerator(n int, s float64, rng *rand.Rand) *zipfGenerator {
	cdf := make([]float64, n)
	var sum float64
	for i := 0; i < n; i++ {
		sum += 1.0 / math.Pow(float64(i+1), s)
		cdf[i] = sum
	}
	for i := range cdf {
		cdf[i] /= sum
	}
	if n > 0 {
		cdf[n-1] = 1.0
	}
	return &zipfGenerator{cdf: cdf, rng: rng}
}

func (z *zipfGenerator) Int() int {
	if len(z.cdf) <= 1 {
		return 0
	}
	u := z.rng.Float64()
	idx := sort.SearchFloat64s(z.cdf, u)
	if idx >= len(z.cdf) {
		return len(z.cdf) - 1
	}
	return idx
}

func generateSystemPrompts(count int, seed int64) []string {
	rng := rand.New(rand.NewSource(seed ^ 0x51a7f00d))
	prompts := make([]string, count)
	words := []string{
		"architecture", "retrieval", "context", "inference", "prefill", "latency",
		"throughput", "telemetry", "kvcache", "scheduling", "policy", "token",
		"replica", "cluster", "streaming", "quantization", "attention", "routing",
		"memory", "bandwidth", "pipeline", "affinity", "sharding", "locality",
	}
	for i := 0; i < count; i++ {
		// Target ~3.5 KiB (~14 blocks of 256B) per shared system prompt.
		targetLen := 3328 + (i%3)*256 // 13..15 blocks
		var sb strings.Builder
		sb.Grow(targetLen + 64)
		fmt.Fprintf(&sb, "System Persona #%02d [tenant=org-%02d, domain=rag-v2]: ", i, i)
		for sb.Len() < targetLen {
			w := words[rng.Intn(len(words))]
			fmt.Fprintf(&sb, "doc%02d_%s_%04x ", i, w, rng.Intn(0xffff))
		}
		prompts[i] = sb.String()[:targetLen]
	}
	return prompts
}

func buildUserQuery(reqIdx int, rng *rand.Rand) string {
	var sb strings.Builder
	sb.Grow(280)
	fmt.Fprintf(&sb, "User request #%05d: summarize findings for ticket-%06x ", reqIdx, rng.Intn(0xffffff))
	for sb.Len() < 256 {
		fmt.Fprintf(&sb, "seg%04x ", rng.Intn(0xffff))
	}
	return sb.String()[:256]
}

func marshalChatPayload(systemPrompt, userQuery string, maxTokens int) ([]byte, error) {
	body := map[string]any{
		"model":      "llama-3-8b-instruct",
		"stream":     true,
		"max_tokens": maxTokens,
		"messages": []map[string]string{
			{"role": "system", "content": systemPrompt},
			{"role": "user", "content": userQuery},
		},
	}
	return json.Marshal(body)
}

func buildSharedPrefixWorkload(numRequests int, seed int64) ([][]byte, error) {
	prompts := generateSystemPrompts(16, seed)
	rng := rand.New(rand.NewSource(seed))
	zipf := newZipfGenerator(len(prompts), 1.2, rng)

	payloads := make([][]byte, numRequests)
	for i := 0; i < numRequests; i++ {
		sys := prompts[zipf.Int()]
		usr := buildUserQuery(i, rng)
		b, err := marshalChatPayload(sys, usr, 8)
		if err != nil {
			return nil, err
		}
		payloads[i] = b
	}
	return payloads, nil
}

func buildHotBurstWorkload(numRequests int, seed int64) ([][]byte, error) {
	prompts := generateSystemPrompts(8, seed^0x0b057)
	hotPrompt := prompts[0]
	bgPrompts := prompts[1:]
	rng := rand.New(rand.NewSource(seed))

	payloads := make([][]byte, numRequests)
	for i := 0; i < numRequests; i++ {
		var sys string
		if rng.Float64() < 0.70 {
			sys = hotPrompt
		} else {
			sys = bgPrompts[rng.Intn(len(bgPrompts))]
		}
		usr := buildUserQuery(i, rng)
		b, err := marshalChatPayload(sys, usr, 16)
		if err != nil {
			return nil, err
		}
		payloads[i] = b
	}
	return payloads, nil
}

type scenarioSpec struct {
	Name        string
	Title       string
	NumRequests int
	Concurrency int
	ReplicaCfg  mockvllm.Config
	RouterCfg   router.Config
	ProxyCfg    proxy.Config
	Payloads    [][]byte
}

func makeSharedPrefixScenario(numRequests, concurrency int, seed int64) (scenarioSpec, error) {
	if numRequests <= 0 {
		numRequests = defaultSharedPrefixReq
	}
	if concurrency <= 0 {
		concurrency = defaultSharedPrefixC
	}
	payloads, err := buildSharedPrefixWorkload(numRequests, seed)
	if err != nil {
		return scenarioSpec{}, err
	}

	rCfg := router.DefaultConfig()
	// mockvllm.KVCache.Usage() reports cumulative LRU occupancy (which monotonically
	// fills to 1.0 as unique user suffixes enter the LRU). Setting KVThreshold and
	// KVDecayThreshold above 1.0 keeps prefix affinity active while BoundedLoadFactor
	// and queue load drive load balancing and spillover.
	rCfg.KVThreshold = 1.05
	rCfg.KVDecayThreshold = 1.05

	return scenarioSpec{
		Name:        scenarioSharedPrefix,
		Title:       "Scenario A — Shared-Prefix Multi-Turn / RAG",
		NumRequests: numRequests,
		Concurrency: concurrency,
		ReplicaCfg: mockvllm.Config{
			MaxBlocks:            80,
			BlockSize:            defaultBlockSize,
			MaxRunning:           2,
			MaxWaiting:           32,
			UncachedBlockLatency: 4 * time.Millisecond,
			CachedBlockLatency:   150 * time.Microsecond,
			DecodeTokenLatency:   1 * time.Millisecond,
			DefaultMaxTokens:     8,
		},
		RouterCfg: rCfg,
		ProxyCfg:  proxy.DefaultConfig(),
		Payloads:  payloads,
	}, nil
}

func makeHotBurstScenario(numRequests, concurrency int, seed int64) (scenarioSpec, error) {
	if numRequests <= 0 {
		numRequests = defaultHotBurstReq
	}
	if concurrency <= 0 {
		concurrency = defaultHotBurstC
	}
	payloads, err := buildHotBurstWorkload(numRequests, seed)
	if err != nil {
		return scenarioSpec{}, err
	}

	rCfg := router.DefaultConfig()
	rCfg.KVThreshold = 1.05
	rCfg.KVDecayThreshold = 1.05
	rCfg.BoundedLoadFactor = 1.25
	rCfg.MinBoundedCap = 2

	// Disable proxy retries (-1) identically for all 4 policies so 503 overload
	// responses from saturated replicas surface directly and honestly.
	pCfg := proxy.DefaultConfig()
	pCfg.MaxRetries = -1

	return scenarioSpec{
		Name:        scenarioHotBurst,
		Title:       "Scenario B — Hot-Prefix Burst / Saturation",
		NumRequests: numRequests,
		Concurrency: concurrency,
		ReplicaCfg: mockvllm.Config{
			MaxBlocks:            96,
			BlockSize:            defaultBlockSize,
			MaxRunning:           3,
			MaxWaiting:           6,
			UncachedBlockLatency: 4 * time.Millisecond,
			CachedBlockLatency:   150 * time.Microsecond,
			DecodeTokenLatency:   3 * time.Millisecond,
			DefaultMaxTokens:     16,
		},
		RouterCfg: rCfg,
		ProxyCfg:  pCfg,
		Payloads:  payloads,
	}, nil
}

type benchCluster struct {
	replicas     []*mockvllm.Replica
	replicaSrvs  []*http.Server
	proxySrv     *http.Server
	router       *router.Router
	metrics      *metrics.RouterMetrics
	client       *http.Client
	proxyURL     string
	stopScraper  context.CancelFunc
	scraperDone  chan struct{}
	transports   []*http.Transport
	serveWaitGrp sync.WaitGroup
}

func startBenchCluster(
	numReplicas int,
	transportMode string,
	baseReplicaCfg mockvllm.Config,
	rCfg router.Config,
	pCfg proxy.Config,
) (*benchCluster, error) {
	if transportMode != transportInMem && transportMode != transportTCP {
		return nil, fmt.Errorf("unsupported transport %q (want %q or %q)", transportMode, transportInMem, transportTCP)
	}
	if numReplicas <= 0 {
		return nil, fmt.Errorf("replicas must be > 0, got %d", numReplicas)
	}

	reg := metrics.NewRegistry()
	m := metrics.NewRouterMetrics(reg)
	ext := prefix.NewExtractor(prefix.ByteChunkTokenizer{
		BlockSize: baseReplicaCfg.BlockSize,
		MaxChunks: prefix.DefaultMaxChunks,
	})
	store := prefix.NewPrefixStore(prefix.StoreConfig{})
	rt := router.New(rCfg, store, m)

	c := &benchCluster{
		router:      rt,
		metrics:     m,
		scraperDone: make(chan struct{}),
	}

	var dialer *pipeDialer
	if transportMode == transportInMem {
		dialer = newPipeDialer()
	}

	targets := make([]metrics.ScrapeTarget, 0, numReplicas)
	for i := 0; i < numReplicas; i++ {
		rc := baseReplicaCfg
		rc.ID = fmt.Sprintf("replica-%d", i)
		rep := mockvllm.NewReplica(rc)

		var (
			ln      net.Listener
			baseURL string
			err     error
		)
		if transportMode == transportInMem {
			pln := newPipeListener()
			host := fmt.Sprintf("%s.local:80", rc.ID)
			dialer.register(host, pln)
			ln = pln
			baseURL = "http://" + host
		} else {
			ln, err = net.Listen("tcp", "127.0.0.1:0")
			if err != nil {
				c.Close()
				return nil, fmt.Errorf("listen replica %s: %w", rc.ID, err)
			}
			baseURL = "http://" + ln.Addr().String()
		}

		srv := &http.Server{Handler: rep}
		c.serveWaitGrp.Add(1)
		go func(s *http.Server, l net.Listener) {
			defer c.serveWaitGrp.Done()
			_ = s.Serve(l)
		}(srv, ln)

		rt.AddReplica(rc.ID, baseURL)
		targets = append(targets, metrics.ScrapeTarget{
			ID:         rc.ID,
			MetricsURL: baseURL + "/metrics",
		})
		c.replicas = append(c.replicas, rep)
		c.replicaSrvs = append(c.replicaSrvs, srv)
	}

	upstreamTransport := &http.Transport{
		DisableCompression:    true,
		MaxIdleConns:          128,
		MaxIdleConnsPerHost:   64,
		IdleConnTimeout:       30 * time.Second,
		ResponseHeaderTimeout: 15 * time.Second,
	}
	scraperTransport := &http.Transport{
		DisableCompression:  true,
		MaxIdleConns:        32,
		MaxIdleConnsPerHost: 8,
		IdleConnTimeout:     30 * time.Second,
	}
	if transportMode == transportInMem {
		upstreamTransport.DialContext = dialer.DialContext
		scraperTransport.DialContext = dialer.DialContext
	}
	c.transports = append(c.transports, upstreamTransport, scraperTransport)

	pCfg.Transport = upstreamTransport
	proxyHandler := proxy.NewServer(pCfg, rt, ext, m, reg)

	var (
		proxyLn net.Listener
		err     error
	)
	clientTransport := &http.Transport{
		DisableCompression:  true,
		MaxIdleConns:        128,
		MaxIdleConnsPerHost: 128,
		IdleConnTimeout:     30 * time.Second,
	}
	if transportMode == transportInMem {
		pln := newPipeListener()
		proxyLn = pln
		c.proxyURL = "http://kvrouter.local"
		clientTransport.DialContext = pln.DialContext
	} else {
		proxyLn, err = net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			c.Close()
			return nil, fmt.Errorf("listen proxy: %w", err)
		}
		c.proxyURL = "http://" + proxyLn.Addr().String()
	}
	c.transports = append(c.transports, clientTransport)

	c.proxySrv = &http.Server{Handler: proxyHandler}
	c.serveWaitGrp.Add(1)
	go func() {
		defer c.serveWaitGrp.Done()
		_ = c.proxySrv.Serve(proxyLn)
	}()

	c.client = &http.Client{
		Transport: clientTransport,
		Timeout:   30 * time.Second,
	}

	scraper := metrics.NewScraper(targets, metrics.AutoAdapter{}, rt.UpdateTelemetry)
	scraper.Interval = defaultScrapeInterval
	scraper.Timeout = 2 * time.Second
	scraper.Client = &http.Client{
		Transport: scraperTransport,
		Timeout:   2 * time.Second,
	}

	scrapeCtx, cancel := context.WithCancel(context.Background())
	c.stopScraper = cancel
	go func() {
		defer close(c.scraperDone)
		scraper.Run(scrapeCtx)
	}()

	// Perform one synchronous initial scrape so replicas start with fresh telemetry.
	scraper.ScrapeOnce(scrapeCtx)

	return c, nil
}

func (c *benchCluster) Close() {
	if c.stopScraper != nil {
		c.stopScraper()
		<-c.scraperDone
	}
	for _, tr := range c.transports {
		tr.CloseIdleConnections()
	}
	if c.proxySrv != nil {
		_ = c.proxySrv.Close()
	}
	for _, srv := range c.replicaSrvs {
		_ = srv.Close()
	}
	c.serveWaitGrp.Wait()
}

type policyResult struct {
	Policy     router.Strategy
	KVHitRate  float64
	P50TTFT    time.Duration
	P95TTFT    time.Duration
	P99TTFT    time.Duration
	Throughput float64
	Errors     int
	Spillovers int64
}

func runPolicy(
	spec scenarioSpec,
	policy router.Strategy,
	numReplicas int,
	transportMode string,
) (policyResult, error) {
	rCfg := spec.RouterCfg
	rCfg.Strategy = policy

	cluster, err := startBenchCluster(numReplicas, transportMode, spec.ReplicaCfg, rCfg, spec.ProxyCfg)
	if err != nil {
		return policyResult{}, err
	}
	defer cluster.Close()

	jobs := make(chan []byte, len(spec.Payloads))
	for _, p := range spec.Payloads {
		jobs <- p
	}
	close(jobs)

	var (
		mu       sync.Mutex
		ttfts    = make([]time.Duration, 0, len(spec.Payloads))
		errCount int
		wg       sync.WaitGroup
	)

	workers := spec.Concurrency
	if workers > len(spec.Payloads) {
		workers = len(spec.Payloads)
	}
	if workers < 1 {
		workers = 1
	}

	wallStart := time.Now()
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for payload := range jobs {
				ttft, reqErr := sendStreamingRequest(cluster.client, cluster.proxyURL+"/v1/chat/completions", payload)
				mu.Lock()
				if reqErr != nil {
					errCount++
				} else {
					ttfts = append(ttfts, ttft)
				}
				mu.Unlock()
			}
		}()
	}
	wg.Wait()
	elapsed := time.Since(wallStart)

	sort.Slice(ttfts, func(i, j int) bool { return ttfts[i] < ttfts[j] })

	var totalHits, totalQueries uint64
	for _, rep := range cluster.replicas {
		st := rep.Stats()
		totalHits += st.PrefixHits
		totalQueries += st.PrefixQueries
	}
	var kvHitRate float64
	if totalQueries > 0 {
		kvHitRate = 100.0 * float64(totalHits) / float64(totalQueries)
	}

	var throughput float64
	if elapsed > 0 {
		throughput = float64(len(ttfts)) / elapsed.Seconds()
	}

	return policyResult{
		Policy:     policy,
		KVHitRate:  kvHitRate,
		P50TTFT:    percentile(ttfts, 0.50),
		P95TTFT:    percentile(ttfts, 0.95),
		P99TTFT:    percentile(ttfts, 0.99),
		Throughput: throughput,
		Errors:     errCount,
		Spillovers: int64(cluster.metrics.SpilloversTotal.Value()),
	}, nil
}

func sendStreamingRequest(client *http.Client, url string, payload []byte) (time.Duration, error) {
	start := time.Now()
	resp, err := client.Post(url, "application/json", bytes.NewReader(payload))
	if err != nil {
		return 0, err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		_, _ = io.Copy(io.Discard, resp.Body)
		return 0, fmt.Errorf("unexpected status %d", resp.StatusCode)
	}

	reader := bufio.NewReader(resp.Body)
	var (
		ttft    time.Duration
		gotTTFT bool
	)
	for {
		line, readErr := reader.ReadString('\n')
		if !gotTTFT && strings.HasPrefix(line, "data: ") {
			data := strings.TrimSpace(strings.TrimPrefix(line, "data: "))
			if data != "" && data != "[DONE]" {
				ttft = time.Since(start)
				gotTTFT = true
			}
		}
		if readErr != nil {
			if errors.Is(readErr, io.EOF) {
				break
			}
			return 0, readErr
		}
	}
	if !gotTTFT {
		return 0, errors.New("stream ended without SSE data chunk")
	}
	return ttft, nil
}

// percentile computes the p-th percentile (0.0..1.0) on a pre-sorted slice using nearest-rank.
func percentile(sorted []time.Duration, p float64) time.Duration {
	n := len(sorted)
	if n == 0 {
		return 0
	}
	if p <= 0 {
		return sorted[0]
	}
	if p >= 1 {
		return sorted[n-1]
	}
	idx := int(math.Ceil(p*float64(n))) - 1
	if idx < 0 {
		idx = 0
	}
	if idx >= n {
		idx = n - 1
	}
	return sorted[idx]
}

func formatDurationMS(d time.Duration) string {
	return fmt.Sprintf("%.1fms", float64(d)/float64(time.Millisecond))
}

func formatMarkdownTable(results []policyResult) string {
	var sb strings.Builder
	sb.WriteString("| Policy | KV Hit Rate | P50 TTFT | P95 TTFT | P99 TTFT | Throughput (req/s) | Errors | Spillovers |\n")
	sb.WriteString("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n")
	for _, r := range results {
		fmt.Fprintf(&sb, "| %s | %.1f%% | %s | %s | %s | %.1f | %d | %d |\n",
			r.Policy,
			r.KVHitRate,
			formatDurationMS(r.P50TTFT),
			formatDurationMS(r.P95TTFT),
			formatDurationMS(r.P99TTFT),
			r.Throughput,
			r.Errors,
			r.Spillovers,
		)
	}
	return sb.String()
}

func runScenario(spec scenarioSpec, numReplicas int, transportMode string) ([]policyResult, error) {
	results := make([]policyResult, 0, len(benchmarkPolicies))
	for _, policy := range benchmarkPolicies {
		res, err := runPolicy(spec, policy, numReplicas, transportMode)
		if err != nil {
			return nil, fmt.Errorf("scenario %s policy %s: %w", spec.Name, policy, err)
		}
		results = append(results, res)
	}
	return results, nil
}

func main() {
	replicas := flag.Int("replicas", defaultReplicas, "number of mockvllm backend replicas")
	seed := flag.Int64("seed", defaultSeed, "PRNG seed for reproducible workload generation")
	scenario := flag.String("scenario", scenarioAll, "benchmark scenario to run: all, shared-prefix, or hot-burst")
	transport := flag.String("transport", transportInMem, "HTTP transport: inmem (net.Pipe) or tcp (127.0.0.1:0)")
	requests := flag.Int("requests", 0, "override request count per scenario (0 uses scenario defaults: 160 / 120)")
	concurrency := flag.Int("concurrency", 0, "override worker concurrency per scenario (0 uses scenario defaults: 12 / 16)")
	flag.Parse()

	var specs []scenarioSpec
	switch *scenario {
	case scenarioAll:
		sA, err := makeSharedPrefixScenario(*requests, *concurrency, *seed)
		if err != nil {
			fmt.Fprintf(os.Stderr, "error building shared-prefix scenario: %v\n", err)
			os.Exit(1)
		}
		sB, err := makeHotBurstScenario(*requests, *concurrency, *seed)
		if err != nil {
			fmt.Fprintf(os.Stderr, "error building hot-burst scenario: %v\n", err)
			os.Exit(1)
		}
		specs = append(specs, sA, sB)
	case scenarioSharedPrefix:
		sA, err := makeSharedPrefixScenario(*requests, *concurrency, *seed)
		if err != nil {
			fmt.Fprintf(os.Stderr, "error building shared-prefix scenario: %v\n", err)
			os.Exit(1)
		}
		specs = append(specs, sA)
	case scenarioHotBurst:
		sB, err := makeHotBurstScenario(*requests, *concurrency, *seed)
		if err != nil {
			fmt.Fprintf(os.Stderr, "error building hot-burst scenario: %v\n", err)
			os.Exit(1)
		}
		specs = append(specs, sB)
	default:
		fmt.Fprintf(os.Stderr, "unknown -scenario %q (want all, shared-prefix, or hot-burst)\n", *scenario)
		os.Exit(2)
	}

	totalStart := time.Now()
	for i, spec := range specs {
		if i > 0 {
			fmt.Println()
		}
		fmt.Printf("## %s\n\n", spec.Title)
		fmt.Printf("Replicas: %d | Requests: %d | Concurrency: %d | Seed: %d | Transport: %s\n\n",
			*replicas, spec.NumRequests, spec.Concurrency, *seed, *transport)

		results, err := runScenario(spec, *replicas, *transport)
		if err != nil {
			fmt.Fprintf(os.Stderr, "benchmark failed: %v\n", err)
			os.Exit(1)
		}
		fmt.Print(formatMarkdownTable(results))
	}
	fmt.Printf("\nCompleted in %.2fs\n", time.Since(totalStart).Seconds())
}
