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
	"path/filepath"
	"sort"
	"strconv"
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

	sweepNone        = "none"
	sweepConcurrency = "concurrency"
	sweepThresholds  = "thresholds"

	defaultReplicas              = 4
	defaultSeed            int64 = 42
	defaultScrapeInterval        = 25 * time.Millisecond
	defaultBlockSize             = 256
	defaultSharedPrefixReq       = 160
	defaultSharedPrefixC         = 12
	defaultHotBurstReq           = 120
	defaultHotBurstC             = 16
	defaultSweepReq              = 80
)

var (
	benchmarkPolicies = []router.Strategy{
		router.StrategyRoundRobin,
		router.StrategyLeastConn,
		router.StrategyPrefixOnly,
		router.StrategyPrefixLoad,
	}
	concurrencySweepPolicies = []router.Strategy{
		router.StrategyLeastConn,
		router.StrategyPrefixOnly,
		router.StrategyPrefixLoad,
	}
	defaultSweepConcurrencies = []int{4, 8, 12, 16, 24, 32}
	defaultSweepSeeds         = []int64{1, 2, 3}
	defaultSweepKVThresholds  = []float64{0.80, 0.90, 0.95}
	defaultSweepBoundedLoads  = []float64{1.25, 1.50, 1.80}
)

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
	registry     *metrics.Registry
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
		registry:    reg,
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
	Policy             router.Strategy
	KVHitRate          float64
	PredictedKVHitRate float64
	PredictionDeltaPP  float64
	P50TTFT            time.Duration
	P95TTFT            time.Duration
	P99TTFT            time.Duration
	Throughput         float64
	Errors             int
	Spillovers         int64
}

type policyResultJSON struct {
	Policy             router.Strategy `json:"policy"`
	KVHitRate          float64         `json:"kv_hit_rate"`
	PredictedKVHitRate float64         `json:"predicted_kv_hit_rate"`
	PredictionDeltaPP  float64         `json:"prediction_delta_pp"`
	P50TTFTMS          float64         `json:"p50_ttft_ms"`
	P95TTFTMS          float64         `json:"p95_ttft_ms"`
	P99TTFTMS          float64         `json:"p99_ttft_ms"`
	Throughput         float64         `json:"throughput_rps"`
	Errors             int             `json:"errors"`
	Spillovers         int64           `json:"spillovers"`
}

type scenarioReport struct {
	Name        string             `json:"name"`
	Title       string             `json:"title"`
	NumRequests int                `json:"num_requests"`
	Concurrency int                `json:"concurrency"`
	Results     []policyResultJSON `json:"results"`
}

type concurrencySweepEntry struct {
	Concurrency    int                `json:"concurrency"`
	Policy         router.Strategy    `json:"policy"`
	Seeds          []int64            `json:"seeds"`
	P95TTFTMeanMS  float64            `json:"p95_ttft_mean_ms"`
	P95TTFTMinMS   float64            `json:"p95_ttft_min_ms"`
	P95TTFTMaxMS   float64            `json:"p95_ttft_max_ms"`
	ErrorsMean     float64            `json:"errors_mean"`
	SpilloversMean float64            `json:"spillovers_mean"`
	KVHitRateMean  float64            `json:"kv_hit_rate_mean"`
	Runs           []policyResultJSON `json:"runs"`
}

type thresholdSweepEntry struct {
	KVThreshold float64          `json:"kv_threshold"`
	BoundedLoad float64          `json:"bounded_load"`
	Result      policyResultJSON `json:"result"`
}

type benchReport struct {
	Timestamp        string                  `json:"timestamp"`
	Mode             string                  `json:"mode"`
	Replicas         int                     `json:"replicas"`
	Seed             int64                   `json:"seed"`
	Transport        string                  `json:"transport"`
	KVThreshold      float64                 `json:"kv_threshold,omitempty"`
	BoundedLoad      float64                 `json:"bounded_load,omitempty"`
	Scenarios        []scenarioReport        `json:"scenarios,omitempty"`
	ConcurrencySweep []concurrencySweepEntry `json:"concurrency_sweep,omitempty"`
	ThresholdSweep   []thresholdSweepEntry   `json:"threshold_sweep,omitempty"`
	ElapsedSeconds   float64                 `json:"elapsed_seconds"`
}

func durationMS(d time.Duration) float64 {
	return float64(d) / float64(time.Millisecond)
}

func toPolicyResultJSON(r policyResult) policyResultJSON {
	return policyResultJSON{
		Policy:             r.Policy,
		KVHitRate:          r.KVHitRate,
		PredictedKVHitRate: r.PredictedKVHitRate,
		PredictionDeltaPP:  r.PredictionDeltaPP,
		P50TTFTMS:          durationMS(r.P50TTFT),
		P95TTFTMS:          durationMS(r.P95TTFT),
		P99TTFTMS:          durationMS(r.P99TTFT),
		Throughput:         r.Throughput,
		Errors:             r.Errors,
		Spillovers:         r.Spillovers,
	}
}

func parseHistogramMean(promText, metricName string) (float64, bool) {
	sumPrefix := metricName + "_sum "
	countPrefix := metricName + "_count "
	var (
		sumVal   float64
		countVal float64
		gotSum   bool
		gotCount bool
	)
	scanner := bufio.NewScanner(strings.NewReader(promText))
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if strings.HasPrefix(line, sumPrefix) {
			v, err := strconv.ParseFloat(strings.TrimSpace(strings.TrimPrefix(line, sumPrefix)), 64)
			if err == nil {
				sumVal = v
				gotSum = true
			}
		} else if strings.HasPrefix(line, countPrefix) {
			v, err := strconv.ParseFloat(strings.TrimSpace(strings.TrimPrefix(line, countPrefix)), 64)
			if err == nil {
				countVal = v
				gotCount = true
			}
		}
	}
	if !gotSum || !gotCount || countVal <= 0 {
		return 0, false
	}
	return sumVal / countVal, true
}

func registryHistogramMean(reg *metrics.Registry, metricName string) float64 {
	if reg == nil {
		return 0
	}
	var buf bytes.Buffer
	if _, err := reg.WriteTo(&buf); err != nil {
		return 0
	}
	mean, ok := parseHistogramMean(buf.String(), metricName)
	if !ok {
		return 0
	}
	return mean
}

func applyRouterOverrides(spec *scenarioSpec, kvThreshold, boundedLoad float64) {
	if kvThreshold > 0 {
		spec.RouterCfg.KVThreshold = kvThreshold
		if kvThreshold > 0.05 {
			spec.RouterCfg.KVDecayThreshold = kvThreshold - 0.05
		} else {
			spec.RouterCfg.KVDecayThreshold = kvThreshold
		}
	}
	if boundedLoad > 0 {
		spec.RouterCfg.BoundedLoadFactor = boundedLoad
	}
}

func resolvePolicies(strategyFlag string, defaults []router.Strategy) ([]router.Strategy, error) {
	if strategyFlag == "" || strategyFlag == "all" {
		return defaults, nil
	}
	s := router.Strategy(strategyFlag)
	switch s {
	case router.StrategyRoundRobin, router.StrategyLeastConn, router.StrategyPrefixOnly, router.StrategyPrefixLoad:
		return []router.Strategy{s}, nil
	default:
		return nil, fmt.Errorf("unknown -strategy %q (want all, round-robin, least-connections, prefix-only, or prefix+load)", strategyFlag)
	}
}

func writeJSONReport(path string, report benchReport) error {
	dir := filepath.Dir(path)
	if dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return fmt.Errorf("create output dir %q: %w", dir, err)
		}
	}
	data, err := json.MarshalIndent(report, "", "  ")
	if err != nil {
		return fmt.Errorf("marshal report JSON: %w", err)
	}
	data = append(data, '\n')
	if err := os.WriteFile(path, data, 0o644); err != nil {
		return fmt.Errorf("write report %q: %w", path, err)
	}
	return nil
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

	predictedKVHitRate := 100.0 * registryHistogramMean(cluster.registry, "kvrouter_prefix_match_ratio")
	predictionDeltaPP := predictedKVHitRate - kvHitRate

	return policyResult{
		Policy:             policy,
		KVHitRate:          kvHitRate,
		PredictedKVHitRate: predictedKVHitRate,
		PredictionDeltaPP:  predictionDeltaPP,
		P50TTFT:            percentile(ttfts, 0.50),
		P95TTFT:            percentile(ttfts, 0.95),
		P99TTFT:            percentile(ttfts, 0.99),
		Throughput:         throughput,
		Errors:             errCount,
		Spillovers:         int64(cluster.metrics.SpilloversTotal.Value()),
	}, nil
}

func sendStreamingRequest(client *http.Client, url string, payload []byte) (time.Duration, error) {
	start := time.Now()
	req, err := http.NewRequestWithContext(context.Background(), http.MethodPost, url, bytes.NewReader(payload))
	if err != nil {
		return 0, err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := client.Do(req)
	if err != nil {
		return 0, err
	}
	defer func() { _ = resp.Body.Close() }()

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

func formatPredictionAccuracy(results []policyResult) string {
	if len(results) == 0 {
		return ""
	}
	chosen := results[0]
	for _, r := range results {
		if r.Policy == router.StrategyPrefixLoad {
			chosen = r
			break
		}
	}
	return fmt.Sprintf("Router KV prediction accuracy (%s): predicted %.1f%% vs actual %.1f%% (delta %+.1fpp)\n",
		chosen.Policy, chosen.PredictedKVHitRate, chosen.KVHitRate, chosen.PredictionDeltaPP)
}

func formatConcurrencySweepTable(entries []concurrencySweepEntry) string {
	var sb strings.Builder
	sb.WriteString("| Concurrency | Policy | P95 TTFT Mean (Min–Max) | Errors (Mean) | Spillovers (Mean) |\n")
	sb.WriteString("| ---: | --- | ---: | ---: | ---: |\n")
	for _, e := range entries {
		fmt.Fprintf(&sb, "| %d | %s | %.1fms (%.1f–%.1fms) | %.1f | %.1f |\n",
			e.Concurrency,
			e.Policy,
			e.P95TTFTMeanMS,
			e.P95TTFTMinMS,
			e.P95TTFTMaxMS,
			e.ErrorsMean,
			e.SpilloversMean,
		)
	}
	return sb.String()
}

func formatThresholdSweepTable(entries []thresholdSweepEntry) string {
	var sb strings.Builder
	sb.WriteString("| KV Threshold | Bounded Load | KV Hit Rate | P95 TTFT | P99 TTFT | Errors | Spillovers |\n")
	sb.WriteString("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n")
	for _, e := range entries {
		r := e.Result
		fmt.Fprintf(&sb, "| %.2f | %.2f | %.1f%% | %.1fms | %.1fms | %d | %d |\n",
			e.KVThreshold,
			e.BoundedLoad,
			r.KVHitRate,
			r.P95TTFTMS,
			r.P99TTFTMS,
			r.Errors,
			r.Spillovers,
		)
	}
	return sb.String()
}

func runScenarioPolicies(spec scenarioSpec, policies []router.Strategy, numReplicas int, transportMode string) ([]policyResult, error) {
	results := make([]policyResult, 0, len(policies))
	for _, policy := range policies {
		res, err := runPolicy(spec, policy, numReplicas, transportMode)
		if err != nil {
			return nil, fmt.Errorf("scenario %s policy %s: %w", spec.Name, policy, err)
		}
		results = append(results, res)
	}
	return results, nil
}

func runConcurrencySweep(
	concurrencies []int,
	seeds []int64,
	policies []router.Strategy,
	reqsPerRun int,
	numReplicas int,
	transportMode string,
	kvThreshold float64,
	boundedLoad float64,
	modifySpec func(*scenarioSpec),
) ([]concurrencySweepEntry, error) {
	if reqsPerRun <= 0 {
		reqsPerRun = defaultSweepReq
	}
	entries := make([]concurrencySweepEntry, 0, len(concurrencies)*len(policies))
	for _, c := range concurrencies {
		// Pre-build scenario specs per seed so every policy sees identical payloads.
		seedSpecs := make([]scenarioSpec, len(seeds))
		for i, seed := range seeds {
			spec, err := makeHotBurstScenario(reqsPerRun, c, seed)
			if err != nil {
				return nil, fmt.Errorf("concurrency %d seed %d: %w", c, seed, err)
			}
			applyRouterOverrides(&spec, kvThreshold, boundedLoad)
			if modifySpec != nil {
				modifySpec(&spec)
			}
			seedSpecs[i] = spec
		}

		for _, policy := range policies {
			runs := make([]policyResultJSON, 0, len(seeds))
			var (
				p95Sum       float64
				p95Min       = math.Inf(1)
				p95Max       = math.Inf(-1)
				errSum       float64
				spillSum     float64
				kvHitRateSum float64
			)
			for i, spec := range seedSpecs {
				res, err := runPolicy(spec, policy, numReplicas, transportMode)
				if err != nil {
					return nil, fmt.Errorf("sweep concurrency=%d seed=%d policy=%s: %w", c, seeds[i], policy, err)
				}
				jRes := toPolicyResultJSON(res)
				runs = append(runs, jRes)
				p95 := jRes.P95TTFTMS
				p95Sum += p95
				if p95 < p95Min {
					p95Min = p95
				}
				if p95 > p95Max {
					p95Max = p95
				}
				errSum += float64(res.Errors)
				spillSum += float64(res.Spillovers)
				kvHitRateSum += res.KVHitRate
			}
			n := float64(len(seeds))
			seedsCopy := append([]int64(nil), seeds...)
			entries = append(entries, concurrencySweepEntry{
				Concurrency:    c,
				Policy:         policy,
				Seeds:          seedsCopy,
				P95TTFTMeanMS:  p95Sum / n,
				P95TTFTMinMS:   p95Min,
				P95TTFTMaxMS:   p95Max,
				ErrorsMean:     errSum / n,
				SpilloversMean: spillSum / n,
				KVHitRateMean:  kvHitRateSum / n,
				Runs:           runs,
			})
		}
	}
	return entries, nil
}

func runThresholdSweep(
	kvThresholds []float64,
	boundedLoads []float64,
	reqsPerRun int,
	concurrency int,
	seed int64,
	numReplicas int,
	transportMode string,
	modifySpec func(*scenarioSpec),
) ([]thresholdSweepEntry, error) {
	if reqsPerRun <= 0 {
		reqsPerRun = defaultHotBurstReq
	}
	if concurrency <= 0 {
		concurrency = defaultHotBurstC
	}
	baseSpec, err := makeHotBurstScenario(reqsPerRun, concurrency, seed)
	if err != nil {
		return nil, err
	}
	if modifySpec != nil {
		modifySpec(&baseSpec)
	}

	entries := make([]thresholdSweepEntry, 0, len(kvThresholds)*len(boundedLoads))
	for _, kvT := range kvThresholds {
		for _, bLoad := range boundedLoads {
			spec := baseSpec
			applyRouterOverrides(&spec, kvT, bLoad)
			res, err := runPolicy(spec, router.StrategyPrefixLoad, numReplicas, transportMode)
			if err != nil {
				return nil, fmt.Errorf("threshold sweep kv=%.2f bounded=%.2f: %w", kvT, bLoad, err)
			}
			entries = append(entries, thresholdSweepEntry{
				KVThreshold: kvT,
				BoundedLoad: bLoad,
				Result:      toPolicyResultJSON(res),
			})
		}
	}
	return entries, nil
}

func main() {
	replicas := flag.Int("replicas", defaultReplicas, "number of mockvllm backend replicas")
	seed := flag.Int64("seed", defaultSeed, "PRNG seed for reproducible workload generation")
	scenario := flag.String("scenario", scenarioAll, "benchmark scenario to run: all, shared-prefix, or hot-burst")
	transport := flag.String("transport", transportInMem, "HTTP transport: inmem (net.Pipe) or tcp (127.0.0.1:0)")
	requests := flag.Int("requests", 0, "override request count per scenario (0 uses scenario defaults: 160 / 120)")
	concurrency := flag.Int("concurrency", 0, "override worker concurrency per scenario (0 uses scenario defaults: 12 / 16)")
	outPath := flag.String("out", "", "optional path to write structured JSON benchmark results")
	strategy := flag.String("strategy", "all", "policy filter: all, round-robin, least-connections, prefix-only, or prefix+load")
	kvThreshold := flag.Float64("kv-threshold", 0, "override router KVThreshold (0 uses scenario default)")
	boundedLoad := flag.Float64("bounded-load", 0, "override router BoundedLoadFactor (0 uses scenario default)")
	sweep := flag.String("sweep", sweepNone, "sweep mode: none, concurrency, or thresholds")
	flag.Parse()

	if *kvThreshold < 0 {
		fmt.Fprintf(os.Stderr, "-kv-threshold must be >= 0, got %v\n", *kvThreshold)
		os.Exit(2)
	}
	if *boundedLoad < 0 {
		fmt.Fprintf(os.Stderr, "-bounded-load must be >= 0, got %v\n", *boundedLoad)
		os.Exit(2)
	}

	totalStart := time.Now()
	report := benchReport{
		Timestamp:   totalStart.UTC().Format(time.RFC3339),
		Replicas:    *replicas,
		Seed:        *seed,
		Transport:   *transport,
		KVThreshold: *kvThreshold,
		BoundedLoad: *boundedLoad,
	}

	switch *sweep {
	case sweepNone:
		report.Mode = "benchmark"
		policies, err := resolvePolicies(*strategy, benchmarkPolicies)
		if err != nil {
			fmt.Fprintf(os.Stderr, "%v\n", err)
			os.Exit(2)
		}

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

		for i, spec := range specs {
			applyRouterOverrides(&spec, *kvThreshold, *boundedLoad)
			if i > 0 {
				fmt.Println()
			}
			fmt.Printf("## %s\n\n", spec.Title)
			fmt.Printf("Replicas: %d | Requests: %d | Concurrency: %d | Seed: %d | Transport: %s\n\n",
				*replicas, spec.NumRequests, spec.Concurrency, *seed, *transport)

			results, err := runScenarioPolicies(spec, policies, *replicas, *transport)
			if err != nil {
				fmt.Fprintf(os.Stderr, "benchmark failed: %v\n", err)
				os.Exit(1)
			}
			fmt.Print(formatMarkdownTable(results))
			fmt.Print(formatPredictionAccuracy(results))

			jResults := make([]policyResultJSON, len(results))
			for j, r := range results {
				jResults[j] = toPolicyResultJSON(r)
			}
			report.Scenarios = append(report.Scenarios, scenarioReport{
				Name:        spec.Name,
				Title:       spec.Title,
				NumRequests: spec.NumRequests,
				Concurrency: spec.Concurrency,
				Results:     jResults,
			})
		}

	case sweepConcurrency:
		report.Mode = "sweep:concurrency"
		policies, err := resolvePolicies(*strategy, concurrencySweepPolicies)
		if err != nil {
			fmt.Fprintf(os.Stderr, "%v\n", err)
			os.Exit(2)
		}
		reqsPerRun := *requests
		if reqsPerRun <= 0 {
			reqsPerRun = defaultSweepReq
		}
		fmt.Printf("## Concurrency Sweep — Scenario B (Hot-Prefix Burst)\n\n")
		fmt.Printf("Replicas: %d | Requests/run: %d | Seeds: %v | Transport: %s\n\n",
			*replicas, reqsPerRun, defaultSweepSeeds, *transport)

		entries, err := runConcurrencySweep(
			defaultSweepConcurrencies,
			defaultSweepSeeds,
			policies,
			reqsPerRun,
			*replicas,
			*transport,
			*kvThreshold,
			*boundedLoad,
			nil,
		)
		if err != nil {
			fmt.Fprintf(os.Stderr, "concurrency sweep failed: %v\n", err)
			os.Exit(1)
		}
		fmt.Print(formatConcurrencySweepTable(entries))
		report.ConcurrencySweep = entries

	case sweepThresholds:
		report.Mode = "sweep:thresholds"
		reqsPerRun := *requests
		if reqsPerRun <= 0 {
			reqsPerRun = defaultHotBurstReq
		}
		conc := *concurrency
		if conc <= 0 {
			conc = defaultHotBurstC
		}
		fmt.Printf("## Threshold Sensitivity Sweep — Scenario B (prefix+load)\n\n")
		fmt.Printf("Replicas: %d | Requests/run: %d | Concurrency: %d | Seed: %d | Transport: %s\n\n",
			*replicas, reqsPerRun, conc, *seed, *transport)

		entries, err := runThresholdSweep(
			defaultSweepKVThresholds,
			defaultSweepBoundedLoads,
			reqsPerRun,
			conc,
			*seed,
			*replicas,
			*transport,
			nil,
		)
		if err != nil {
			fmt.Fprintf(os.Stderr, "threshold sweep failed: %v\n", err)
			os.Exit(1)
		}
		fmt.Print(formatThresholdSweepTable(entries))
		report.ThresholdSweep = entries

	default:
		fmt.Fprintf(os.Stderr, "unknown -sweep %q (want none, concurrency, or thresholds)\n", *sweep)
		os.Exit(2)
	}

	report.ElapsedSeconds = time.Since(totalStart).Seconds()
	if *outPath != "" {
		if err := writeJSONReport(*outPath, report); err != nil {
			fmt.Fprintf(os.Stderr, "error writing JSON report: %v\n", err)
			os.Exit(1)
		}
		fmt.Printf("\nWrote JSON report to %s\n", *outPath)
	}
	fmt.Printf("\nCompleted in %.2fs\n", report.ElapsedSeconds)
}
