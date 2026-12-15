package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log"
	"net/http"
	"net/url"
	"os"
	"os/signal"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/dasuzuki1/kvrouter/internal/discovery"
	"github.com/dasuzuki1/kvrouter/internal/metrics"
	"github.com/dasuzuki1/kvrouter/internal/prefix"
	"github.com/dasuzuki1/kvrouter/internal/proxy"
	"github.com/dasuzuki1/kvrouter/internal/router"
)

type cliConfig struct {
	listen           string
	backends         string
	discovery        string
	k8sNamespace     string
	k8sService       string
	k8sPort          int
	strategy         string
	blockSize        int
	maxChunks        int
	kvThreshold      float64
	boundedLoad      float64
	maxQueueDepth    int
	scrapeInterval   time.Duration
	maxRetries       int
	prefixTTL        time.Duration
	prefixMaxEntries int
}

func main() {
	cfg := parseFlags(os.Args[1:])
	if err := run(cfg); err != nil {
		log.Fatalf("kvrouter: %v", err)
	}
}

func parseFlags(args []string) cliConfig {
	fs := flag.NewFlagSet("kvrouter", flag.ExitOnError)
	var cfg cliConfig
	fs.StringVar(&cfg.listen, "listen", ":8080", "Address to listen on (e.g. :8080)")
	fs.StringVar(&cfg.backends, "backends", "", "Comma-separated backend URLs (e.g. http://127.0.0.1:8081,http://127.0.0.1:8082)")
	fs.StringVar(&cfg.discovery, "discovery", "static", "Backend discovery mode: static, k8s")
	fs.StringVar(&cfg.k8sNamespace, "k8s-namespace", "", "Kubernetes namespace to watch EndpointSlices (default: in-cluster namespace or default)")
	fs.StringVar(&cfg.k8sService, "k8s-service", "", "Kubernetes Service name to watch EndpointSlices (required when -discovery=k8s)")
	fs.IntVar(&cfg.k8sPort, "k8s-port", 8000, "Backend port for Kubernetes EndpointSlice discovery")
	fs.StringVar(&cfg.strategy, "strategy", string(router.StrategyPrefixLoad), "Routing strategy: prefix+load, prefix-only, round-robin, least-connections")
	fs.IntVar(&cfg.blockSize, "block-size", prefix.DefaultBlockSize, "Canonical prefix block size in bytes")
	fs.IntVar(&cfg.maxChunks, "max-chunks", prefix.DefaultMaxChunks, "Maximum prefix chunks hashed per request")
	fs.Float64Var(&cfg.kvThreshold, "kv-threshold", 0.90, "KV cache usage threshold for hard admission filter (0.0-1.0)")
	fs.Float64Var(&cfg.boundedLoad, "bounded-load", 1.25, "Bounded-load multiplier relative to cluster average load")
	fs.IntVar(&cfg.maxQueueDepth, "max-queue-depth", 0, "Maximum backend waiting queue depth before shedding load (0 = disabled)")
	fs.DurationVar(&cfg.scrapeInterval, "scrape-interval", 250*time.Millisecond, "Backend Prometheus metrics scrape interval")
	fs.IntVar(&cfg.maxRetries, "max-retries", proxy.DefaultMaxRetries, "Maximum retries on 503 or connection error before first byte")
	fs.DurationVar(&cfg.prefixTTL, "prefix-ttl", prefix.DefaultTTL, "TTL for cached prefix affinity entries")
	fs.IntVar(&cfg.prefixMaxEntries, "prefix-max-entries", prefix.DefaultMaxEntries, "Maximum entries in the prefix affinity store")
	_ = fs.Parse(args)
	return cfg
}

func parseBackends(raw string) ([]string, error) {
	if strings.TrimSpace(raw) == "" {
		return nil, errors.New("-backends is required (comma-separated backend URLs)")
	}
	parts := strings.Split(raw, ",")
	urls := make([]string, 0, len(parts))
	for _, p := range parts {
		p = strings.TrimSpace(p)
		if p == "" {
			continue
		}
		u, err := url.Parse(p)
		if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
			return nil, fmt.Errorf("invalid backend URL %q", p)
		}
		urls = append(urls, strings.TrimRight(p, "/"))
	}
	if len(urls) == 0 {
		return nil, errors.New("-backends must contain at least one valid backend URL")
	}
	return urls, nil
}

func parseStrategy(raw string) (router.Strategy, error) {
	s := router.Strategy(strings.TrimSpace(raw))
	switch s {
	case router.StrategyPrefixLoad, router.StrategyPrefixOnly, router.StrategyRoundRobin, router.StrategyLeastConn:
		return s, nil
	default:
		return "", fmt.Errorf("unsupported strategy %q (valid: prefix+load, prefix-only, round-robin, least-connections)", raw)
	}
}

func buildComponents(cfg cliConfig) (*proxy.Server, *metrics.Scraper, discovery.Discovery, []string, error) {
	strategy, err := parseStrategy(cfg.strategy)
	if err != nil {
		return nil, nil, nil, nil, err
	}

	mode := strings.TrimSpace(cfg.discovery)
	if mode == "" {
		mode = "static"
	}

	var backendURLs []string
	if mode == "static" {
		backendURLs, err = parseBackends(cfg.backends)
		if err != nil {
			return nil, nil, nil, nil, err
		}
	} else if mode != "k8s" {
		return nil, nil, nil, nil, fmt.Errorf("unsupported discovery mode %q (valid: static, k8s)", mode)
	}

	reg := metrics.NewRegistry()
	routerMetrics := metrics.NewRouterMetrics(reg)

	ext := prefix.NewExtractor(prefix.ByteChunkTokenizer{
		BlockSize: cfg.blockSize,
		MaxChunks: cfg.maxChunks,
	})
	store := prefix.NewPrefixStore(prefix.StoreConfig{
		MaxEntries: cfg.prefixMaxEntries,
		TTL:        cfg.prefixTTL,
	})

	rCfg := router.DefaultConfig()
	rCfg.Strategy = strategy
	rCfg.KVThreshold = cfg.kvThreshold
	rCfg.BoundedLoadFactor = cfg.boundedLoad
	rCfg.MaxQueueDepth = cfg.maxQueueDepth

	rt := router.New(rCfg, store, routerMetrics)

	scraper := metrics.NewScraper(nil, metrics.AutoAdapter{}, rt.UpdateTelemetry)
	scraper.Interval = cfg.scrapeInterval

	reconciler := discovery.NewReconciler(rt, scraper.SetTargets)

	var disc discovery.Discovery
	switch mode {
	case "static":
		staticDisc := discovery.NewStaticDiscovery(backendURLs, reconciler)
		if err := staticDisc.Sync(); err != nil {
			return nil, nil, nil, nil, err
		}
		disc = staticDisc
	case "k8s":
		k8sDisc, err := discovery.NewK8sEndpointSlice(discovery.K8sConfig{
			Namespace:   cfg.k8sNamespace,
			ServiceName: cfg.k8sService,
			Port:        cfg.k8sPort,
		}, reconciler)
		if err != nil {
			return nil, nil, nil, nil, err
		}
		disc = k8sDisc
	}

	pCfg := proxy.DefaultConfig()
	if cfg.maxRetries <= 0 {
		pCfg.MaxRetries = -1
	} else {
		pCfg.MaxRetries = cfg.maxRetries
	}

	proxySrv := proxy.NewServer(pCfg, rt, ext, routerMetrics, reg)
	return proxySrv, scraper, disc, backendURLs, nil
}

func run(cfg cliConfig) error {
	proxySrv, scraper, disc, backendURLs, err := buildComponents(cfg)
	if err != nil {
		return err
	}

	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	var wg sync.WaitGroup
	if disc != nil {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if err := disc.Run(ctx); err != nil {
				log.Printf("kvrouter discovery error: %v", err)
			}
		}()
	}

	wg.Add(1)
	go func() {
		defer wg.Done()
		scraper.Run(ctx)
	}()

	httpSrv := &http.Server{
		Addr:              cfg.listen,
		Handler:           proxySrv,
		ReadHeaderTimeout: 10 * time.Second,
	}

	errCh := make(chan error, 1)
	go func() {
		if strings.TrimSpace(cfg.discovery) == "k8s" {
			log.Printf("kvrouter listening on %s (strategy=%s, discovery=k8s, service=%s/%s:%d)", cfg.listen, cfg.strategy, cfg.k8sNamespace, cfg.k8sService, cfg.k8sPort)
		} else {
			log.Printf("kvrouter listening on %s (strategy=%s, discovery=static, backends=%d)", cfg.listen, cfg.strategy, len(backendURLs))
		}
		if serveErr := httpSrv.ListenAndServe(); serveErr != nil && !errors.Is(serveErr, http.ErrServerClosed) {
			errCh <- serveErr
			return
		}
		errCh <- nil
	}()

	select {
	case serveErr := <-errCh:
		stop()
		wg.Wait()
		return serveErr
	case <-ctx.Done():
		log.Printf("kvrouter shutting down gracefully...")
		shutdownCtx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
		defer cancel()
		shutdownErr := httpSrv.Shutdown(shutdownCtx)
		wg.Wait()
		serveErr := <-errCh
		if shutdownErr != nil {
			return shutdownErr
		}
		return serveErr
	}
}
