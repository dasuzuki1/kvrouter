package main

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/dasuzuki1/kvrouter/internal/discovery"
)

func TestParseFlagsAndBuildComponents(t *testing.T) {
	cfg := parseFlags([]string{
		"-listen", ":9090",
		"-backends", "http://127.0.0.1:8081, http://127.0.0.1:8082/",
		"-strategy", "prefix+load",
		"-block-size", "128",
		"-max-chunks", "32",
		"-kv-threshold", "0.85",
		"-bounded-load", "1.5",
		"-max-queue-depth", "10",
		"-scrape-interval", "500ms",
		"-max-retries", "3",
		"-prefix-ttl", "2m",
		"-prefix-max-entries", "5000",
	})

	if cfg.listen != ":9090" || cfg.blockSize != 128 || cfg.maxChunks != 32 ||
		cfg.kvThreshold != 0.85 || cfg.boundedLoad != 1.5 || cfg.maxQueueDepth != 10 ||
		cfg.scrapeInterval != 500*time.Millisecond || cfg.maxRetries != 3 ||
		cfg.prefixTTL != 2*time.Minute || cfg.prefixMaxEntries != 5000 {
		t.Fatalf("unexpected parsed flags: %+v", cfg)
	}

	srv, scraper, disc, urls, err := buildComponents(cfg)
	if err != nil {
		t.Fatalf("buildComponents failed: %v", err)
	}
	if _, ok := disc.(*discovery.StaticDiscovery); !ok {
		t.Fatalf("expected *discovery.StaticDiscovery, got %T", disc)
	}
	if len(urls) != 2 || urls[0] != "http://127.0.0.1:8081" || urls[1] != "http://127.0.0.1:8082" {
		t.Fatalf("unexpected backend urls: %v", urls)
	}
	if len(scraper.Targets) != 2 || scraper.Targets[0].MetricsURL != "http://127.0.0.1:8081/metrics" {
		t.Fatalf("unexpected scraper targets: %+v", scraper.Targets)
	}

	// Verify /healthz on constructed server.
	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodGet, "/healthz", nil)
	srv.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("/healthz status = %d, want 200", rec.Code)
	}
	if !strings.Contains(rec.Body.String(), `"replicas":2`) || !strings.Contains(rec.Body.String(), `"healthy":2`) {
		t.Fatalf("unexpected /healthz body: %s", rec.Body.String())
	}

	// Verify embedded /ui and /api/stats are wired into the proxy server.
	uiRec := httptest.NewRecorder()
	srv.ServeHTTP(uiRec, httptest.NewRequest(http.MethodGet, "/ui", nil))
	if uiRec.Code != http.StatusOK {
		t.Fatalf("/ui status = %d, want 200", uiRec.Code)
	}
	statsRec := httptest.NewRecorder()
	srv.ServeHTTP(statsRec, httptest.NewRequest(http.MethodGet, "/api/stats", nil))
	if statsRec.Code != http.StatusOK {
		t.Fatalf("/api/stats status = %d, want 200", statsRec.Code)
	}
	if !strings.Contains(statsRec.Body.String(), `"strategy":"prefix+load"`) {
		t.Fatalf("unexpected /api/stats body: %s", statsRec.Body.String())
	}
}

func TestParseFlagsK8sDiscovery(t *testing.T) {
	t.Setenv("KUBERNETES_SERVICE_HOST", "127.0.0.1")
	t.Setenv("KUBERNETES_SERVICE_PORT", "6443")

	cfg := parseFlags([]string{
		"-discovery", "k8s",
		"-k8s-namespace", "inference",
		"-k8s-service", "vllm-headless",
		"-k8s-port", "8000",
		"-strategy", "prefix+load",
	})

	if cfg.discovery != "k8s" || cfg.k8sNamespace != "inference" || cfg.k8sService != "vllm-headless" || cfg.k8sPort != 8000 {
		t.Fatalf("unexpected k8s flags: %+v", cfg)
	}

	srv, scraper, disc, urls, err := buildComponents(cfg)
	if err != nil {
		t.Fatalf("buildComponents(k8s) failed: %v", err)
	}
	if srv == nil || scraper == nil {
		t.Fatal("expected non-nil server and scraper")
	}
	if _, ok := disc.(*discovery.K8sEndpointSliceDiscovery); !ok {
		t.Fatalf("expected *discovery.K8sEndpointSliceDiscovery, got %T", disc)
	}
	if len(urls) != 0 {
		t.Fatalf("expected no static urls for k8s discovery, got %v", urls)
	}

	// Missing -k8s-service should fail validation.
	badCfg := parseFlags([]string{"-discovery", "k8s"})
	if _, _, _, _, err := buildComponents(badCfg); err == nil {
		t.Fatal("expected error when -k8s-service is missing")
	}

	// Unsupported -discovery mode should fail validation.
	invalidDisc := parseFlags([]string{"-discovery", "consul"})
	if _, _, _, _, err := buildComponents(invalidDisc); err == nil {
		t.Fatal("expected error for unsupported discovery mode")
	}
}

func TestParseValidationErrors(t *testing.T) {
	if _, err := parseBackends(""); err == nil {
		t.Fatal("expected error for empty backends")
	}
	if _, err := parseBackends("not-a-url"); err == nil {
		t.Fatal("expected error for invalid backend URL")
	}
	if _, err := parseStrategy("invalid-strategy"); err == nil {
		t.Fatal("expected error for invalid strategy")
	}
}
