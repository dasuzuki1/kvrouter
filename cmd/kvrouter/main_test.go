package main

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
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

	srv, scraper, urls, err := buildComponents(cfg)
	if err != nil {
		t.Fatalf("buildComponents failed: %v", err)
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
