package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log"
	"net"
	"net/http"
	"os"
	"os/signal"
	"sync"
	"syscall"
	"time"

	"github.com/dasuzuki1/kvrouter/internal/mockvllm"
)

func main() {
	if err := run(); err != nil {
		log.Println(err)
		os.Exit(1)
	}
}

func run() error {
	replicas := flag.Int("replicas", 1, "number of mock vLLM replicas to start")
	basePort := flag.Int("base-port", 8081, "starting TCP port for the first replica")
	host := flag.String("host", "127.0.0.1", "bind host address")
	maxBlocks := flag.Int("max-blocks", 512, "maximum KV cache blocks per replica")
	blockSize := flag.Int("block-size", 256, "KV block size in bytes")
	maxRunning := flag.Int("max-running", 4, "maximum concurrent running requests per replica")
	maxWaiting := flag.Int("max-waiting", 16, "maximum queued waiting requests per replica")
	uncachedMs := flag.Int("uncached-ms", 8, "prefill latency in milliseconds per uncached block")
	cachedUs := flag.Int("cached-us", 500, "prefill latency in microseconds per cached block")
	tpotMs := flag.Int("tpot-ms", 5, "decode latency in milliseconds per output token")
	flag.Parse()

	if *replicas <= 0 {
		return fmt.Errorf("replicas must be >= 1, got %d", *replicas)
	}

	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	servers := make([]*http.Server, 0, *replicas)
	var wg sync.WaitGroup
	errCh := make(chan error, *replicas)

	for i := 0; i < *replicas; i++ {
		port := *basePort + i
		addr := net.JoinHostPort(*host, fmt.Sprintf("%d", port))
		id := fmt.Sprintf("replica-%d", i)

		rep := mockvllm.NewReplica(mockvllm.Config{
			ID:                   id,
			MaxBlocks:            *maxBlocks,
			BlockSize:            *blockSize,
			MaxRunning:           *maxRunning,
			MaxWaiting:           *maxWaiting,
			UncachedBlockLatency: time.Duration(*uncachedMs) * time.Millisecond,
			CachedBlockLatency:   time.Duration(*cachedUs) * time.Microsecond,
			DecodeTokenLatency:   time.Duration(*tpotMs) * time.Millisecond,
		})

		ln, err := net.Listen("tcp", addr)
		if err != nil {
			shutdownAll(servers)
			return fmt.Errorf("failed to listen on %s: %w", addr, err)
		}

		srv := &http.Server{
			Addr:              addr,
			Handler:           rep,
			ReadHeaderTimeout: 10 * time.Second,
		}
		servers = append(servers, srv)
		log.Printf("mockvllm %s listening at http://%s", id, addr)

		wg.Add(1)
		go func(s *http.Server, l net.Listener) {
			defer wg.Done()
			if err := s.Serve(l); err != nil && !errors.Is(err, http.ErrServerClosed) {
				errCh <- err
			}
		}(srv, ln)
	}

	select {
	case <-ctx.Done():
		log.Printf("shutdown signal received; stopping %d replica(s)", len(servers))
	case err := <-errCh:
		log.Printf("server error: %v; stopping all replicas", err)
	}

	shutdownAll(servers)
	wg.Wait()
	log.Printf("all mockvllm replicas stopped")
	return nil
}

func shutdownAll(servers []*http.Server) {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	var wg sync.WaitGroup
	for _, srv := range servers {
		wg.Add(1)
		go func(s *http.Server) {
			defer wg.Done()
			if err := s.Shutdown(ctx); err != nil && !errors.Is(err, http.ErrServerClosed) {
				log.Printf("error shutting down %s: %v", s.Addr, err)
			}
		}(srv)
	}
	wg.Wait()
}
