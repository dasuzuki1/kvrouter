.PHONY: all build test vet race bench bench-e2e fuzz demo-llama demo-llama-down lint clean

BIN_DIR := bin
FUZZTIME ?= 10s

all: vet race build

build:
	@mkdir -p $(BIN_DIR)
	go build -o $(BIN_DIR)/kvrouter ./cmd/kvrouter
	go build -o $(BIN_DIR)/mockvllm ./cmd/mockvllm
	go build -o $(BIN_DIR)/bench ./cmd/bench

test:
	go test -v ./...

vet:
	go vet ./...

race:
	go test -race -count=1 ./...

bench:
	go test -bench=. -benchmem -run=^$$ ./...

bench-e2e:
	go run ./cmd/bench -scenario=all

fuzz:
	go test -fuzz=FuzzExtract -fuzztime=$(FUZZTIME) ./internal/prefix
	go test -fuzz=FuzzMetricsParse -fuzztime=$(FUZZTIME) ./internal/metrics

demo-llama:
	./scripts/demo_llama.sh up

demo-llama-down:
	./scripts/demo_llama.sh down

lint:
	@if command -v golangci-lint >/dev/null 2>&1; then \
		golangci-lint run ./...; \
	else \
		echo "golangci-lint not found; falling back to go vet"; \
		go vet ./...; \
	fi

clean:
	rm -rf $(BIN_DIR)
