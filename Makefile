.PHONY: all build test vet race bench bench-e2e e2e-kind fuzz demo-llama demo-llama-down lint install-hooks clean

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

# kind + KEDA + Prometheus Operator end-to-end autoscaling test (no GPU).
e2e-kind:
	./scripts/e2e_kind.sh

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

install-hooks:
	@if command -v pre-commit >/dev/null 2>&1; then \
		pre-commit install; \
	else \
		mkdir -p .git/hooks; \
		cp scripts/pre-commit-secrets.sh .git/hooks/pre-commit; \
		chmod +x .git/hooks/pre-commit; \
		echo "Installed fallback pre-commit secret hook to .git/hooks/pre-commit"; \
	fi

clean:
	rm -rf $(BIN_DIR)
