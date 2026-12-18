# One image with both binaries: /kvrouter (default) and /mockvllm (CPU stand-in for vLLM in kind/e2e).
FROM golang:1.24 AS build
WORKDIR /src
COPY go.mod ./
RUN go mod download
COPY . .
RUN CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o /out/kvrouter ./cmd/kvrouter && \
    CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o /out/mockvllm ./cmd/mockvllm

FROM gcr.io/distroless/static-debian12:nonroot
COPY --from=build /out/kvrouter /out/mockvllm /
USER 65532:65532
EXPOSE 8080
ENTRYPOINT ["/kvrouter"]
