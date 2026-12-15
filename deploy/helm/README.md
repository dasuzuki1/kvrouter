# `kvrouter` Helm Chart

Production-ready Helm chart for deploying **`kvrouter`** (prefix-aware LLM inference router) alongside a Prometheus Operator `ServiceMonitor` and a **KEDA `ScaledObject`** that autoscales upstream LLM inference backends (e.g., vLLM) on KV-cache utilization and queue depth.

## Chart Contents

- **`Deployment`** (`templates/deployment.yaml`): Runs `kvrouter` with non-root security context, `/healthz` liveness/readiness probes, Prometheus scrape annotations, `preStop` sleep for graceful SSE stream draining, and all CLI routing flags wired from `.Values.router`.
- **`Service`** (`templates/service.yaml`): `ClusterIP` service exposing port `8080` (`http`).
- **`ServiceMonitor`** (`templates/servicemonitor.yaml`): Optional `monitoring.coreos.com/v1` resource scraping `/metrics` every `15s`.
- **`ScaledObject`** (`templates/keda-scaledobject.yaml`): Optional `keda.sh/v1alpha1` autoscaler targeting the upstream LLM inference Deployment (`vllm-inference` by default) with three Prometheus triggers (`vllm:gpu_cache_usage_perc`, `vllm:num_requests_waiting`, and `kvrouter_backend_kv_cache_usage`) and anti-thrashing HPA behavior (fast scale-up: 30s window, +2 pods/min; slow scale-down: 300s window, -1 pod/min).

## Usage

### Render manifests locally (`helm template`)

```bash
helm template kvrouter ./deploy/helm/kvrouter \
  --namespace inference \
  --set router.backends="{http://vllm-0.vllm:8000,http://vllm-1.vllm:8000}"
```

### Lint the chart

```bash
helm lint ./deploy/helm/kvrouter
```

### Install or upgrade

```bash
helm upgrade --install kvrouter ./deploy/helm/kvrouter \
  --namespace inference \
  --create-namespace \
  --set router.backends="{http://vllm-0.vllm:8000,http://vllm-1.vllm:8000}" \
  --set keda.scaleTargetRef.name=vllm-inference \
  --set keda.prometheusServerAddress="http://prometheus-kube-prometheus-prometheus.monitoring.svc.cluster.local:9090"
```

### Disable optional CRDs (e.g., clusters without Prometheus Operator or KEDA)

```bash
helm upgrade --install kvrouter ./deploy/helm/kvrouter \
  --namespace inference \
  --create-namespace \
  --set serviceMonitor.enabled=false \
  --set keda.enabled=false
```
