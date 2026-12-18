# `kvrouter` Helm Chart

Production-ready Helm chart for deploying **`kvrouter`** (prefix-aware LLM inference router) alongside a Prometheus Operator `ServiceMonitor` and a **KEDA `ScaledObject`** that autoscales upstream LLM inference backends (e.g., vLLM) on KV-cache utilization and queue depth.

## Chart Contents

- **`Deployment`** (`templates/deployment.yaml`): Runs `kvrouter` with non-root security context, `/healthz` liveness/readiness probes, Prometheus scrape annotations, `preStop` sleep for graceful SSE stream draining, and all CLI routing flags wired from `.Values.router`.
- **`Service`** (`templates/service.yaml`): `ClusterIP` service exposing port `8080` (`http`).
- **`ServiceMonitor`** (`templates/servicemonitor.yaml`): Optional `monitoring.coreos.com/v1` resource scraping `/metrics` every `15s`.
- **`ServiceAccount`, `Role`, `RoleBinding`** (`templates/rbac.yaml`): With `discovery.mode=k8s`, kvrouter watches the backend Service's EndpointSlices (`get`/`list`/`watch` only), so pods KEDA adds or removes are picked up live and terminating pods are drained.
- **`ScaledObject`** (`templates/keda-scaledobject.yaml`): Optional `keda.sh/v1alpha1` autoscaler for the backend Deployment (`vllm-inference` by default) with two Prometheus triggers, plus anti-thrashing HPA behavior (fast scale-up: 30s window, +2 pods/min; slow scale-down: 300s window, -1 pod/min):
  - **in flight:** `sum(vllm:num_requests_running + vllm:num_requests_waiting)` against `keda.triggers.inflightPerReplica`. Queue depth alone drops to zero once a scale-up drains it, which makes the fleet flap.
  - **KV cache:** `sum(vllm:kv_cache_usage_perc)` against `keda.triggers.kvCacheUsagePerReplica`.

  Both use `AverageValue`, so the HPA sets replicas to `ceil(sum / threshold)`. The queries must be sums: an `avg` would be divided by the pod count twice and pin the fleet to a fixed size.
- **`PodMonitor`** (`templates/backend-podmonitor.yaml`): Optional scrape of the backend pods, which the KEDA triggers query.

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

### Kubernetes discovery (recommended with KEDA)

```bash
helm upgrade --install kvrouter ./deploy/helm/kvrouter \
  --namespace inference \
  --set discovery.mode=k8s \
  --set discovery.service=vllm-inference \
  --set discovery.port=8000
```

### End-to-end test on kind (no GPU)

`make e2e-kind` (or `scripts/e2e_kind.sh`) creates a kind cluster, installs a minimal Prometheus Operator and KEDA, deploys `mockvllm` as the backend Deployment, and runs `scripts/e2e_load.py`. It applies load, then goes idle, and checks that KEDA scaled the backends out and back in, that kvrouter's backend set tracked the ready pods, and that the error rate stayed under 1% across scale-in.

### Disable optional CRDs (e.g., clusters without Prometheus Operator or KEDA)

```bash
helm upgrade --install kvrouter ./deploy/helm/kvrouter \
  --namespace inference \
  --create-namespace \
  --set serviceMonitor.enabled=false \
  --set backendPodMonitor.enabled=false \
  --set keda.enabled=false
```
