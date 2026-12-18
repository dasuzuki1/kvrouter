#!/usr/bin/env bash
# End-to-end test on a local kind cluster, no GPU needed:
#   kvrouter (EndpointSlice discovery) -> mockvllm Deployment, autoscaled by KEDA
#   on Prometheus metrics scraped through a PodMonitor.
#
#   scripts/e2e_kind.sh              # create cluster, run, delete cluster
#   KEEP_CLUSTER=1 scripts/e2e_kind.sh
#
# Needs: docker, kind, helm, kubectl, python3.
set -euo pipefail

CLUSTER=${CLUSTER:-kvrouter-e2e}
NS=inference
# Scale out under 24 in flight, scale in while 6 stay in flight (drain under load), then idle.
PHASES=${PHASES:-24:120,6:120,0:60}
OUT=${OUT:-e2e-kind-result.json}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

PF_PID=""
cleanup() {
  [[ -n "$PF_PID" ]] && kill "$PF_PID" 2>/dev/null || true
  if [[ "${KEEP_CLUSTER:-0}" != 1 ]]; then kind delete cluster --name "$CLUSTER"; fi
}
trap cleanup EXIT

if ! kind get clusters | grep -qx "$CLUSTER"; then
  kind create cluster --name "$CLUSTER" --wait 120s
fi
kubectl config use-context "kind-$CLUSTER" >/dev/null

echo "== build and load image"
docker build -q -t kvrouter:e2e .
kind load docker-image kvrouter:e2e --name "$CLUSTER"

echo "== install Prometheus Operator (minimal) and KEDA"
helm repo add prometheus-community https://prometheus-community.github.io/helm-charts >/dev/null
helm repo add kedacore https://kedacore.github.io/charts >/dev/null
helm repo update >/dev/null
helm upgrade --install prometheus prometheus-community/kube-prometheus-stack \
  -n monitoring --create-namespace --wait --timeout 10m \
  --set grafana.enabled=false --set alertmanager.enabled=false \
  --set nodeExporter.enabled=false --set kubeStateMetrics.enabled=false \
  --set defaultRules.create=false \
  --set prometheus.prometheusSpec.podMonitorSelectorNilUsesHelmValues=false \
  --set prometheus.prometheusSpec.serviceMonitorSelectorNilUsesHelmValues=false
helm upgrade --install keda kedacore/keda -n keda --create-namespace --wait --timeout 10m

echo "== deploy mock backends and kvrouter"
kubectl create namespace "$NS" --dry-run=client -o yaml | kubectl apply -f -
kubectl -n "$NS" apply -f deploy/e2e/mockvllm.yaml
kubectl -n "$NS" rollout status deploy/vllm-inference --timeout 120s
helm upgrade --install kvrouter deploy/helm/kvrouter -n "$NS" \
  -f deploy/e2e/values-kind.yaml --wait --timeout 5m
kubectl -n "$NS" get scaledobject

echo "== wait for Prometheus to scrape the backends"
for _ in $(seq 60); do
  n=$(kubectl get --raw "/api/v1/namespaces/monitoring/services/prometheus-kube-prometheus-prometheus:9090/proxy/api/v1/query?query=count(vllm:num_requests_running%7Bnamespace%3D%22$NS%22%7D)" \
      2>/dev/null | python3 -c 'import json,sys; r=json.load(sys.stdin)["data"]["result"]; print(r[0]["value"][1] if r else 0)' || echo 0)
  [[ "$n" != 0 ]] && break
  sleep 5
done
echo "backend series in Prometheus: $n"

kubectl -n "$NS" port-forward svc/kvrouter 18080:8080 >/dev/null 2>&1 &
PF_PID=$!
for _ in $(seq 30); do curl -sf http://127.0.0.1:18080/healthz >/dev/null && break; sleep 1; done

echo "== load phases $PHASES"
python3 scripts/e2e_load.py --url http://127.0.0.1:18080 --namespace "$NS" \
  --phases "$PHASES" --out "$OUT"
