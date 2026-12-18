package router

import (
	"sync"
	"sync/atomic"

	"github.com/dasuzuki1/kvrouter/internal/metrics"
)

// UnhealthyAfterFailures is the number of consecutive failed telemetry scrapes required before a
// replica is marked unhealthy. A single slow /metrics response (common on the busiest vLLM API
// server under load) must not eject a replica from routing; hard connection failures are still
// handled immediately by the proxy's pre-first-byte retry path.
const UnhealthyAfterFailures = 3

// Replica represents a single backend inference replica tracked by the router.
type Replica struct {
	ID  string
	URL string

	inFlight atomic.Int64

	mu        sync.RWMutex
	draining  bool
	healthy   bool
	telemetry metrics.ReplicaTelemetry
	// scrapeFailures counts consecutive unhealthy telemetry updates (guarded by mu).
	scrapeFailures int
}

// NewReplica constructs a healthy, non-draining Replica with the given ID and URL.
func NewReplica(id, rawURL string) *Replica {
	return &Replica{
		ID:      id,
		URL:     rawURL,
		healthy: true,
		telemetry: metrics.ReplicaTelemetry{
			Healthy: true,
		},
	}
}

// InFlight returns the current local count of proxied in-flight requests to this replica.
func (r *Replica) InFlight() int64 {
	return r.inFlight.Load()
}

// IncInFlight atomically increments the local in-flight counter and returns the new value.
func (r *Replica) IncInFlight() int64 {
	return r.inFlight.Add(1)
}

// DecInFlight atomically decrements the local in-flight counter and returns the new value.
func (r *Replica) DecInFlight() int64 {
	return r.inFlight.Add(-1)
}

// SetDraining sets whether the replica is draining and should stop receiving new requests.
func (r *Replica) SetDraining(draining bool) {
	r.mu.Lock()
	r.draining = draining
	r.mu.Unlock()
}

// IsDraining reports whether the replica is currently draining.
func (r *Replica) IsDraining() bool {
	r.mu.RLock()
	d := r.draining
	r.mu.RUnlock()
	return d
}

// IsHealthy reports whether the replica is currently healthy.
func (r *Replica) IsHealthy() bool {
	r.mu.RLock()
	h := r.healthy
	r.mu.RUnlock()
	return h
}

// SetHealthy sets the replica's health status.
func (r *Replica) SetHealthy(healthy bool) {
	r.mu.Lock()
	r.healthy = healthy
	r.telemetry.Healthy = healthy
	r.mu.Unlock()
}

// UpdateTelemetry applies a scrape result. A healthy result replaces the telemetry and resets the
// failure count. An unhealthy result keeps the last good telemetry until UnhealthyAfterFailures
// consecutive failures, then marks the replica unhealthy.
func (r *Replica) UpdateTelemetry(t metrics.ReplicaTelemetry) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if t.Healthy {
		r.scrapeFailures = 0
		r.telemetry = t
		r.healthy = true
		return
	}
	r.scrapeFailures++
	if r.scrapeFailures >= UnhealthyAfterFailures {
		r.telemetry = t
		r.healthy = false
	}
}

// Telemetry returns a copy of the replica's latest scraped telemetry.
func (r *Replica) Telemetry() metrics.ReplicaTelemetry {
	r.mu.RLock()
	t := r.telemetry
	r.mu.RUnlock()
	return t
}

// EffectiveLoad returns max(scrapedRunning + scrapedWaiting, int(localInFlight)),
// eliminating stale-metric herd effects between periodic scrapes.
func (r *Replica) EffectiveLoad() int {
	r.mu.RLock()
	scraped := r.telemetry.Running + r.telemetry.Waiting
	r.mu.RUnlock()

	local := int(r.inFlight.Load())
	if local > scraped {
		scraped = local
	}
	if scraped < 0 {
		return 0
	}
	return scraped
}

// KVCacheUsage returns the replica's latest scraped KV cache usage ratio in [0.0, 1.0].
func (r *Replica) KVCacheUsage() float64 {
	r.mu.RLock()
	kv := r.telemetry.KVCacheUsage
	r.mu.RUnlock()
	return kv
}

// QueueDepth returns the replica's latest scraped waiting request count.
func (r *Replica) QueueDepth() int {
	r.mu.RLock()
	w := r.telemetry.Waiting
	r.mu.RUnlock()
	return w
}

type replicaSnapshot struct {
	rep        *Replica
	effLoad    int
	kvUsage    float64
	queueDepth int
	matchRatio float64
	eligible   bool
}

func (r *Replica) snapshot() (effLoad int, kvUsage float64, queueDepth int, healthy bool, draining bool) {
	r.mu.RLock()
	scraped := r.telemetry.Running + r.telemetry.Waiting
	kvUsage = r.telemetry.KVCacheUsage
	queueDepth = r.telemetry.Waiting
	healthy = r.healthy
	draining = r.draining
	r.mu.RUnlock()

	local := int(r.inFlight.Load())
	if local > scraped {
		scraped = local
	}
	if scraped < 0 {
		scraped = 0
	}
	return scraped, kvUsage, queueDepth, healthy, draining
}
