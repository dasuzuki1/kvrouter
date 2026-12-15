// Package discovery keeps a router.Router's replica set in sync with a source of
// truth for backend topology: a static list (local dev) or Kubernetes
// discovery.k8s.io/v1 EndpointSlices (in-cluster).
//
// Scale-down is graceful: an endpoint that becomes terminating or not-ready is
// marked draining immediately (removed from the consistent-hash ring and evicted
// from the PrefixStore) but stays registered, so its in-flight SSE streams finish
// cleanly. It is fully removed only once it disappears from the source.
package discovery

import (
	"context"
	"sort"
	"sync"

	"github.com/dasuzuki1/kvrouter/internal/metrics"
	"github.com/dasuzuki1/kvrouter/internal/router"
)

// BackendEndpoint describes one backend replica reported by a discovery source.
type BackendEndpoint struct {
	// ID is the stable replica identity (pod name for Kubernetes).
	ID string
	// URL is the base URL requests are proxied to, e.g. http://10.0.0.5:8000.
	URL string
	// MetricsURL is the Prometheus scrape URL, e.g. http://10.0.0.5:8000/metrics.
	MetricsURL string
	// Ready reports whether the endpoint may receive new requests.
	Ready bool
	// Terminating reports whether the endpoint is being shut down.
	Terminating bool
}

// Active reports whether the endpoint should receive new traffic.
func (e BackendEndpoint) Active() bool { return e.Ready && !e.Terminating }

// Discovery is a source of backend topology. Run blocks until ctx is cancelled
// (returning nil) or an unrecoverable error occurs.
type Discovery interface {
	Run(ctx context.Context) error
}

// RouterSync is the sink discovery sources push topology snapshots into.
type RouterSync interface {
	Sync(eps []BackendEndpoint)
}

type knownReplica struct {
	url      string
	metrics  string
	draining bool
}

// Reconciler applies full-state endpoint snapshots to a *router.Router.
//
// For every snapshot it:
//   - registers new active endpoints (AddReplica),
//   - marks endpoints that are Terminating or not Ready as draining
//     (SetDraining(id, true)), which removes them from the hash ring and evicts
//     their PrefixStore entries while preserving the in-flight counter,
//   - re-activates a draining endpoint that becomes ready again,
//   - removes endpoints absent from the snapshot (RemoveReplica).
//
// Reconciler is safe for concurrent use; OnTargetsChanged is invoked serially
// (under the reconciler lock) and must not call back into the Reconciler.
type Reconciler struct {
	Router *router.Router
	// OnTargetsChanged, if non-nil, is called with the sorted scrape targets of
	// all active (non-draining) endpoints whenever that set changes, including
	// on the first Sync.
	OnTargetsChanged func([]metrics.ScrapeTarget)

	mu       sync.Mutex
	known    map[string]*knownReplica
	targets  []metrics.ScrapeTarget
	notified bool
}

// NewReconciler returns a Reconciler wiring discovery events into rt.
func NewReconciler(rt *router.Router, onTargetsChanged func([]metrics.ScrapeTarget)) *Reconciler {
	return &Reconciler{Router: rt, OnTargetsChanged: onTargetsChanged}
}

var _ RouterSync = (*Reconciler)(nil)

// Sync reconciles the router with the full set of endpoints eps. Duplicate IDs
// are merged, preferring an active entry.
func (r *Reconciler) Sync(eps []BackendEndpoint) {
	merged := make(map[string]BackendEndpoint, len(eps))
	for _, ep := range eps {
		if ep.ID == "" {
			continue
		}
		if cur, ok := merged[ep.ID]; ok && cur.Active() && !ep.Active() {
			continue
		}
		merged[ep.ID] = ep
	}
	ids := make([]string, 0, len(merged))
	for id := range merged {
		ids = append(ids, id)
	}
	sort.Strings(ids)

	r.mu.Lock()
	defer r.mu.Unlock()
	if r.known == nil {
		r.known = make(map[string]*knownReplica)
	}

	for _, id := range ids {
		ep := merged[id]
		k, exists := r.known[id]
		switch {
		case !exists && !ep.Active():
			// Never routed to and not eligible: do not register at all, so it
			// never transiently appears on the hash ring.
			continue
		case !exists:
			r.Router.AddReplica(id, ep.URL)
			r.known[id] = &knownReplica{url: ep.URL, metrics: ep.MetricsURL}
		case ep.Active():
			if k.url != ep.URL {
				r.Router.AddReplica(id, ep.URL) // updates URL; re-adds to ring unless draining
				k.url = ep.URL
			}
			k.metrics = ep.MetricsURL
			if k.draining {
				r.Router.SetDraining(id, false)
				k.draining = false
			}
		default:
			k.metrics = ep.MetricsURL
			if !k.draining {
				r.Router.SetDraining(id, true)
				k.draining = true
			}
		}
	}

	for id := range r.known {
		if _, ok := merged[id]; !ok {
			r.Router.RemoveReplica(id)
			delete(r.known, id)
		}
	}

	targets := make([]metrics.ScrapeTarget, 0, len(r.known))
	for id, k := range r.known {
		if k.draining {
			continue
		}
		targets = append(targets, metrics.ScrapeTarget{ID: id, MetricsURL: k.metrics})
	}
	sort.Slice(targets, func(i, j int) bool { return targets[i].ID < targets[j].ID })

	if r.OnTargetsChanged != nil && (!r.notified || !equalTargets(targets, r.targets)) {
		r.OnTargetsChanged(append([]metrics.ScrapeTarget(nil), targets...))
	}
	r.targets = targets
	r.notified = true
}

func equalTargets(a, b []metrics.ScrapeTarget) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
