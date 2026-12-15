package metrics

// RouterMetrics holds all Prometheus metrics exported by kvrouter.
type RouterMetrics struct {
	RequestsTotal           *CounterVec
	PrefixAffinityHitsTotal *Counter
	SpilloversTotal         *Counter
	RouteDecisionsTotal     *CounterVec
	TTFTSeconds             *Histogram
	TPOTSeconds             *Histogram
	RoutingOverheadSeconds  *Histogram
	PrefixMatchRatio        *Histogram
	BackendKVCacheUsage     *GaugeVec
	BackendQueueDepth       *GaugeVec
	InFlightRequests        *GaugeVec
}

// NewRouterMetrics registers all kvrouter metrics on reg and returns them.
func NewRouterMetrics(reg *Registry) *RouterMetrics {
	return &RouterMetrics{
		RequestsTotal: reg.NewCounterVec(
			"kvrouter_requests_total",
			"Total number of routed requests.",
			"endpoint", "status", "replica", "strategy",
		),
		PrefixAffinityHitsTotal: reg.NewCounter(
			"kvrouter_prefix_affinity_hits_total",
			"Total number of requests routed to a replica with prefix cache affinity.",
		),
		SpilloversTotal: reg.NewCounter(
			"kvrouter_spillovers_total",
			"Total number of requests spilled over from the preferred replica due to load or cache pressure.",
		),
		RouteDecisionsTotal: reg.NewCounterVec(
			"kvrouter_route_decisions_total",
			"Total number of routing decisions by strategy.",
			"strategy",
		),
		TTFTSeconds: reg.NewHistogram(
			"kvrouter_ttft_seconds",
			"Time to first token in seconds.",
			[]float64{0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0},
		),
		TPOTSeconds: reg.NewHistogram(
			"kvrouter_tpot_seconds",
			"Time per output token in seconds.",
			[]float64{0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0},
		),
		RoutingOverheadSeconds: reg.NewHistogram(
			"kvrouter_routing_overhead_seconds",
			"Time spent making a routing decision in seconds.",
			[]float64{0.000005, 0.00001, 0.000025, 0.00005, 0.0001, 0.00025, 0.0005, 0.001, 0.0025, 0.005, 0.01},
		),
		PrefixMatchRatio: reg.NewHistogram(
			"kvrouter_prefix_match_ratio",
			"Fraction of prompt prefix matched in the selected replica's KV cache.",
			[]float64{0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0},
		),
		BackendKVCacheUsage: reg.NewGaugeVec(
			"kvrouter_backend_kv_cache_usage",
			"Current KV cache usage ratio (0.0 to 1.0) reported by each backend replica.",
			"replica",
		),
		BackendQueueDepth: reg.NewGaugeVec(
			"kvrouter_backend_queue_depth",
			"Current number of waiting requests reported by each backend replica.",
			"replica",
		),
		InFlightRequests: reg.NewGaugeVec(
			"kvrouter_inflight_requests",
			"Current number of in-flight requests proxied to each backend replica.",
			"replica",
		),
	}
}
