package discovery

import (
	"context"
	"errors"
	"fmt"
	"net/url"
	"strings"
)

// StaticDiscovery is a Discovery over a fixed list of backend URLs (local dev).
// IDs follow the existing CLI convention: replica-0, replica-1, ...
type StaticDiscovery struct {
	URLs        []string
	MetricsPath string // defaults to "/metrics"
	Sink        RouterSync
}

// NewStaticDiscovery returns a StaticDiscovery for the given URLs.
func NewStaticDiscovery(urls []string, sink RouterSync) *StaticDiscovery {
	return &StaticDiscovery{URLs: urls, Sink: sink}
}

// ParseStaticBackends parses a comma-separated list of http(s) backend URLs.
func ParseStaticBackends(raw string) ([]string, error) {
	var out []string
	for _, p := range strings.Split(raw, ",") {
		p = strings.TrimSpace(p)
		if p == "" {
			continue
		}
		u, err := url.Parse(p)
		if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
			return nil, fmt.Errorf("discovery: invalid backend URL %q", p)
		}
		out = append(out, strings.TrimRight(p, "/"))
	}
	if len(out) == 0 {
		return nil, errors.New("discovery: no backend URLs")
	}
	return out, nil
}

// Endpoints converts the configured URLs into ready BackendEndpoints.
func (s *StaticDiscovery) Endpoints() ([]BackendEndpoint, error) {
	path := s.MetricsPath
	if path == "" {
		path = "/metrics"
	}
	eps := make([]BackendEndpoint, 0, len(s.URLs))
	for i, raw := range s.URLs {
		raw = strings.TrimRight(strings.TrimSpace(raw), "/")
		u, err := url.Parse(raw)
		if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
			return nil, fmt.Errorf("discovery: invalid backend URL %q", raw)
		}
		eps = append(eps, BackendEndpoint{
			ID:         fmt.Sprintf("replica-%d", i),
			URL:        raw,
			MetricsURL: raw + path,
			Ready:      true,
		})
	}
	return eps, nil
}

// Sync pushes the static backend set to the sink once.
func (s *StaticDiscovery) Sync() error {
	eps, err := s.Endpoints()
	if err != nil {
		return err
	}
	if s.Sink != nil {
		s.Sink.Sync(eps)
	}
	return nil
}

// Run syncs once, then blocks until ctx is cancelled (returning nil). Callers
// that want a non-blocking one-shot should call Sync directly.
func (s *StaticDiscovery) Run(ctx context.Context) error {
	if err := s.Sync(); err != nil {
		return err
	}
	<-ctx.Done()
	return nil
}

var _ Discovery = (*StaticDiscovery)(nil)
