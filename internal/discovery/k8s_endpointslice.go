package discovery

import (
	"context"
	"crypto/tls"
	"crypto/x509"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"math/rand/v2"
	"net"
	"net/http"
	"net/url"
	"os"
	"sort"
	"strconv"
	"strings"
	"time"
)

const (
	// In-cluster ServiceAccount credential locations.
	DefaultTokenFile     = "/var/run/secrets/kubernetes.io/serviceaccount/token"
	DefaultCAFile        = "/var/run/secrets/kubernetes.io/serviceaccount/ca.crt"
	DefaultNamespaceFile = "/var/run/secrets/kubernetes.io/serviceaccount/namespace"

	defaultMetricsPath = "/metrics"
	defaultListTimeout = 30 * time.Second
	defaultBackoffMin  = 500 * time.Millisecond
	defaultBackoffMax  = 30 * time.Second
	defaultWatchTimout = 5 * time.Minute
)

// K8sConfig configures a K8sEndpointSliceDiscovery. Only ServiceName is
// required when running in-cluster.
type K8sConfig struct {
	// APIServer is the API server base URL. Defaults to
	// https://$KUBERNETES_SERVICE_HOST:$KUBERNETES_SERVICE_PORT.
	APIServer string
	// Namespace to watch. Defaults to the ServiceAccount namespace, then "default".
	Namespace string
	// ServiceName selects slices via label kubernetes.io/service-name=<ServiceName>.
	ServiceName string
	// Port overrides the backend port. If 0, the first port of each slice is used.
	Port int
	// MetricsPath is the Prometheus path on the backend (default "/metrics").
	MetricsPath string
	// Scheme of backend URLs: "http" (default) or "https".
	Scheme string

	// Token is a static bearer token. If empty, TokenFile is read on every
	// request (so rotated projected tokens are picked up).
	Token     string
	TokenFile string // default DefaultTokenFile; missing file means no auth header
	// CAFile is the API server CA bundle (default DefaultCAFile; if the default
	// is absent, system roots are used). Ignored when HTTPClient is set.
	CAFile string
	// HTTPClient overrides the client entirely. It must not impose an overall
	// Timeout, since watches are long-lived streams.
	HTTPClient *http.Client

	// BackoffMin / BackoffMax bound the exponential reconnect backoff
	// (defaults 500ms / 30s). Equal jitter is applied.
	BackoffMin time.Duration
	BackoffMax time.Duration
	// WatchTimeout is the server-side watch timeout (default 5m).
	WatchTimeout time.Duration

	// Logf receives diagnostics; defaults to log.Printf. Set to a no-op to silence.
	Logf func(format string, args ...any)

	// Hooks for deterministic tests.
	Sleep func(ctx context.Context, d time.Duration) error
	Rand  func() float64 // in [0,1)
}

// K8sEndpointSliceDiscovery lists and watches discovery.k8s.io/v1 EndpointSlices
// for one Service using only the standard library, and pushes the resulting
// endpoint set into a RouterSync after every change.
type K8sEndpointSliceDiscovery struct {
	cfg    K8sConfig
	sink   RouterSync
	client *http.Client

	slices map[string][]BackendEndpoint // slice name -> endpoints (Run goroutine only)
}

var _ Discovery = (*K8sEndpointSliceDiscovery)(nil)

// NewK8sEndpointSlice validates cfg, fills in-cluster defaults, and returns a
// discovery that pushes into sink.
func NewK8sEndpointSlice(cfg K8sConfig, sink RouterSync) (*K8sEndpointSliceDiscovery, error) {
	if cfg.ServiceName == "" {
		return nil, errors.New("discovery: K8sConfig.ServiceName is required")
	}
	if sink == nil {
		return nil, errors.New("discovery: sink is required")
	}
	if cfg.APIServer == "" {
		host, port := os.Getenv("KUBERNETES_SERVICE_HOST"), os.Getenv("KUBERNETES_SERVICE_PORT")
		if host == "" {
			return nil, errors.New("discovery: APIServer unset and not running in-cluster")
		}
		if port == "" {
			port = "443"
		}
		cfg.APIServer = "https://" + net.JoinHostPort(host, port)
	}
	cfg.APIServer = strings.TrimRight(cfg.APIServer, "/")
	if cfg.Namespace == "" {
		cfg.Namespace = "default"
		if b, err := os.ReadFile(DefaultNamespaceFile); err == nil {
			if ns := strings.TrimSpace(string(b)); ns != "" {
				cfg.Namespace = ns
			}
		}
	}
	if cfg.MetricsPath == "" {
		cfg.MetricsPath = defaultMetricsPath
	}
	if !strings.HasPrefix(cfg.MetricsPath, "/") {
		cfg.MetricsPath = "/" + cfg.MetricsPath
	}
	if cfg.Scheme == "" {
		cfg.Scheme = "http"
	}
	if cfg.TokenFile == "" {
		cfg.TokenFile = DefaultTokenFile
	}
	if cfg.BackoffMin <= 0 {
		cfg.BackoffMin = defaultBackoffMin
	}
	if cfg.BackoffMax < cfg.BackoffMin {
		cfg.BackoffMax = max(defaultBackoffMax, cfg.BackoffMin)
	}
	if cfg.WatchTimeout <= 0 {
		cfg.WatchTimeout = defaultWatchTimout
	}
	if cfg.Logf == nil {
		cfg.Logf = log.Printf
	}
	if cfg.Sleep == nil {
		cfg.Sleep = sleepCtx
	}
	if cfg.Rand == nil {
		cfg.Rand = rand.Float64
	}

	client := cfg.HTTPClient
	if client == nil {
		var err error
		if client, err = newInClusterClient(cfg.CAFile); err != nil {
			return nil, err
		}
	}
	return &K8sEndpointSliceDiscovery{cfg: cfg, sink: sink, client: client}, nil
}

func newInClusterClient(caFile string) (*http.Client, error) {
	explicit := caFile != ""
	if !explicit {
		caFile = DefaultCAFile
	}
	tr := http.DefaultTransport.(*http.Transport).Clone()
	pem, err := os.ReadFile(caFile)
	switch {
	case err == nil:
		pool := x509.NewCertPool()
		if !pool.AppendCertsFromPEM(pem) {
			return nil, fmt.Errorf("discovery: no valid certificates in %s", caFile)
		}
		tr.TLSClientConfig = &tls.Config{RootCAs: pool, MinVersion: tls.VersionTLS12}
	case errors.Is(err, os.ErrNotExist) && !explicit:
		// fall back to system roots
	default:
		return nil, fmt.Errorf("discovery: read CA file: %w", err)
	}
	return &http.Client{Transport: tr}, nil
}

func sleepCtx(ctx context.Context, d time.Duration) error {
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-t.C:
		return nil
	}
}

// ---- Kubernetes wire types (subset of discovery.k8s.io/v1) ----

type objectMeta struct {
	Name            string `json:"name"`
	ResourceVersion string `json:"resourceVersion"`
}

type endpointSlice struct {
	Metadata    objectMeta `json:"metadata"`
	AddressType string     `json:"addressType"`
	Endpoints   []struct {
		Addresses  []string `json:"addresses"`
		Conditions struct {
			Ready       *bool `json:"ready"`
			Serving     *bool `json:"serving"`
			Terminating *bool `json:"terminating"`
		} `json:"conditions"`
		Hostname  *string `json:"hostname"`
		TargetRef *struct {
			Kind string `json:"kind"`
			Name string `json:"name"`
		} `json:"targetRef"`
	} `json:"endpoints"`
	Ports []struct {
		Name *string `json:"name"`
		Port *int32  `json:"port"`
	} `json:"ports"`
}

type endpointSliceList struct {
	Metadata objectMeta      `json:"metadata"`
	Items    []endpointSlice `json:"items"`
}

type watchEvent struct {
	Type   string          `json:"type"`
	Object json.RawMessage `json:"object"`
}

type apiStatus struct {
	Code    int    `json:"code"`
	Reason  string `json:"reason"`
	Message string `json:"message"`
}

// errGone signals that the resourceVersion expired (HTTP/watch 410) and a
// fresh LIST is required.
var errGone = errors.New("discovery: resourceVersion too old (410 Gone)")

// Run lists then watches EndpointSlices until ctx is canceled (returns nil).
// Transient failures reconnect with exponential backoff and jitter; 410 Gone
// triggers a relist.
func (d *K8sEndpointSliceDiscovery) Run(ctx context.Context) error {
	d.slices = make(map[string][]BackendEndpoint)
	var (
		rv      string
		listed  bool
		failure int
	)
	for {
		select {
		case <-ctx.Done():
			return nil
		default:
		}
		var err error
		if !listed {
			rv, err = d.list(ctx)
			if err == nil {
				listed = true
			}
		}
		progressed := false
		if err == nil {
			rv, progressed, err = d.watch(ctx, rv)
			if progressed {
				failure = 0
			}
			if errors.Is(err, errGone) {
				listed = false
			}
		}
		select {
		case <-ctx.Done():
			return nil
		default:
		}
		if err == nil && progressed {
			continue // clean server-side timeout after progress: resume immediately
		}
		if err != nil {
			d.cfg.Logf("discovery: endpointslice %s/%s: %v (retrying)", d.cfg.Namespace, d.cfg.ServiceName, err)
		}
		delay := d.backoff(failure)
		failure++
		if sleepErr := d.cfg.Sleep(ctx, delay); sleepErr != nil {
			return nil //nolint:nilerr // Run returns nil on context cancellation by contract.
		}
	}
}

// backoff returns min(max, min*2^n) with equal jitter in [d/2, d).
func (d *K8sEndpointSliceDiscovery) backoff(n int) time.Duration {
	delay := d.cfg.BackoffMin
	for i := 0; i < n && delay < d.cfg.BackoffMax; i++ {
		delay *= 2
	}
	if delay > d.cfg.BackoffMax {
		delay = d.cfg.BackoffMax
	}
	half := delay / 2
	return half + time.Duration(d.cfg.Rand()*float64(half))
}

func (d *K8sEndpointSliceDiscovery) collectionURL(extra url.Values) string {
	q := url.Values{}
	q.Set("labelSelector", "kubernetes.io/service-name="+d.cfg.ServiceName)
	for k, v := range extra {
		q[k] = v
	}
	return fmt.Sprintf("%s/apis/discovery.k8s.io/v1/namespaces/%s/endpointslices?%s",
		d.cfg.APIServer, url.PathEscape(d.cfg.Namespace), q.Encode())
}

func (d *K8sEndpointSliceDiscovery) newRequest(ctx context.Context, u string) (*http.Request, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("Accept", "application/json")
	token := d.cfg.Token
	if token == "" {
		if b, err := os.ReadFile(d.cfg.TokenFile); err == nil {
			token = strings.TrimSpace(string(b))
		} else if !errors.Is(err, os.ErrNotExist) {
			return nil, fmt.Errorf("read token: %w", err)
		}
	}
	if token != "" {
		req.Header.Set("Authorization", "Bearer "+token)
	}
	return req, nil
}

func (d *K8sEndpointSliceDiscovery) list(ctx context.Context) (string, error) {
	lctx, cancel := context.WithTimeout(ctx, defaultListTimeout)
	defer cancel()
	req, err := d.newRequest(lctx, d.collectionURL(nil))
	if err != nil {
		return "", err
	}
	resp, err := d.client.Do(req)
	if err != nil {
		return "", fmt.Errorf("list: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return "", statusError("list", resp)
	}
	var out endpointSliceList
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		return "", fmt.Errorf("list: decode: %w", err)
	}
	d.slices = make(map[string][]BackendEndpoint, len(out.Items))
	for i := range out.Items {
		d.slices[out.Items[i].Metadata.Name] = d.convert(&out.Items[i])
	}
	d.publish()
	return out.Metadata.ResourceVersion, nil
}

// watch streams events from rv. It returns the latest resourceVersion and
// whether at least one event was processed (used to reset backoff).
func (d *K8sEndpointSliceDiscovery) watch(ctx context.Context, rv string) (string, bool, error) {
	q := url.Values{}
	q.Set("watch", "true")
	q.Set("allowWatchBookmarks", "true")
	q.Set("timeoutSeconds", strconv.Itoa(int(d.cfg.WatchTimeout/time.Second)))
	if rv != "" {
		q.Set("resourceVersion", rv)
	}
	req, err := d.newRequest(ctx, d.collectionURL(q))
	if err != nil {
		return rv, false, err
	}
	resp, err := d.client.Do(req)
	if err != nil {
		return rv, false, fmt.Errorf("watch: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode == http.StatusGone {
		return rv, false, errGone
	}
	if resp.StatusCode != http.StatusOK {
		return rv, false, statusError("watch", resp)
	}

	progressed := false
	dec := json.NewDecoder(resp.Body)
	for {
		var ev watchEvent
		if err := dec.Decode(&ev); err != nil {
			if ctx.Err() != nil {
				return rv, progressed, nil
			}
			if errors.Is(err, io.EOF) {
				return rv, progressed, nil
			}
			return rv, progressed, fmt.Errorf("watch: decode: %w", err)
		}
		switch ev.Type {
		case "ADDED", "MODIFIED", "DELETED":
			var es endpointSlice
			if err := json.Unmarshal(ev.Object, &es); err != nil {
				return rv, progressed, fmt.Errorf("watch: decode %s object: %w", ev.Type, err)
			}
			if ev.Type == "DELETED" {
				delete(d.slices, es.Metadata.Name)
			} else {
				d.slices[es.Metadata.Name] = d.convert(&es)
			}
			if es.Metadata.ResourceVersion != "" {
				rv = es.Metadata.ResourceVersion
			}
			d.publish()
		case "BOOKMARK":
			var es endpointSlice
			if err := json.Unmarshal(ev.Object, &es); err == nil && es.Metadata.ResourceVersion != "" {
				rv = es.Metadata.ResourceVersion
			}
		case "ERROR":
			var st apiStatus
			_ = json.Unmarshal(ev.Object, &st)
			if st.Code == http.StatusGone || st.Reason == "Expired" || st.Reason == "Gone" {
				return rv, progressed, errGone
			}
			return rv, progressed, fmt.Errorf("watch: server error %d %s: %s", st.Code, st.Reason, st.Message)
		default:
			continue
		}
		progressed = true
	}
}

func statusError(op string, resp *http.Response) error {
	body, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
	return fmt.Errorf("%s: unexpected status %d: %s", op, resp.StatusCode, strings.TrimSpace(string(body)))
}

// publish pushes the union of all known slices into the sink.
func (d *K8sEndpointSliceDiscovery) publish() {
	names := make([]string, 0, len(d.slices))
	for n := range d.slices {
		names = append(names, n)
	}
	sort.Strings(names)
	var all []BackendEndpoint
	for _, n := range names {
		all = append(all, d.slices[n]...)
	}
	d.sink.Sync(all)
}

// convert maps an EndpointSlice into BackendEndpoints. Per the Kubernetes API,
// a nil ready condition means ready and a nil terminating condition means not
// terminating.
func (d *K8sEndpointSliceDiscovery) convert(es *endpointSlice) []BackendEndpoint {
	if es.AddressType == "FQDN" {
		return nil
	}
	port := d.cfg.Port
	if port == 0 {
		for _, p := range es.Ports {
			if p.Port != nil {
				port = int(*p.Port)
				break
			}
		}
	}
	if port == 0 {
		return nil
	}
	var out []BackendEndpoint
	for _, e := range es.Endpoints {
		if len(e.Addresses) == 0 {
			continue
		}
		addr := e.Addresses[0]
		id := addr
		switch {
		case e.TargetRef != nil && e.TargetRef.Name != "":
			id = e.TargetRef.Name
		case e.Hostname != nil && *e.Hostname != "":
			id = *e.Hostname
		}
		base := d.cfg.Scheme + "://" + net.JoinHostPort(addr, strconv.Itoa(port))
		out = append(out, BackendEndpoint{
			ID:          id,
			URL:         base,
			MetricsURL:  base + d.cfg.MetricsPath,
			Ready:       e.Conditions.Ready == nil || *e.Conditions.Ready,
			Terminating: e.Conditions.Terminating != nil && *e.Conditions.Terminating,
		})
	}
	return out
}
