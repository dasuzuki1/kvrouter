package discovery

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/dasuzuki1/kvrouter/internal/metrics"
	"github.com/dasuzuki1/kvrouter/internal/prefix"
	"github.com/dasuzuki1/kvrouter/internal/router"
)

// ---- helpers ----

func newTestRouter() (*router.Router, *prefix.PrefixStore) {
	store := prefix.NewPrefixStore(prefix.StoreConfig{})
	return router.New(router.DefaultConfig(), store, nil), store
}

func eventually(t *testing.T, what string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if cond() {
			return
		}
		time.Sleep(2 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for: %s", what)
}

func replicaIDs(rt *router.Router) []string {
	var ids []string
	for _, r := range rt.Replicas() {
		ids = append(ids, r.ID)
	}
	return ids
}

func replicaByID(rt *router.Router, id string) *router.Replica {
	for _, r := range rt.Replicas() {
		if r.ID == id {
			return r
		}
	}
	return nil
}

type targetSink struct {
	mu    sync.Mutex
	calls [][]metrics.ScrapeTarget
}

func (s *targetSink) record(ts []metrics.ScrapeTarget) {
	s.mu.Lock()
	s.calls = append(s.calls, ts)
	s.mu.Unlock()
}

func (s *targetSink) last() []metrics.ScrapeTarget {
	s.mu.Lock()
	defer s.mu.Unlock()
	if len(s.calls) == 0 {
		return nil
	}
	return s.calls[len(s.calls)-1]
}

func (s *targetSink) count() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.calls)
}

func targetIDs(ts []metrics.ScrapeTarget) string {
	var ids []string
	for _, t := range ts {
		ids = append(ids, t.ID)
	}
	return strings.Join(ids, ",")
}

// ---- StaticDiscovery ----

func TestStaticDiscoverySync(t *testing.T) {
	rt, _ := newTestRouter()
	ts := &targetSink{}
	rec := NewReconciler(rt, ts.record)
	sd := NewStaticDiscovery([]string{"http://127.0.0.1:8081/", "https://b.example:9000"}, rec)
	if err := sd.Sync(); err != nil {
		t.Fatal(err)
	}
	if got := strings.Join(replicaIDs(rt), ","); got != "replica-0,replica-1" {
		t.Fatalf("replicas = %s", got)
	}
	if u := replicaByID(rt, "replica-0").URL; u != "http://127.0.0.1:8081" {
		t.Fatalf("url = %q", u)
	}
	want := []metrics.ScrapeTarget{
		{ID: "replica-0", MetricsURL: "http://127.0.0.1:8081/metrics"},
		{ID: "replica-1", MetricsURL: "https://b.example:9000/metrics"},
	}
	got := ts.last()
	if len(got) != 2 || got[0] != want[0] || got[1] != want[1] {
		t.Fatalf("targets = %+v", got)
	}

	// Run syncs once and blocks until cancelled.
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { done <- sd.Run(ctx) }()
	cancel()
	select {
	case err := <-done:
		if err != nil {
			t.Fatal(err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("Run did not return")
	}
	if ts.count() != 1 {
		t.Fatalf("identical resync must not re-notify; calls=%d", ts.count())
	}
}

func TestStaticDiscoveryInvalid(t *testing.T) {
	if _, err := ParseStaticBackends(" , "); err == nil {
		t.Fatal("expected error for empty list")
	}
	if _, err := ParseStaticBackends("ftp://x"); err == nil {
		t.Fatal("expected error for bad scheme")
	}
	urls, err := ParseStaticBackends("http://a:1/, http://b:2")
	if err != nil || len(urls) != 2 || urls[0] != "http://a:1" {
		t.Fatalf("urls=%v err=%v", urls, err)
	}
	if err := NewStaticDiscovery([]string{"nope"}, &Reconciler{}).Sync(); err == nil {
		t.Fatal("expected error for invalid URL")
	}
}

// ---- Reconciler ----

func TestReconcilerDrainPreservesInflightAndEvicts(t *testing.T) {
	rt, store := newTestRouter()
	ts := &targetSink{}
	rec := NewReconciler(rt, ts.record)

	ep := func(id string, ready, term bool) BackendEndpoint {
		return BackendEndpoint{ID: id, URL: "http://" + id + ":8000", MetricsURL: "http://" + id + ":8000/metrics", Ready: ready, Terminating: term}
	}
	rec.Sync([]BackendEndpoint{ep("a", true, false), ep("b", true, false), ep("notready", false, false)})
	if got := strings.Join(replicaIDs(rt), ","); got != "a,b" {
		t.Fatalf("never-ready endpoint must not be registered; got %s", got)
	}
	if targetIDs(ts.last()) != "a,b" {
		t.Fatalf("targets = %s", targetIDs(ts.last()))
	}

	hashes := []uint64{11, 22, 33}
	rt.RecordPrefix("a", hashes)
	rt.RecordPrefix("b", hashes)
	a := replicaByID(rt, "a")
	a.IncInFlight()
	a.IncInFlight()
	before := store.Len()

	// a starts terminating (ready=false too, as in k8s).
	rec.Sync([]BackendEndpoint{ep("a", false, true), ep("b", true, false)})
	if !a.IsDraining() {
		t.Fatal("a must be draining")
	}
	if a.InFlight() != 2 {
		t.Fatalf("in-flight must be preserved, got %d", a.InFlight())
	}
	if _, ok := store.Match(hashes)["a"]; ok {
		t.Fatal("a's prefix entries must be evicted immediately")
	}
	if _, ok := store.Match(hashes)["b"]; !ok {
		t.Fatal("b's prefix entries must survive")
	}
	if store.Len() >= before {
		t.Fatalf("store did not shrink: %d -> %d", before, store.Len())
	}
	if targetIDs(ts.last()) != "b" {
		t.Fatalf("draining endpoint must leave scrape targets; got %s", targetIDs(ts.last()))
	}
	for i := 0; i < 200; i++ {
		d, err := rt.Route([]uint64{uint64(i), uint64(i * 7)}, nil)
		if err != nil || d.Replica.ID != "b" {
			t.Fatalf("route %d -> %v, %v; want b", i, d.Replica, err)
		}
	}

	// Repeated identical snapshot is a no-op.
	n := ts.count()
	rec.Sync([]BackendEndpoint{ep("a", false, true), ep("b", true, false)})
	if ts.count() != n {
		t.Fatal("unchanged targets must not re-notify")
	}

	// b goes notReady only (no terminating) => drains as well.
	rec.Sync([]BackendEndpoint{ep("a", false, true), ep("b", false, false)})
	if !replicaByID(rt, "b").IsDraining() {
		t.Fatal("b must drain when not ready")
	}
	if _, err := rt.Route(hashes, nil); err != router.ErrNoHealthyReplicas {
		t.Fatalf("expected no healthy replicas, got %v", err)
	}

	// b recovers.
	rec.Sync([]BackendEndpoint{ep("a", false, true), ep("b", true, false)})
	if replicaByID(rt, "b").IsDraining() {
		t.Fatal("b must be re-activated when ready again")
	}

	// a disappears: removed entirely.
	rec.Sync([]BackendEndpoint{ep("b", true, false)})
	if got := strings.Join(replicaIDs(rt), ","); got != "b" {
		t.Fatalf("replicas = %s", got)
	}
}

func TestReconcilerURLChangeAndDuplicates(t *testing.T) {
	rt, _ := newTestRouter()
	rec := NewReconciler(rt, nil)
	rec.Sync([]BackendEndpoint{{ID: "p", URL: "http://1.1.1.1:1", Ready: true}})
	rec.Sync([]BackendEndpoint{
		{ID: "p", URL: "http://2.2.2.2:1", Ready: true},
		{ID: "p", URL: "http://3.3.3.3:1", Ready: false, Terminating: true}, // dual-stack dup; active wins
		{ID: ""},
	})
	r := replicaByID(rt, "p")
	if r == nil || r.URL != "http://2.2.2.2:1" || r.IsDraining() {
		t.Fatalf("replica = %+v", r)
	}
}

// ---- fake Kubernetes API (in-memory RoundTripper, no sockets) ----

type watchConn struct {
	req  *http.Request
	pw   *io.PipeWriter
	done chan struct{}
	once sync.Once
}

func (c *watchConn) send(typ, obj string) {
	fmt.Fprintf(c.pw, `{"type":%q,"object":%s}`+"\n", typ, obj)
}

func (c *watchConn) close() {
	c.once.Do(func() { close(c.done); c.pw.Close() })
}

type fakeK8s struct {
	mu          sync.Mutex
	listCount   int
	watchCount  int
	listReqs    []*http.Request
	listFn      func(n int) (int, string)
	watchStatus func(n int) int // nil => 200
	conns       chan *watchConn
}

func newFakeK8s(listFn func(n int) (int, string)) *fakeK8s {
	return &fakeK8s{listFn: listFn, conns: make(chan *watchConn, 64)}
}

func (f *fakeK8s) client() *http.Client { return &http.Client{Transport: f} }

func resp(req *http.Request, code int, body io.ReadCloser) *http.Response {
	return &http.Response{
		StatusCode: code,
		Status:     fmt.Sprintf("%d %s", code, http.StatusText(code)),
		Header:     http.Header{"Content-Type": []string{"application/json"}},
		Body:       body,
		Request:    req,
	}
}

func (f *fakeK8s) RoundTrip(req *http.Request) (*http.Response, error) {
	if err := req.Context().Err(); err != nil {
		return nil, err
	}
	if req.URL.Query().Get("watch") != "true" {
		f.mu.Lock()
		f.listCount++
		n := f.listCount
		f.listReqs = append(f.listReqs, req)
		f.mu.Unlock()
		code, body := f.listFn(n)
		return resp(req, code, io.NopCloser(strings.NewReader(body))), nil
	}

	f.mu.Lock()
	f.watchCount++
	n := f.watchCount
	f.mu.Unlock()
	if f.watchStatus != nil {
		if code := f.watchStatus(n); code != http.StatusOK {
			body := fmt.Sprintf(`{"kind":"Status","code":%d,"reason":"X"}`, code)
			return resp(req, code, io.NopCloser(strings.NewReader(body))), nil
		}
	}
	pr, pw := io.Pipe()
	c := &watchConn{req: req, pw: pw, done: make(chan struct{})}
	go func() {
		select {
		case <-req.Context().Done():
			pw.CloseWithError(req.Context().Err())
		case <-c.done:
		}
	}()
	f.conns <- c
	return resp(req, http.StatusOK, pr), nil
}

func (f *fakeK8s) nextConn(t *testing.T) *watchConn {
	t.Helper()
	select {
	case c := <-f.conns:
		return c
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for watch connection")
		return nil
	}
}

func (f *fakeK8s) lists() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.listCount
}

type podSpec struct {
	name, ip string
	ready    string // "", "true", "false" ("" => condition omitted)
	term     string
}

func sliceJSON(name, rv string, pods ...podSpec) string {
	var eps []string
	for _, p := range pods {
		cond := []string{}
		if p.ready != "" {
			cond = append(cond, `"ready":`+p.ready)
		}
		if p.term != "" {
			cond = append(cond, `"terminating":`+p.term)
		}
		eps = append(eps, fmt.Sprintf(
			`{"addresses":[%q],"conditions":{%s},"targetRef":{"kind":"Pod","name":%q}}`,
			p.ip, strings.Join(cond, ","), p.name))
	}
	return fmt.Sprintf(
		`{"metadata":{"name":%q,"resourceVersion":%q},"addressType":"IPv4","endpoints":[%s],"ports":[{"name":"http","port":8000,"protocol":"TCP"}]}`,
		name, rv, strings.Join(eps, ","))
}

func listJSON(rv string, slices ...string) string {
	return fmt.Sprintf(`{"kind":"EndpointSliceList","metadata":{"resourceVersion":%q},"items":[%s]}`, rv, strings.Join(slices, ","))
}

type sleepRecorder struct {
	mu sync.Mutex
	ds []time.Duration
}

func (s *sleepRecorder) sleep(ctx context.Context, d time.Duration) error {
	s.mu.Lock()
	s.ds = append(s.ds, d)
	s.mu.Unlock()
	return ctx.Err()
}

func (s *sleepRecorder) snapshot() []time.Duration {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]time.Duration(nil), s.ds...)
}

func newK8s(t *testing.T, f *fakeK8s, rec RouterSync, mutate func(*K8sConfig)) (*K8sEndpointSliceDiscovery, *sleepRecorder) {
	t.Helper()
	sr := &sleepRecorder{}
	cfg := K8sConfig{
		APIServer:   "https://kube.test",
		Namespace:   "llm",
		ServiceName: "vllm",
		Token:       "tok",
		HTTPClient:  f.client(),
		BackoffMin:  400 * time.Millisecond,
		BackoffMax:  3 * time.Second,
		Sleep:       sr.sleep,
		Rand:        func() float64 { return 0 }, // jitter floor: exactly d/2
		Logf:        t.Logf,
	}
	if mutate != nil {
		mutate(&cfg)
	}
	d, err := NewK8sEndpointSlice(cfg, rec)
	if err != nil {
		t.Fatal(err)
	}
	return d, sr
}

func runAsync(ctx context.Context, d Discovery) chan error {
	ch := make(chan error, 1)
	go func() { ch <- d.Run(ctx) }()
	return ch
}

func waitRun(t *testing.T, ch chan error) {
	t.Helper()
	select {
	case err := <-ch:
		if err != nil {
			t.Fatalf("Run returned %v", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("Run did not return after cancel")
	}
}

// ---- K8s lifecycle ----

func TestK8sListWatchLifecycle(t *testing.T) {
	f := newFakeK8s(func(n int) (int, string) {
		return 200, listJSON("10", sliceJSON("vllm-abc", "9",
			podSpec{"pod-a", "10.0.0.1", "true", "false"},
			podSpec{"pod-b", "10.0.0.2", "", ""}, // omitted conditions => ready
		))
	})
	rt, store := newTestRouter()
	ts := &targetSink{}
	rec := NewReconciler(rt, ts.record)
	d, _ := newK8s(t, f, rec, nil)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	done := runAsync(ctx, d)

	c1 := f.nextConn(t)
	// Request shape.
	q := c1.req.URL.Query()
	if c1.req.URL.Path != "/apis/discovery.k8s.io/v1/namespaces/llm/endpointslices" ||
		q.Get("labelSelector") != "kubernetes.io/service-name=vllm" ||
		q.Get("resourceVersion") != "10" || q.Get("allowWatchBookmarks") != "true" {
		t.Fatalf("bad watch request: %s", c1.req.URL)
	}
	if got := c1.req.Header.Get("Authorization"); got != "Bearer tok" {
		t.Fatalf("auth header = %q", got)
	}
	if got := strings.Join(replicaIDs(rt), ","); got != "pod-a,pod-b" {
		t.Fatalf("after LIST replicas = %s", got)
	}
	if r := replicaByID(rt, "pod-a"); r.URL != "http://10.0.0.1:8000" {
		t.Fatalf("url = %s", r.URL)
	}
	if targetIDs(ts.last()) != "pod-a,pod-b" || ts.last()[0].MetricsURL != "http://10.0.0.1:8000/metrics" {
		t.Fatalf("targets = %+v", ts.last())
	}

	// ADDED: a second slice with pod-c.
	c1.send("ADDED", sliceJSON("vllm-xyz", "11", podSpec{"pod-c", "10.0.0.3", "true", "false"}))
	eventually(t, "pod-c added", func() bool { return replicaByID(rt, "pod-c") != nil })

	hashes := []uint64{1, 2, 3, 4}
	rt.RecordPrefix("pod-a", hashes)
	rt.RecordPrefix("pod-b", hashes)
	a := replicaByID(rt, "pod-a")
	a.IncInFlight()
	a.IncInFlight()
	a.IncInFlight()

	// MODIFIED: pod-a ready -> terminating.
	c1.send("MODIFIED", sliceJSON("vllm-abc", "12",
		podSpec{"pod-a", "10.0.0.1", "false", "true"},
		podSpec{"pod-b", "10.0.0.2", "true", "false"}))
	eventually(t, "pod-a draining", a.IsDraining)
	if a.InFlight() != 3 {
		t.Fatalf("in-flight must survive drain; got %d", a.InFlight())
	}
	if _, ok := store.Match(hashes)["pod-a"]; ok {
		t.Fatal("pod-a must be evicted from PrefixStore")
	}
	if _, ok := store.Match(hashes)["pod-b"]; !ok {
		t.Fatal("pod-b must keep prefix entries")
	}
	if replicaByID(rt, "pod-a") == nil {
		t.Fatal("draining replica must stay registered for in-flight streams")
	}

	// MODIFIED: pod-b ready -> notReady (not terminating).
	c1.send("MODIFIED", sliceJSON("vllm-abc", "13",
		podSpec{"pod-a", "10.0.0.1", "false", "true"},
		podSpec{"pod-b", "10.0.0.2", "false", "false"}))
	eventually(t, "pod-b draining", replicaByID(rt, "pod-b").IsDraining)
	eventually(t, "targets = pod-c", func() bool { return targetIDs(ts.last()) == "pod-c" })

	// BOOKMARK advances resourceVersion; disconnect => resume from it.
	c1.send("BOOKMARK", `{"metadata":{"resourceVersion":"20"}}`)
	// Send a no-op event after the bookmark to ensure it was consumed (pipe is synchronous).
	c1.send("MODIFIED", sliceJSON("vllm-xyz", "21", podSpec{"pod-c", "10.0.0.3", "true", "false"}))
	c1.close()
	c2 := f.nextConn(t)
	if rv := c2.req.URL.Query().Get("resourceVersion"); rv != "21" {
		t.Fatalf("resume rv = %q, want 21", rv)
	}
	if f.lists() != 1 {
		t.Fatalf("plain reconnect must not relist; lists=%d", f.lists())
	}

	// DELETED: the first slice is gone => pod-a and pod-b removed.
	c2.send("DELETED", sliceJSON("vllm-abc", "22"))
	eventually(t, "pod-a/b removed", func() bool { return strings.Join(replicaIDs(rt), ",") == "pod-c" })
	if a.InFlight() != 3 {
		t.Fatal("handle of removed replica keeps its counter for streams still finishing")
	}

	cancel()
	waitRun(t, done)
}

func TestK8sGoneRelist(t *testing.T) {
	f := newFakeK8s(func(n int) (int, string) {
		if n == 1 {
			return 200, listJSON("5", sliceJSON("s", "5",
				podSpec{"old", "10.0.0.1", "true", ""}, podSpec{"keep", "10.0.0.2", "true", ""}))
		}
		return 200, listJSON("50", sliceJSON("s", "50",
			podSpec{"keep", "10.0.0.2", "true", ""}, podSpec{"new", "10.0.0.9", "true", ""}))
	})
	f.watchStatus = func(n int) int {
		if n == 2 {
			return http.StatusGone // HTTP-level 410 on the second watch
		}
		return http.StatusOK
	}
	rt, _ := newTestRouter()
	d, sr := newK8s(t, f, NewReconciler(rt, nil), nil)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	done := runAsync(ctx, d)

	c1 := f.nextConn(t)
	if got := strings.Join(replicaIDs(rt), ","); got != "keep,old" {
		t.Fatalf("replicas = %s", got)
	}
	// In-stream ERROR 410 (watch #1) => relist, then watch #2 gets HTTP 410 => relist again.
	c1.send("ERROR", `{"kind":"Status","code":410,"reason":"Expired","message":"too old resource version"}`)

	c3 := f.nextConn(t) // watch #3 after two relists
	if f.lists() != 3 {
		t.Fatalf("lists = %d, want 3", f.lists())
	}
	if rv := c3.req.URL.Query().Get("resourceVersion"); rv != "50" {
		t.Fatalf("rv after relist = %q", rv)
	}
	if got := strings.Join(replicaIDs(rt), ","); got != "keep,new" {
		t.Fatalf("relist must reconcile removed endpoints; replicas = %s", got)
	}
	if len(sr.snapshot()) != 2 {
		t.Fatalf("each gone must back off exactly once, sleeps=%v", sr.snapshot())
	}
	cancel()
	waitRun(t, done)
}

func TestK8sReconnectBackoff(t *testing.T) {
	f := newFakeK8s(func(n int) (int, string) {
		return 200, listJSON("1", sliceJSON("s", "1", podSpec{"p", "10.0.0.1", "true", ""}))
	})
	f.watchStatus = func(n int) int {
		if n <= 4 {
			return http.StatusInternalServerError // 4 transient failures
		}
		return http.StatusOK
	}
	rt, _ := newTestRouter()
	d, sr := newK8s(t, f, NewReconciler(rt, nil), nil)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	done := runAsync(ctx, d)

	c := f.nextConn(t) // 5th watch succeeds
	// Jitter floor (Rand=0): min/2 doubling, capped at max/2: 200ms,400ms,800ms,1.5s(capped 3s/2)
	want := []time.Duration{200 * time.Millisecond, 400 * time.Millisecond, 800 * time.Millisecond, 1500 * time.Millisecond}
	got := sr.snapshot()
	if len(got) != len(want) {
		t.Fatalf("sleeps = %v, want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("sleeps = %v, want %v", got, want)
		}
	}
	if f.lists() != 1 {
		t.Fatalf("5xx on watch must not relist; lists=%d", f.lists())
	}

	// Progress resets the backoff: event, then mid-stream drop => first-step delay again.
	c.send("MODIFIED", sliceJSON("s", "2", podSpec{"p", "10.0.0.1", "true", ""}))
	c.pw.CloseWithError(io.ErrUnexpectedEOF)
	c.close()
	f.nextConn(t)
	got = sr.snapshot()
	if len(got) != 5 || got[4] != 200*time.Millisecond {
		t.Fatalf("backoff should reset after progress; sleeps = %v", got)
	}
	cancel()
	waitRun(t, done)
}

func TestK8sBackoffJitterBounds(t *testing.T) {
	f := newFakeK8s(nil)
	for _, r := range []float64{0, 0.5, 0.999999} {
		d, _ := newK8s(t, f, &Reconciler{}, func(c *K8sConfig) {
			c.BackoffMin, c.BackoffMax = time.Second, 8*time.Second
			c.Rand = func() float64 { return r }
		})
		for n := 0; n < 12; n++ {
			full := time.Second << min(n, 3)
			got := d.backoff(n)
			if got < full/2 || got >= full {
				t.Fatalf("n=%d r=%v: %v not in [%v,%v)", n, r, got, full/2, full)
			}
		}
	}
}

func TestK8sListFailureRetries(t *testing.T) {
	f := newFakeK8s(func(n int) (int, string) {
		if n < 3 {
			return http.StatusForbidden, `{"kind":"Status","code":403}`
		}
		return 200, listJSON("1", sliceJSON("s", "1", podSpec{"p", "10.0.0.1", "true", ""}))
	})
	rt, _ := newTestRouter()
	d, sr := newK8s(t, f, NewReconciler(rt, nil), nil)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	done := runAsync(ctx, d)
	f.nextConn(t)
	if f.lists() != 3 || len(sr.snapshot()) != 2 {
		t.Fatalf("lists=%d sleeps=%v", f.lists(), sr.snapshot())
	}
	if replicaByID(rt, "p") == nil {
		t.Fatal("p missing")
	}
	cancel()
	waitRun(t, done)
}

func TestK8sNoGoroutineLeakOnCancel(t *testing.T) {
	before := runtime.NumGoroutine()

	for i := 0; i < 5; i++ {
		f := newFakeK8s(func(n int) (int, string) {
			return 200, listJSON("1", sliceJSON("s", "1", podSpec{"p", "10.0.0.1", "true", ""}))
		})
		rt, _ := newTestRouter()
		d, _ := newK8s(t, f, NewReconciler(rt, nil), nil)
		ctx, cancel := context.WithCancel(context.Background())
		done := runAsync(ctx, d)
		c := f.nextConn(t)
		c.send("MODIFIED", sliceJSON("s", "2", podSpec{"p", "10.0.0.1", "false", "true"}))
		eventually(t, "drained", func() bool { r := replicaByID(rt, "p"); return r != nil && r.IsDraining() })
		cancel() // watch is still open and blocked in Decode
		waitRun(t, done)
	}

	eventually(t, "goroutines to return to baseline", func() bool {
		return runtime.NumGoroutine() <= before
	})
}

func TestK8sCancelDuringBackoff(t *testing.T) {
	f := newFakeK8s(func(n int) (int, string) { return http.StatusInternalServerError, "boom" })
	rt, _ := newTestRouter()
	entered := make(chan struct{}, 1)
	d, _ := newK8s(t, f, NewReconciler(rt, nil), func(c *K8sConfig) {
		c.Sleep = func(ctx context.Context, _ time.Duration) error {
			select {
			case entered <- struct{}{}:
			default:
			}
			<-ctx.Done()
			return ctx.Err()
		}
	})
	ctx, cancel := context.WithCancel(context.Background())
	done := runAsync(ctx, d)
	<-entered
	cancel()
	waitRun(t, done)
}

// ---- conversion / config ----

func TestK8sConvert(t *testing.T) {
	f := newFakeK8s(nil)
	d, _ := newK8s(t, f, &Reconciler{}, func(c *K8sConfig) { c.MetricsPath = "stats"; c.Port = 9100; c.Scheme = "https" })
	var es endpointSlice
	if err := json.Unmarshal([]byte(`{"metadata":{"name":"s"},"addressType":"IPv6","ports":[{"port":8000}],"endpoints":[
		{"addresses":["fd00::1"],"conditions":{},"targetRef":{"kind":"Pod","name":"p6"}},
		{"addresses":["fd00::2"],"conditions":{"ready":false,"serving":true,"terminating":true},"hostname":"h2"},
		{"addresses":[]}]}`), &es); err != nil {
		t.Fatal(err)
	}
	got := d.convert(&es)
	if len(got) != 2 {
		t.Fatalf("got %+v", got)
	}
	if got[0].ID != "p6" || got[0].URL != "https://[fd00::1]:9100" || got[0].MetricsURL != "https://[fd00::1]:9100/stats" || !got[0].Ready || got[0].Terminating {
		t.Fatalf("ep0 = %+v", got[0])
	}
	if got[1].ID != "h2" || got[1].Ready || !got[1].Terminating {
		t.Fatalf("ep1 = %+v", got[1])
	}
	es.AddressType = "FQDN"
	if len(d.convert(&es)) != 0 {
		t.Fatal("FQDN slices must be ignored")
	}
}

func TestK8sTokenFileReadEachRequest(t *testing.T) {
	dir := t.TempDir()
	tokenPath := filepath.Join(dir, "token")
	if err := os.WriteFile(tokenPath, []byte("first\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	f := newFakeK8s(func(n int) (int, string) { return 200, listJSON("1") })
	d, _ := newK8s(t, f, &Reconciler{Router: nil}, func(c *K8sConfig) { c.Token = ""; c.TokenFile = tokenPath })
	req, err := d.newRequest(context.Background(), "http://x")
	if err != nil || req.Header.Get("Authorization") != "Bearer first" {
		t.Fatalf("req=%v err=%v", req, err)
	}
	if err := os.WriteFile(tokenPath, []byte("rotated"), 0o600); err != nil {
		t.Fatal(err)
	}
	req, _ = d.newRequest(context.Background(), "http://x")
	if req.Header.Get("Authorization") != "Bearer rotated" {
		t.Fatalf("token not re-read: %q", req.Header.Get("Authorization"))
	}
}

func TestNewK8sEndpointSliceValidation(t *testing.T) {
	if _, err := NewK8sEndpointSlice(K8sConfig{APIServer: "http://x"}, &Reconciler{}); err == nil {
		t.Fatal("ServiceName required")
	}
	if _, err := NewK8sEndpointSlice(K8sConfig{APIServer: "http://x", ServiceName: "s"}, nil); err == nil {
		t.Fatal("sink required")
	}
	t.Setenv("KUBERNETES_SERVICE_HOST", "")
	if _, err := NewK8sEndpointSlice(K8sConfig{ServiceName: "s"}, &Reconciler{}); err == nil {
		t.Fatal("APIServer required outside cluster")
	}
	t.Setenv("KUBERNETES_SERVICE_HOST", "10.96.0.1")
	t.Setenv("KUBERNETES_SERVICE_PORT", "443")
	d, err := NewK8sEndpointSlice(K8sConfig{ServiceName: "s", Namespace: "ns"}, &Reconciler{})
	if err != nil {
		t.Fatal(err)
	}
	if d.cfg.APIServer != "https://10.96.0.1:443" || d.cfg.MetricsPath != "/metrics" {
		t.Fatalf("defaults: %+v", d.cfg)
	}
	if _, err := NewK8sEndpointSlice(K8sConfig{ServiceName: "s", CAFile: filepath.Join(t.TempDir(), "missing")}, &Reconciler{}); err == nil {
		t.Fatal("explicit missing CA must error")
	}
}
