package metrics

import (
	"math"
	"strings"
	"testing"
)

// FuzzMetricsParse feeds arbitrary Prometheus text to every backend adapter and asserts:
//   - no panics,
//   - 0 <= KVCacheUsage <= 1 (and never NaN) whenever err == nil,
//   - determinism, a Healthy result on success, and a zero-value result on error.
func FuzzMetricsParse(f *testing.F) {
	seeds := []string{
		// vLLM.
		"# HELP vllm:num_requests_running Number of requests in model execution batches.\n" +
			"# TYPE vllm:num_requests_running gauge\n" +
			"vllm:num_requests_running{model_name=\"llama\"} 3\n" +
			"vllm:num_requests_waiting{model_name=\"llama\"} 7\n" +
			"vllm:gpu_cache_usage_perc{model_name=\"llama\"} 0.42\n" +
			"vllm:prefix_cache_hits_total{model_name=\"llama\"} 1234\n" +
			"vllm:prefix_cache_queries_total{model_name=\"llama\"} 2000\n",
		"vllm:kv_cache_usage_perc 0.95\nvllm:num_requests_running 1\n",
		// llama.cpp.
		"llamacpp:requests_processing 2\nllamacpp:requests_deferred 5\nllamacpp:kv_cache_usage_ratio 0.5\n" +
			"llamacpp:prompt_tokens_total 1000\nllamacpp:prompt_tokens_cached_total 400\n",
		// Labeled / escaped label values.
		`vllm:num_requests_running{model_name="a\"b}c",engine="0"} 4` + "\n",
		`vllm:num_requests_waiting{path="C:\\dir\\",x="}"} 1` + "\n",
		`vllm:gpu_cache_usage_perc{a="b\nc"} 0.3 1700000000000` + "\n",
		// Comments / blanks.
		"# just a comment\n\n   \n# TYPE x counter\n",
		// Scientific notation, special values, out-of-range.
		"vllm:gpu_cache_usage_perc 9.5e-1\n",
		"vllm:gpu_cache_usage_perc 1e308\n",
		"vllm:gpu_cache_usage_perc -5\n",
		"vllm:gpu_cache_usage_perc NaN\n",
		"vllm:gpu_cache_usage_perc +Inf\n",
		"vllm:gpu_cache_usage_perc -Inf\n",
		"llamacpp:kv_cache_usage_ratio 2.5E0\n",
		"vllm:num_requests_running 1e300\nvllm:num_requests_running 1e300\n",
		"vllm:prefix_cache_hits_total 1.7976931348623157e308\nvllm:prefix_cache_hits_total 1.7976931348623157e308\n",
		// Malformed.
		"vllm:gpu_cache_usage_perc\n",
		"vllm:gpu_cache_usage_perc abc\n",
		"vllm:gpu_cache_usage_perc{unclosed=\"x 0.5\n",
		"{} 1\n",
		" 1\n",
		"vllm:gpu_cache_usage_perc{a=\"b\"}0.5\n",
		"vllm:gpu_cache_usage_perc\t0.5\t123\n",
		"vllm:gpu_cache_usage_perc 0.5 \r\nvllm:num_requests_running 2\r\n",
		"\x00\xff\xfe garbage\n",
		"",
		strings.Repeat("a", 2<<20) + " 1\n", // exceeds scanner max token size
	}
	for _, s := range seeds {
		f.Add(s)
	}

	adapters := []struct {
		name string
		a    MetricsAdapter
	}{
		{"vllm", VLLMAdapter{}},
		{"llamacpp", LlamaCppAdapter{}},
		{"auto", AutoAdapter{}},
	}

	f.Fuzz(func(t *testing.T, input string) {
		for _, ad := range adapters {
			tel, err := ad.a.Parse(strings.NewReader(input))
			tel2, err2 := ad.a.Parse(strings.NewReader(input))

			if (err == nil) != (err2 == nil) {
				t.Fatalf("%s: non-deterministic error: %v vs %v", ad.name, err, err2)
			}
			if err != nil {
				if tel != (ReplicaTelemetry{}) {
					t.Fatalf("%s: error result not zero-valued: %+v", ad.name, tel)
				}
				continue
			}

			if math.IsNaN(tel.KVCacheUsage) || tel.KVCacheUsage < 0 || tel.KVCacheUsage > 1 {
				t.Fatalf("%s: KVCacheUsage=%v out of [0,1] for input %q", ad.name, tel.KVCacheUsage, input)
			}
			if !tel.Healthy {
				t.Fatalf("%s: successful parse must be Healthy", ad.name)
			}
			if !sameTelemetry(tel, tel2) {
				t.Fatalf("%s: non-deterministic telemetry: %+v vs %+v", ad.name, tel, tel2)
			}
		}
	})
}

// sameTelemetry compares telemetry treating NaN as equal to NaN (sums of huge values may overflow to Inf).
func sameTelemetry(a, b ReplicaTelemetry) bool {
	eq := func(x, y float64) bool { return x == y || (math.IsNaN(x) && math.IsNaN(y)) }
	return a.Running == b.Running &&
		a.Waiting == b.Waiting &&
		eq(a.KVCacheUsage, b.KVCacheUsage) &&
		eq(a.PrefixCacheHits, b.PrefixCacheHits) &&
		eq(a.PrefixCacheQueries, b.PrefixCacheQueries) &&
		a.Healthy == b.Healthy &&
		a.LastScraped.Equal(b.LastScraped)
}
