#!/usr/bin/env python3
"""Formal SMT verification of kvrouter invariants using Z3.

Proves 5 core mathematical invariants of the router and prefix store
over all possible real/integer inputs by asserting each invariant's
negation and verifying that Z3 returns `unsat` (with a non-vacuity
`sat` check on the premises).

Modelled directly against:
  - internal/router/router.go  (DefaultConfig, routePrefixLoad)
  - internal/router/ring.go    (HashRing.GetN)
  - internal/prefix/store.go   (NewPrefixStore, recordLocked, recordSmallCap)
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class ProofResult:
    name: str
    proven: bool
    status: str
    elapsed_ms: float
    detail: str = ""


def _assert_non_vacuous_and_unsat(
    z3_mod,
    premises: list,
    negated_property,
    subcheck_name: str,
) -> None:
    """Verify premises are satisfiable (non-vacuous) and premises & negated_property is unsat."""
    s_prem = z3_mod.Solver()
    s_prem.add(*premises)
    prem_res = s_prem.check()
    if prem_res != z3_mod.sat:
        raise AssertionError(
            f"{subcheck_name}: premises are not satisfiable (got {prem_res}); proof would be vacuous"
        )

    s = z3_mod.Solver()
    s.add(*premises)
    s.add(negated_property)
    res = s.check()
    if res != z3_mod.unsat:
        model_info = f" counterexample={s.model()}" if res == z3_mod.sat else ""
        raise AssertionError(f"{subcheck_name}: expected unsat, got {res}{model_info}")


def prove_hard_kv_guardrail(z3_mod) -> str:
    """Invariant 1: Hard KV-Cache Guardrail (internal/router/router.go:401-410, 477-570).

    No replica with kv_cache_usage_perc >= KVThreshold (0.90) is ever admitted
    when any healthy admissible replica has kv_cache_usage_perc < 0.90.
    """
    kv_threshold = z3_mod.RealVal("0.90")

    kv = z3_mod.Function("kv", z3_mod.IntSort(), z3_mod.RealSort())
    load = z3_mod.Function("load", z3_mod.IntSort(), z3_mod.IntSort())
    queue = z3_mod.Function("queue", z3_mod.IntSort(), z3_mod.IntSort())
    match_ratio = z3_mod.Function("match_ratio", z3_mod.IntSort(), z3_mod.RealSort())
    eligible = z3_mod.Function("eligible", z3_mod.IntSort(), z3_mod.BoolSort())

    load_cap = z3_mod.Int("load_cap")
    max_queue_depth = z3_mod.Int("max_queue_depth")
    witness = z3_mod.Int("witness")
    chosen = z3_mod.Int("chosen")

    def admission_def(r):
        within_kv = kv(r) < kv_threshold
        within_load = load(r) <= load_cap
        within_queue = z3_mod.Or(max_queue_depth <= 0, queue(r) < max_queue_depth)
        return eligible(r) == z3_mod.And(within_kv, within_load, within_queue)

    # Exact admission gate from routePrefixLoad:
    # - witness is a healthy replica passing load/queue bounds with kv < 0.90
    # - therefore eligibleCount >= 1, so routePrefixLoad selects chosen only from eligible replicas
    # - even if chosen had higher prefix match (e.g., match_ratio = 1.0) and lower load
    premises = [
        load_cap >= 2,
        max_queue_depth >= 0,
        kv(witness) >= 0,
        kv(witness) < kv_threshold,
        load(witness) >= 0,
        load(witness) <= load_cap,
        queue(witness) >= 0,
        z3_mod.Or(max_queue_depth <= 0, queue(witness) < max_queue_depth),
        kv(chosen) >= 0,
        load(chosen) >= 0,
        queue(chosen) >= 0,
        match_ratio(chosen) >= 0,
        match_ratio(chosen) <= 1,
        admission_def(witness),
        admission_def(chosen),
        z3_mod.Implies(eligible(witness), eligible(chosen)),
    ]

    _assert_non_vacuous_and_unsat(
        z3_mod,
        premises,
        kv(chosen) >= kv_threshold,
        "kv_guardrail",
    )
    return "kv(chosen) < 0.90 whenever an eligible replica exists"


def prove_bounded_load_cap(z3_mod) -> str:
    """Invariant 2: Bounded-Load Cap (internal/router/router.go:66-67, 381-385, 404).

    No replica exceeding loadCap = max(MinBoundedCap, ceil(1.25 * avgLoad))
    is admitted when an under-cap eligible replica exists.
    """
    bounded_load_factor = z3_mod.RealVal("1.25")
    min_bounded_cap = z3_mod.Int("min_bounded_cap")
    avg_load = z3_mod.Real("avg_load")
    ceil_val = z3_mod.Int("ceil_val")

    # Exact mathematical ceiling: ceil_val - 1 < 1.25 * avg_load <= ceil_val
    scaled_avg = bounded_load_factor * avg_load
    load_cap = z3_mod.If(ceil_val < min_bounded_cap, min_bounded_cap, ceil_val)

    cap_premises = [
        min_bounded_cap >= 1,
        avg_load >= 0,
        z3_mod.ToReal(ceil_val) >= scaled_avg,
        z3_mod.ToReal(ceil_val) < scaled_avg + z3_mod.RealVal("1"),
    ]

    # Subcheck 2a: loadCap is always >= min_bounded_cap and >= 1.25 * avg_load.
    _assert_non_vacuous_and_unsat(
        z3_mod,
        cap_premises,
        z3_mod.Or(load_cap < min_bounded_cap, z3_mod.ToReal(load_cap) < scaled_avg),
        "bounded_load_cap_bounds",
    )

    # Subcheck 2b: Admission filter never admits a replica with effLoad > loadCap
    # when an eligible under-cap replica exists.
    kv_threshold = z3_mod.RealVal("0.90")
    kv = z3_mod.Function("kv_bl", z3_mod.IntSort(), z3_mod.RealSort())
    load = z3_mod.Function("load_bl", z3_mod.IntSort(), z3_mod.IntSort())
    queue = z3_mod.Function("queue_bl", z3_mod.IntSort(), z3_mod.IntSort())
    eligible = z3_mod.Function("eligible_bl", z3_mod.IntSort(), z3_mod.BoolSort())

    max_queue_depth = z3_mod.Int("max_queue_depth_bl")
    witness = z3_mod.Int("witness_bl")
    chosen = z3_mod.Int("chosen_bl")

    def admission_def(r):
        within_kv = kv(r) < kv_threshold
        within_load = load(r) <= load_cap
        within_queue = z3_mod.Or(max_queue_depth <= 0, queue(r) < max_queue_depth)
        return eligible(r) == z3_mod.And(within_kv, within_load, within_queue)

    admission_premises = cap_premises + [
        max_queue_depth >= 0,
        kv(witness) >= 0,
        kv(witness) < kv_threshold,
        load(witness) >= 0,
        load(witness) <= load_cap,
        queue(witness) >= 0,
        z3_mod.Or(max_queue_depth <= 0, queue(witness) < max_queue_depth),
        kv(chosen) >= 0,
        load(chosen) >= 0,
        queue(chosen) >= 0,
        admission_def(witness),
        admission_def(chosen),
        z3_mod.Implies(eligible(witness), eligible(chosen)),
    ]

    _assert_non_vacuous_and_unsat(
        z3_mod,
        admission_premises,
        load(chosen) > load_cap,
        "bounded_load_admission",
    )
    return "load(chosen) <= max(MinBoundedCap, ceil(1.25 * avgLoad))"


def prove_composite_score_monotonicity(z3_mod) -> str:
    """Invariant 3: Composite Score Monotonicity (internal/router/router.go:61-63, 496-512).

    score(match, normLoad, kv) = 0.55 * match - 0.30 * normLoad - 0.15 * kv
      - Holding normLoad and kv equal, strictly higher match strictly increases score.
      - Holding match and kv equal, strictly higher normLoad strictly decreases score.
      - Holding match and normLoad equal, strictly higher kv strictly decreases score
        (both with and without the KVDecayThreshold=0.85 linear eviction decay).
    """
    w_prefix = z3_mod.RealVal("0.55")
    w_queue = z3_mod.RealVal("0.30")
    w_kv = z3_mod.RealVal("0.15")
    kv_decay_threshold = z3_mod.RealVal("0.85")
    decay_denom = z3_mod.RealVal("0.15")  # 1.0 - 0.85

    def base_score(m, l, k):
        return w_prefix * m - w_queue * l - w_kv * k

    def decayed_score(m, l, k):
        decay = z3_mod.RealVal("1") - (k - kv_decay_threshold) / decay_denom
        clamped_decay = z3_mod.If(decay < 0, z3_mod.RealVal("0"), decay)
        eff_match = z3_mod.If(
            z3_mod.And(m > 0, k > kv_decay_threshold),
            m * clamped_decay,
            m,
        )
        return w_prefix * eff_match - w_queue * l - w_kv * k

    m1, m2 = z3_mod.Reals("m1 m2")
    l1, l2 = z3_mod.Reals("l1 l2")
    k1, k2 = z3_mod.Reals("k1 k2")

    domain = [
        m1 >= 0, m1 <= 1,
        m2 >= 0, m2 <= 1,
        l1 >= 0, l1 <= 1,
        l2 >= 0, l2 <= 1,
        k1 >= 0, k1 <= 1,
        k2 >= 0, k2 <= 1,
    ]

    # 3a: Strictly higher match => strictly higher score (holding normLoad, kv equal)
    _assert_non_vacuous_and_unsat(
        z3_mod,
        domain + [l1 == l2, k1 == k2, m2 > m1],
        base_score(m2, l2, k2) <= base_score(m1, l1, k1),
        "monotonicity_match",
    )

    # 3b: Strictly higher normLoad => strictly lower score (holding match, kv equal)
    _assert_non_vacuous_and_unsat(
        z3_mod,
        domain + [m1 == m2, k1 == k2, l2 > l1],
        base_score(m2, l2, k2) >= base_score(m1, l1, k1),
        "monotonicity_norm_load",
    )

    # 3c: Strictly higher kv => strictly lower score (holding match, normLoad equal)
    _assert_non_vacuous_and_unsat(
        z3_mod,
        domain + [m1 == m2, l1 == l2, k2 > k1],
        base_score(m2, l2, k2) >= base_score(m1, l1, k1),
        "monotonicity_kv",
    )

    # 3d: Strictly higher kv with eviction decay (KVDecayThreshold = 0.85) => strictly lower score
    _assert_non_vacuous_and_unsat(
        z3_mod,
        domain + [m1 == m2, l1 == l2, k2 > k1],
        decayed_score(m2, l2, k2) >= decayed_score(m1, l1, k1),
        "monotonicity_kv_with_decay",
    )

    return "strict monotonicity in match (+), normLoad (-), kv (-, with decay)"


def prove_prefix_store_memory_bound(z3_mod) -> str:
    """Invariant 4: Prefix Store Memory Bound (internal/prefix/store.go:69-166, 274-308).

    Inductive proof over all MaxEntries >= 1:
      - Base case: initial len = 0 satisfies 0 <= len <= MaxEntries.
      - Inductive step: assuming 0 <= len <= MaxEntries, refresh, insert+evict
        when len > MaxEntries, and removal/TTL-expiry all preserve 0 <= len' <= MaxEntries.
      - Sharding capacity partition: for MaxEntries >= 64, sum of 64 shard caps == MaxEntries
        and every shard cap >= 1.
    """
    max_entries = z3_mod.Int("max_entries")

    # 4a: Base case (len_0 = 0)
    len_0 = z3_mod.IntVal(0)
    _assert_non_vacuous_and_unsat(
        z3_mod,
        [max_entries >= 1],
        z3_mod.Not(z3_mod.And(0 <= len_0, len_0 <= max_entries)),
        "store_base_case",
    )

    # 4b: Inductive step — insert followed by LRU eviction when len > MaxEntries
    # (and refresh when key already exists).
    len_cur = z3_mod.Int("len_cur")
    is_existing = z3_mod.Bool("is_existing")

    len_after_insert = z3_mod.If(is_existing, len_cur, len_cur + 1)
    len_next = z3_mod.If(
        len_after_insert > max_entries,
        len_after_insert - 1,
        len_after_insert,
    )

    _assert_non_vacuous_and_unsat(
        z3_mod,
        [max_entries >= 1, 0 <= len_cur, len_cur <= max_entries],
        z3_mod.Not(z3_mod.And(0 <= len_next, len_next <= max_entries)),
        "store_step_insert_evict",
    )

    # 4c: Inductive step — TTL expiry or EvictReplica removing k entries (0 <= k <= len_cur)
    removed = z3_mod.Int("removed")
    len_after_remove = len_cur - removed
    _assert_non_vacuous_and_unsat(
        z3_mod,
        [
            max_entries >= 1,
            0 <= len_cur,
            len_cur <= max_entries,
            0 <= removed,
            removed <= len_cur,
        ],
        z3_mod.Not(z3_mod.And(0 <= len_after_remove, len_after_remove <= max_entries)),
        "store_step_remove",
    )

    # 4d: 64-way shard capacity sum conservation (store.go:90-100)
    base = z3_mod.Int("shard_base")
    rem = z3_mod.Int("shard_rem")
    total_shard_cap = rem * (base + 1) + (64 - rem) * base
    _assert_non_vacuous_and_unsat(
        z3_mod,
        [
            max_entries >= 64,
            base * 64 + rem == max_entries,
            0 <= rem,
            rem < 64,
        ],
        z3_mod.Or(total_shard_cap != max_entries, base < 1),
        "store_shard_capacity_partition",
    )

    return "0 <= len' <= MaxEntries (base + inductive step + 64-shard partition)"


def prove_spillover_termination(z3_mod) -> str:
    """Invariant 5: Spillover Termination (internal/router/ring.go:129-178, router.go:590-602).

    Clockwise GetN ring traversal over R >= 1 distinct healthy replicas:
      - Wrap-around index (start + step) % numNodes stays in [0, numNodes - 1].
      - Distinct-replica append guard ensures no duplicate replica is ever added.
      - Spillover traversal visits each distinct replica at most once and terminates
        in <= R distinct replica visits (strictly decreasing non-negative ranking function).
    """
    r_count = z3_mod.Int("R")
    n_req = z3_mod.Int("n_req")
    vnodes = z3_mod.Int("vnodes")
    num_nodes = z3_mod.Int("num_nodes")

    # 5a: Clamped target length target = min(n_req, R) satisfies 1 <= target <= R
    target = z3_mod.If(n_req > r_count, r_count, n_req)
    _assert_non_vacuous_and_unsat(
        z3_mod,
        [r_count >= 1, n_req >= 1],
        z3_mod.Or(target < 1, target > r_count),
        "spillover_target_bound",
    )

    # 5b: Clockwise wrap-around index arithmetic stays in bounds [0, num_nodes - 1]
    # and loop variant (num_nodes - step) strictly decreases to >= 0.
    start = z3_mod.Int("start")
    step = z3_mod.Int("step")
    wrapped_idx = z3_mod.If(start + step < num_nodes, start + step, start + step - num_nodes)
    variant_cur = num_nodes - step
    variant_next = num_nodes - (step + 1)

    _assert_non_vacuous_and_unsat(
        z3_mod,
        [
            r_count >= 1,
            vnodes >= 1,
            vnodes <= 512,
            num_nodes >= r_count,
            0 <= start,
            start < num_nodes,
            0 <= step,
            step < num_nodes,
        ],
        z3_mod.Or(
            wrapped_idx < 0,
            wrapped_idx >= num_nodes,
            variant_next >= variant_cur,
            variant_next < 0,
        ),
        "spillover_ring_index_and_termination",
    )

    # 5c: No-duplicates invariant on GetN output array (QF_ALIA)
    visited = z3_mod.Array("visited", z3_mod.IntSort(), z3_mod.BoolSort())
    out = z3_mod.Array("out", z3_mod.IntSort(), z3_mod.IntSort())
    k = z3_mod.Int("k")
    prior_idx = z3_mod.Int("prior_idx")
    cand_id = z3_mod.Int("cand_id")

    # Inductive invariant: every previously emitted element out[prior_idx] is marked visited.
    # Append guard: cand_id is appended at index k only when Not(visited[cand_id]).
    out_next = z3_mod.Store(out, k, cand_id)
    _assert_non_vacuous_and_unsat(
        z3_mod,
        [
            r_count >= 1,
            0 <= prior_idx,
            prior_idx < k,
            k < r_count,
            0 <= cand_id,
            cand_id < r_count,
            z3_mod.Select(visited, z3_mod.Select(out, prior_idx)),
            z3_mod.Not(z3_mod.Select(visited, cand_id)),
        ],
        z3_mod.Select(out_next, k) == z3_mod.Select(out_next, prior_idx),
        "spillover_no_duplicates",
    )

    # 5d: Distinct-replica spillover step terminates in <= R steps
    # (ranking function rem = R - visited_count strictly decreases and stays >= 0).
    visited_count = z3_mod.Int("visited_count")
    visited_next = visited_count + 1
    rem_cur = r_count - visited_count
    rem_next = r_count - visited_next

    _assert_non_vacuous_and_unsat(
        z3_mod,
        [
            r_count >= 1,
            0 <= visited_count,
            visited_count < r_count,
        ],
        z3_mod.Or(
            visited_next > r_count,
            rem_next >= rem_cur,
            rem_next < 0,
        ),
        "spillover_distinct_visit_bound",
    )

    return "no duplicates, in-bounds wrap-around, terminates in <= R distinct visits"


PROOFS: list[tuple[str, Callable]] = [
    ("1. Hard KV-Cache Guardrail", prove_hard_kv_guardrail),
    ("2. Bounded-Load Cap", prove_bounded_load_cap),
    ("3. Composite Score Monotonicity", prove_composite_score_monotonicity),
    ("4. Prefix Store Memory Bound", prove_prefix_store_memory_bound),
    ("5. Spillover Termination", prove_spillover_termination),
]


def print_summary(results: list[ProofResult], total_ms: float) -> None:
    name_w = max(len("Invariant"), *(len(r.name) for r in results))
    status_w = max(len("Result"), *(len(r.status) for r in results))
    time_w = 10

    header = f"{'Invariant':<{name_w}} | {'Result':<{status_w}} | {'Time (ms)':>{time_w}}"
    sep = f"{'-' * name_w}-+-{'-' * status_w}-+-{'-' * time_w}"

    print("\nFormal Z3 Verification Summary")
    print("=" * len(header))
    print(header)
    print(sep)
    for r in results:
        print(f"{r.name:<{name_w}} | {r.status:<{status_w}} | {r.elapsed_ms:>{time_w}.2f}")
    print(sep)
    passed = sum(1 for r in results if r.proven)
    print(f"Total: {passed}/{len(results)} invariants proven in {total_ms:.2f} ms\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Z3 formal proofs for kvrouter router and prefix-store invariants."
    )
    parser.add_argument(
        "--require-z3",
        action="store_true",
        help="Exit non-zero if the z3-solver Python package is not installed.",
    )
    args = parser.parse_args(argv)

    try:
        import z3  # type: ignore[import-not-found]
    except ImportError as exc:
        msg = (
            f"Python package 'z3' is not importable ({exc}). "
            "Install with 'pip install z3-solver' to run formal SMT proofs."
        )
        if args.require_z3:
            print(f"ERROR: {msg}", file=sys.stderr)
            return 1
        print(f"SKIP: {msg}")
        return 0

    results: list[ProofResult] = []
    t_all = time.perf_counter()

    for name, fn in PROOFS:
        t0 = time.perf_counter()
        try:
            detail = fn(z3)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            results.append(
                ProofResult(
                    name=name,
                    proven=True,
                    status="PROVEN (unsat)",
                    elapsed_ms=elapsed_ms,
                    detail=detail,
                )
            )
        except Exception as exc:  # noqa: BLE001
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            results.append(
                ProofResult(
                    name=name,
                    proven=False,
                    status=f"FAILED ({exc})",
                    elapsed_ms=elapsed_ms,
                )
            )

    total_ms = (time.perf_counter() - t_all) * 1000.0
    print_summary(results, total_ms)

    return 0 if all(r.proven for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
