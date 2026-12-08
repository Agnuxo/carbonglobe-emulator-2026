#!/usr/bin/env python3
"""Audit site fingerprints using initial-state inputs only, without target access.

The representation, threshold and resource limits are fixed in SPECIFICATION.md.
Only the three explicitly named initial-state arrays are opened by this script.
Diagnostic row mappings are not competition predictions or physical-site proof.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import resource
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Apply these before importing any numerical package. No GPU package is imported.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_name] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
MEMORY_LIMIT = 4 * 1024 ** 3
MAX_SECONDS = 600
TOLERANCE = 1e-5
CHANNELS = 7
AGES = 15
SHAPES = CHANNELS * AGES
DIMENSIONS = SHAPES + CHANNELS
BLOCK_ROWS = 128


class BudgetExceeded(RuntimeError):
    """Indicate an elapsed-time or termination-signal failure."""


class Budget:
    """Enforce the fixed Linux memory limit and a bounded elapsed-time budget."""

    def __init__(self, seconds: int = MAX_SECONDS) -> None:
        if not 1 <= seconds <= MAX_SECONDS:
            raise ValueError("Runtime must be between 1 and 600 seconds")
        if sys.platform != "linux":
            raise RuntimeError("Run on Linux so the address-space cap is enforced")
        self.started = time.monotonic()
        self.seconds = seconds
        _, hard = resource.getrlimit(resource.RLIMIT_AS)
        limit = MEMORY_LIMIT if hard == resource.RLIM_INFINITY else min(MEMORY_LIMIT, hard)
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        self.address_space_limit = limit
        for sig in (signal.SIGALRM, signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, self.stop)
        signal.setitimer(signal.ITIMER_REAL, seconds)

    @staticmethod
    def stop(signum: int, _frame: Any) -> None:
        raise BudgetExceeded(f"Execution interrupted by signal {signum}")

    def check(self) -> None:
        if self.elapsed() >= self.seconds:
            raise BudgetExceeded("The fixed elapsed-time limit was reached")

    def elapsed(self) -> float:
        return time.monotonic() - self.started

    def close(self) -> None:
        signal.setitimer(signal.ITIMER_REAL, 0)


def sha256(path: Path) -> str:
    """Hash an allowed input or an experiment artifact without loading it whole."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_json(path: Path, value: Any) -> None:
    """Write a complete JSON artifact; nonfinite JSON numbers are prohibited."""
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def fingerprint(values: Any, np: Any) -> tuple[Any, dict[str, Any]]:
    """Return float64 channel-major shapes and the seven precision-aware flags."""
    if values.ndim != 3 or values.shape[1:] != (AGES, CHANNELS):
        raise ValueError(f"Expected (sites,15,7), got {values.shape}")
    if values.dtype.kind != "f" or not np.isfinite(values).all():
        raise ValueError("Initial states must be finite floating-point values")
    values64 = values.astype(np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        values32 = values.astype(np.float32)
    if not np.isfinite(values32).all():
        raise ValueError("Initial state cannot be represented as finite float32")
    absolute32 = np.abs(values32)
    with np.errstate(over="ignore", invalid="ignore"):
        spacing = np.spacing(absolute32).astype(np.float64)
    fallback = np.isinf(spacing)
    if fallback.any():
        lower = np.nextafter(absolute32[fallback], np.float32(0)).astype(np.float64)
        spacing[fallback] = absolute32[fallback].astype(np.float64) - lower
    if not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise FloatingPointError("Float32 spacings must be positive and finite")
    minimum = values64.min(axis=1)
    extent = values64.max(axis=1) - minimum
    degenerate = extent <= 8.0 * spacing.max(axis=1)
    shape = np.zeros_like(values64)
    np.divide(values64 - minimum[:, None, :], extent[:, None, :],
              out=shape, where=~degenerate[:, None, :])
    np.clip(shape, 0.0, 1.0, out=shape)
    ordered = shape.transpose(0, 2, 1).reshape(len(values), SHAPES)
    result = np.ascontiguousarray(np.concatenate([ordered, degenerate.astype(np.float64)], axis=1))
    return result, {
        "rows": len(values), "dimensions": DIMENSIONS,
        "degenerate_profiles_by_channel": degenerate.sum(axis=0).astype(int).tolist(),
        "all_profiles_degenerate_rows": int(degenerate.all(axis=1).sum()),
        "backward_spacing_fallback_values": int(fallback.sum()),
    }


def distribution(values: Any, np: Any) -> dict[str, Any]:
    """Summarize finite values with fixed quantiles, without threshold selection."""
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if not len(finite):
        return {"count": 0}
    probabilities = [0, .01, .05, .25, .5, .75, .95, .99, 1]
    names = ["min", "p01", "p05", "p25", "median", "p75", "p95", "p99", "max"]
    result = dict(zip(names, map(float, np.quantile(finite, probabilities))))
    return {"count": len(finite), **result}


def duplicates(features: Any, np: Any) -> dict[str, int]:
    """Count exactly equal fingerprints; near matches are handled separately."""
    unique, counts = np.unique(features, axis=0, return_counts=True)
    return {
        "unique_fingerprints": len(unique),
        "duplicate_groups": int((counts > 1).sum()),
        "rows_in_duplicate_groups": int(counts[counts > 1].sum()),
        "extra_duplicate_rows": int(len(features) - len(unique)),
        "largest_group": int(counts.max()),
    }


def search(query: Any, reference: Any, budget: Budget, np: Any,
           name: str, output: Path | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Search every reference row and verify every possible threshold match.

    Matrix-product distances screen candidates only. Direct feature differences
    determine the final two neighbors and every verified match. The guard is a
    conservative floating-point error allowance, not a tunable match tolerance.
    """
    if query.shape[1] != DIMENSIONS or reference.shape[1] != DIMENSIONS or len(reference) < 2:
        raise ValueError("Invalid fingerprint dimensions or insufficient references")
    if not np.isfinite(query).all() or not np.isfinite(reference).all():
        raise ValueError("Nonfinite fingerprint")
    if np.any(query < 0) or np.any(query > 1) or np.any(reference < 0) or np.any(reference > 1):
        raise ValueError("Fingerprint outside the fixed [0,1] range")
    started = budget.elapsed()
    count = len(query)
    rows = {
        "indices": np.empty((count, 2), dtype=np.int64),
        "distances": np.empty((count, 2), dtype=np.float64),
        "nearest_shape_error": np.empty(count, dtype=np.float64),
        "nearest_flags_equal": np.empty(count, dtype=bool),
        "verified_count": np.zeros(count, dtype=np.int64),
        "unique_index": np.full(count, -1, dtype=np.int64),
        "unique_shape_error": np.full(count, np.nan, dtype=np.float64),
    }
    guard = 64.0 * np.finfo(np.float64).eps * DIMENSIONS ** 2
    verification_radius_squared = SHAPES * TOLERANCE ** 2
    norms = np.einsum("ij,ij->i", reference, reference)
    maximum_candidates = 0
    for start in range(0, count, BLOCK_ROWS):
        budget.check()
        stop = min(start + BLOCK_ROWS, count)
        block = query[start:stop]
        approximate = block @ reference.T
        approximate *= -2.0
        approximate += norms[None, :]
        approximate += np.einsum("ij,ij->i", block, block)[:, None]
        if not np.isfinite(approximate).all() or approximate.min() < -guard:
            raise FloatingPointError("Distance computation exceeded its numerical guard")
        for local, q in enumerate(block):
            if local % 16 == 0:
                budget.check()
            index = start + local
            second_screen = float(np.partition(approximate[local], 1)[1])
            bound = max(second_screen + 2.0 * guard, verification_radius_squared + guard)
            candidates = np.flatnonzero(approximate[local] <= bound)
            maximum_candidates = max(maximum_candidates, len(candidates))
            if len(candidates) < 2:
                raise AssertionError("Candidate screen omitted a required neighbor")
            delta = reference[candidates] - q
            direct_squared = np.einsum("ij,ij->i", delta, delta)
            order = np.lexsort((candidates, direct_squared))
            chosen = order[:2]
            rows["indices"][index] = candidates[chosen]
            rows["distances"][index] = np.sqrt(direct_squared[chosen])
            errors = np.max(np.abs(delta[:, :SHAPES]), axis=1)
            flags_equal = np.all(delta[:, SHAPES:] == 0.0, axis=1)
            rows["nearest_shape_error"][index] = errors[chosen[0]]
            rows["nearest_flags_equal"][index] = flags_equal[chosen[0]]
            accepted = np.flatnonzero(flags_equal & (errors <= TOLERANCE))
            rows["verified_count"][index] = len(accepted)
            if len(accepted) == 1:
                rows["unique_index"][index] = candidates[accepted[0]]
                rows["unique_shape_error"][index] = errors[accepted[0]]
        if start == 0 or stop == count or stop % 2048 == 0:
            print(json.dumps({"search": name, "completed_queries": stop,
                              "total_queries": count, "elapsed_seconds": budget.elapsed()}), flush=True)
    assigned = rows["unique_index"][rows["unique_index"] >= 0]
    assigned_indices, assigned_counts = np.unique(assigned, return_counts=True)
    verified = rows["verified_count"]
    summary = {
        "queries": count, "reference_rows": len(reference),
        "elapsed_seconds": budget.elapsed() - started,
        "nearest_distance": distribution(rows["distances"][:, 0], np),
        "second_distance": distribution(rows["distances"][:, 1], np),
        "distance_gap": distribution(rows["distances"][:, 1] - rows["distances"][:, 0], np),
        "nearest_max_shape_error": distribution(rows["nearest_shape_error"], np),
        "nearest_flags_equal_rows": int(rows["nearest_flags_equal"].sum()),
        "unmatched_rows": int((verified == 0).sum()),
        "uniquely_verified_rows": int((verified == 1).sum()),
        "ambiguous_rows": int((verified > 1).sum()),
        "maximum_verified_candidates": int(verified.max()),
        "distinct_nearest_reference_rows": int(len(np.unique(rows["indices"][:, 0]))),
        "distinct_unique_verified_reference_rows": len(assigned_indices),
        "reference_rows_with_repeated_unique_assignments": int((assigned_counts > 1).sum()),
        "query_rows_in_repeated_unique_assignments": int(assigned_counts[assigned_counts > 1].sum()),
        "unique_verified_max_shape_error": distribution(rows["unique_shape_error"], np),
        "maximum_directly_recomputed_candidates": maximum_candidates,
        "squared_distance_guard": guard,
    }
    if output is not None:
        with output.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["query_row", "nearest_reference_row", "nearest_distance",
                             "second_reference_row", "second_distance", "distance_gap",
                             "nearest_max_shape_error", "nearest_flags_equal",
                             "verified_candidate_count", "unique_verified_reference_row",
                             "unique_verified_max_shape_error"])
            for i in range(count):
                d1, d2 = rows["distances"][i]
                unique_error = rows["unique_shape_error"][i]
                writer.writerow([i, int(rows["indices"][i, 0]), format(d1, ".17g"),
                                 int(rows["indices"][i, 1]), format(d2, ".17g"),
                                 format(d2 - d1, ".17g"), format(rows["nearest_shape_error"][i], ".17g"),
                                 int(rows["nearest_flags_equal"][i]), int(verified[i]),
                                 int(rows["unique_index"][i]),
                                 format(unique_error, ".17g") if math.isfinite(unique_error) else ""])
        summary["diagnostic_file"] = output.name
        summary["diagnostic_sha256"] = sha256(output)
    return rows, summary


def correspondence(results: dict[str, Any], features: dict[str, Any],
                   arrays: dict[str, Any], np: Any) -> dict[str, Any]:
    """Compare SSP fingerprints and their unique historical assignments."""
    a = results["ssp126_to_ssp585"]["unique_index"]
    b = results["ssp585_to_ssp126"]["unique_index"]
    historical_a = results["ssp126_to_historical"]["unique_index"]
    historical_b = results["ssp585_to_historical"]["unique_index"]
    indices = np.arange(len(a))
    valid_a = a >= 0
    mutual = np.zeros(len(a), dtype=bool)
    mutual[valid_a] = b[a[valid_a]] == indices[valid_a]
    both_same_row = (historical_a >= 0) & (historical_b >= 0)
    paired_indices = indices[valid_a]
    paired_b = a[valid_a]
    both_pair = (historical_a[paired_indices] >= 0) & (historical_b[paired_b] >= 0)
    pair_agree = historical_a[paired_indices[both_pair]] == historical_b[paired_b[both_pair]]
    same_error = np.max(np.abs(features["ssp126"][:, :SHAPES] - features["ssp585"][:, :SHAPES]), axis=1)
    same_flags = np.all(features["ssp126"][:, SHAPES:] == features["ssp585"][:, SHAPES:], axis=1)
    return {
        "same_row_equal_raw_state_values": int(np.all(arrays["ssp126"] == arrays["ssp585"], axis=(1, 2)).sum()),
        "same_row_verified_shape_matches": int((same_flags & (same_error <= TOLERANCE)).sum()),
        "same_row_shape_max_error": distribution(same_error, np),
        "unique_ssp126_to_ssp585_pairs": int(valid_a.sum()),
        "mutual_unique_pairs": int(mutual.sum()),
        "unique_cross_scenario_pairs_at_same_row_index": int((valid_a & (a == indices)).sum()),
        "mutual_unique_pairs_at_different_row_indices": int((mutual & (a != indices)).sum()),
        "same_row_both_unique_historical_matches": int(both_same_row.sum()),
        "same_row_equal_unique_historical_matches": int((both_same_row & (historical_a == historical_b)).sum()),
        "shared_unique_historical_reference_rows": int(len(np.intersect1d(historical_a[historical_a >= 0], historical_b[historical_b >= 0]))),
        "cross_scenario_unique_pairs_with_two_historical_matches": int(both_pair.sum()),
        "cross_scenario_unique_pairs_with_agreeing_historical_matches": int(pair_agree.sum()),
    }


def report_markdown(receipt: dict[str, Any]) -> str:
    """Produce an English report with explicit domain and verification limits."""
    lines = ["# Initial-state site identity audit", "",
             f"Completed at {receipt['finished_utc']}. Fixed normalized-shape tolerance: **1e-5**.", "",
             "Only the three initial-state arrays were used. No targets, year-40 values, forcing, geographic masks, model weights or leaderboard feedback were read.", "",
             "## Exhaustive nearest-neighbor results", "",
             "| Search | Unique verified | Ambiguous | Unmatched | Median first distance | Median second distance | Median maximum shape error |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name, value in receipt["searches"].items():
        lines.append(f"| {name} | {value['uniquely_verified_rows']} | {value['ambiguous_rows']} | {value['unmatched_rows']} | {value['nearest_distance']['median']:.9g} | {value['second_distance']['median']:.9g} | {value['nearest_max_shape_error']['median']:.9g} |")
    lines += ["", "A verified match requires identical degeneracy flags and maximum absolute error no greater than 1e-5 across all 105 normalized shape coordinates. Every candidate capable of passing this rule was checked directly. Unique matches are candidate input correspondences; they are not independent proof of biological site identity.", "",
              "## Duplicate fingerprints and repeated assignments", ""]
    for name, value in receipt["populations"].items():
        dup = value["duplicates"]
        lines.append(f"- {name}: {dup['unique_fingerprints']} distinct exact fingerprints; {dup['duplicate_groups']} duplicate groups containing {dup['rows_in_duplicate_groups']} rows; largest group {dup['largest_group']}.")
    for name in ("ssp126_to_historical", "ssp585_to_historical"):
        value = receipt["searches"][name]
        lines.append(f"- {name}: {value['distinct_unique_verified_reference_rows']} distinct uniquely verified historical rows; {value['reference_rows_with_repeated_unique_assignments']} historical rows receive repeated unique assignments, involving {value['query_rows_in_repeated_unique_assignments']} query rows.")
    lines += ["", "## SSP correspondence", ""]
    for name, value in receipt["correspondence"].items():
        if isinstance(value, dict):
            lines.append(f"- {name}: median {value['median']:.9g}; maximum {value['max']:.9g}.")
        else:
            lines.append(f"- {name}: {value}.")
    lines += ["", "## Interpretation", "",
              "This run tests the strict seven-profile positive-affine fingerprint hypothesis at a threshold fixed before seeing results. A failed match does not distinguish a different underlying state from quantization, degeneracy-flag changes or another encoding. The threshold was not relaxed and no other representation was selected using these results. No competition predictions were generated.", "",
              "The earlier historical experiment used static forcing channels and is recorded in SPECIFICATION.md; its zero-match result is not reused as evidence for this distinct state-profile test.", "",
              "## Reproduction and resources", "",
              f"- Elapsed time: {receipt['elapsed_seconds']:.3f} seconds; maximum resident memory: {receipt['maximum_rss_bytes'] / 1024 ** 2:.2f} MiB.",
              f"- Address-space cap: {receipt['address_space_limit_bytes']} bytes; numerical thread limit: 2; elapsed-time limit: 600 seconds.",
              f"- Script SHA-256: `{receipt['script_sha256']}`.",
              f"- Specification SHA-256: `{receipt['specification_sha256']}`.",
              "- Full distributions, input hashes, environment details and correspondence counts are in receipt.json. Per-query diagnostic CSVs retain the first and second neighbor, direct distances, shape errors, flags and verified-match counts.", "",
              "Run the script's smoke command first, then its run command with the three-input data directory, this specification and a new output directory. Existing output directories are rejected.", ""]
    return "\n".join(lines)


def smoke(budget: Budget, np: Any) -> dict[str, Any]:
    """Exercise affine shapes, degenerate precision, ties and exact verification."""
    x = np.arange(15, dtype=np.float32)[None, :, None] * np.arange(1, 8, dtype=np.float32)[None, None, :]
    f, _ = fingerprint(x, np)
    g, _ = fingerprint(2 * x + 4, np)
    np.testing.assert_array_equal(f, g)
    constant = np.ones((1, 15, 7), dtype=np.float32)
    zero, _ = fingerprint(constant, np)
    assert (zero[0, :SHAPES] == 0).all() and (zero[0, SHAPES:] == 1).all()
    maximum, info = fingerprint(np.full((1, 15, 7), np.finfo(np.float32).max, np.float32), np)
    assert info["backward_spacing_fallback_values"] == 105 and (maximum[:, SHAPES:] == 1).all()
    subnormal = np.full((1, 15, 7), np.nextafter(np.float32(0), np.float32(1)), np.float32)
    assert fingerprint(subnormal, np)[0][0, -1] == 1
    reference = np.zeros((5, DIMENSIONS), dtype=np.float64)
    reference[1] = .2
    reference[1, SHAPES:] = 0
    reference[2] = reference[1]
    reference[3] = reference[1]
    reference[3, 0] += .000005
    reference[4] = reference[1]
    reference[4, -1] = 1
    query = np.stack([reference[1], reference[0]])
    rows, _ = search(query, reference, budget, np, "synthetic")
    np.testing.assert_array_equal(rows["indices"][0], [1, 2])
    assert rows["verified_count"].tolist() == [3, 1]
    rng = np.random.default_rng(20261113)
    ref = rng.random((67, DIMENSIONS))
    ref[:, SHAPES:] = (ref[:, SHAPES:] > .5).astype(float)
    q = ref[[3, 13, 52]].copy()
    q[2, 20] += .001
    rows, _ = search(q, ref, budget, np, "synthetic_direct")
    direct = np.sqrt(np.sum((q[:, None, :] - ref[None, :, :]) ** 2, axis=2))
    for i in range(len(q)):
        expected = np.lexsort((np.arange(len(ref)), direct[i]))[:2]
        np.testing.assert_array_equal(rows["indices"][i], expected)
        np.testing.assert_allclose(rows["distances"][i], direct[i, expected], rtol=1e-14, atol=1e-14)
    assert rows["verified_count"].tolist() == [1, 1, 0]
    return {"status": "PASS", "checks": ["active positive-affine invariance", "constant flags", "float32 maximum backward spacing", "subnormal spacing", "deterministic exact ties", "all threshold candidates", "flag mismatch rejection", "direct exhaustive neighbor agreement"], "elapsed_seconds": budget.elapsed()}


def main() -> int:
    """Run a synthetic smoke check or the frozen input-only real-data audit."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("smoke")
    run = sub.add_parser("run")
    run.add_argument("--data-dir", type=Path, required=True)
    run.add_argument("--output-dir", type=Path, required=True)
    run.add_argument("--specification", type=Path, required=True)
    args = parser.parse_args()
    budget = Budget()
    output = None
    receipt: dict[str, Any] = {"status": "STARTED", "started_utc": datetime.now(timezone.utc).isoformat()}
    try:
        import numpy as np
        import threadpoolctl
        with threadpoolctl.threadpool_limits(limits=2):
            pools = threadpoolctl.threadpool_info()
            if any(pool.get("num_threads", 0) > 2 for pool in pools):
                raise RuntimeError("Numerical thread limit was not applied")
            if args.command == "smoke":
                print(json.dumps(smoke(budget, np), indent=2), flush=True)
                return 0
            if not args.specification.is_file():
                raise FileNotFoundError("The frozen specification must exist before the run")
            destination = args.output_dir.resolve()
            if destination.exists():
                raise FileExistsError("Use a new output directory")
            destination.mkdir(parents=True)
            output = destination
            receipt.update({
                "script_sha256": sha256(Path(__file__)),
                "specification_sha256": sha256(args.specification),
                "fixed_tolerance": TOLERANCE, "representation_dimensions": DIMENSIONS,
                "address_space_limit_bytes": budget.address_space_limit,
                "maximum_seconds": MAX_SECONDS, "numerical_threads": 2,
                "python": platform.python_version(), "numpy": np.__version__,
                "threadpoolctl": threadpoolctl.__version__, "thread_pools": pools,
                "inputs": {}, "populations": {}, "searches": {},
            })
            save_json(output / "started.json", receipt)
            inputs = {"historical": ("train_y0.npy", 54152),
                      "ssp126": ("ssp126_test_y0.npy", 6171),
                      "ssp585": ("ssp585_test_y0.npy", 6171)}
            arrays, features = {}, {}
            for name, (filename, expected_rows) in inputs.items():
                budget.check()
                path = args.data_dir / filename
                array = np.load(path, mmap_mode="r", allow_pickle=False)
                if array.shape != (expected_rows, AGES, CHANNELS):
                    raise ValueError(f"Unexpected shape for {filename}: {array.shape}")
                receipt["inputs"][name] = {"file": filename, "shape": list(array.shape),
                                            "dtype": str(array.dtype), "sha256": sha256(path)}
                arrays[name] = array
                features[name], info = fingerprint(array, np)
                info["duplicates"] = duplicates(features[name], np)
                receipt["populations"][name] = info
            results = {}
            for query, reference in (("ssp126", "historical"), ("ssp585", "historical"),
                                     ("ssp126", "ssp585"), ("ssp585", "ssp126")):
                name = f"{query}_to_{reference}"
                results[name], receipt["searches"][name] = search(
                    features[query], features[reference], budget, np, name, output / f"{name}.csv")
                save_json(output / "progress.json", receipt)
            receipt["correspondence"] = correspondence(results, features, arrays, np)
            budget.check()
            receipt.update({"status": "COMPLETE", "finished_utc": datetime.now(timezone.utc).isoformat(),
                            "elapsed_seconds": budget.elapsed(),
                            "maximum_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024})
            save_json(output / "receipt.json", receipt)
            (output / "REPORT.md").write_text(report_markdown(receipt), encoding="utf-8")
            print(json.dumps({"status": "COMPLETE", "elapsed_seconds": budget.elapsed(),
                              "searches": {k: {m: v[m] for m in ("unmatched_rows", "uniquely_verified_rows", "ambiguous_rows")} for k, v in receipt["searches"].items()},
                              "correspondence": receipt["correspondence"]}, indent=2), flush=True)
            return 0
    except BaseException as exc:
        budget.close()
        receipt.update({"status": "FAILED", "error_type": type(exc).__name__, "error": str(exc),
                        "elapsed_seconds": budget.elapsed(),
                        "maximum_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024})
        if output is not None and output.is_dir():
            save_json(output / "failure.json", receipt)
        print(json.dumps({"status": "FAILED", "error_type": type(exc).__name__, "error": str(exc)}), file=sys.stderr, flush=True)
        return 1
    finally:
        budget.close()


if __name__ == "__main__":
    raise SystemExit(main())
