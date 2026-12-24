#!/usr/bin/env python3
"""Interleaved multi-rep benchmark harness + empirical petroleum-economics analytics
for deluair/arps-silicon. Writes complete receipt to data/benchmark_results.json.
"""
from __future__ import annotations

import hashlib
import json
import platform
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "baselines" / "python"))
sys.path.insert(0, str(ROOT / "tests"))

from arps_oracle import compute_eur_py, read_arps_input, run_scipy_batch
from test_arps import (
    test_binary_hardened_gates,
    test_class_a_exact_jacobian_and_eur,
    test_class_b_nlls_vs_scipy_and_c,
    test_shipped_binary_ulp,
)

BIN_ARM64 = ROOT / "dist" / "arps_arm64"
BIN_SIMD = ROOT / "baselines" / "c" / "arps_c_simd"
BIN_SCALAR = ROOT / "baselines" / "c" / "arps_c"
DATA_IN = ROOT / "data" / "arps_input.bin"
META_PATH = ROOT / "data" / "wells_meta.json"
PRICE_PATH = ROOT / "data" / "price_response_series.json"
OUT_JSON = ROOT / "data" / "benchmark_results.json"
OUT_FITS_BIN = ROOT / "data" / "arps_fits_arm64.bin"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ticks_to_ns_safe(ticks: int, cntfrq: int) -> int:
    """Overflow-safe integer conversion from hardware ticks to nanoseconds."""
    return (ticks // cntfrq) * 1_000_000_000 + ((ticks % cntfrq) * 1_000_000_000) // cntfrq


def run_binary_once(bin_path: Path, in_path: Path, out_path: Path) -> dict:
    t0 = time.perf_counter_ns()
    r = subprocess.run([str(bin_path), str(in_path), str(out_path)], check=False)
    wall_ns = time.perf_counter_ns() - t0
    if r.returncode != 0:
        raise RuntimeError(f"{bin_path} exited with rc={r.returncode}")
    hdr = out_path.read_bytes()[:64]
    magic, ver, mode, nw, nconv, ticks, cntfrq, total_iters, nb1, nsw = struct.unpack(
        "<8sIIIIQQQQQ", hdr
    )
    assert magic == b"ARPSOUT1" and ver == 1 and mode == 0
    compute_ns = ticks_to_ns_safe(ticks, cntfrq)
    return {
        "ticks": ticks,
        "cntfrq": cntfrq,
        "compute_ns": compute_ns,
        "compute_ms": compute_ns / 1e6,
        "wall_ms": wall_ns / 1e6,
        "n_wells": nw,
        "n_converged": nconv,
        "total_iters": total_iters,
        "n_b_ge_1": nb1,
        "n_switched": nsw,
    }


def cpu_brand() -> str:
    try:
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except Exception:
        return platform.processor() or platform.machine()


def analyze_empirical_fits(fits_arr: np.ndarray, meta: dict, price_data: dict, hdr: dict) -> dict:
    wells_meta = meta["wells"]
    n = len(wells_meta)
    assert fits_arr.shape == (n, 24)

    qi = fits_arr[:, 0]
    Di = fits_arr[:, 1]
    b = fits_arr[:, 2]
    rmse = fits_arr[:, 3]
    r2 = fits_arr[:, 4]
    eur30_bcf = fits_arr[:, 5] / 1e6     # MCF -> BCF
    eurinf_bcf = fits_arr[:, 6] / 1e6    # MCF -> BCF
    t_sw = fits_arr[:, 7]
    exp_eur30_bcf = fits_arr[:, 15] / 1e6
    harm_eur30_bcf = fits_arr[:, 19] / 1e6
    conv = fits_arr[:, 21] == 1.0
    ms_imp = fits_arr[:, 22] == 1.0
    b_ge_1 = b >= 1.0

    # Compare 30-yr EUR WITH D_min=6%/yr guard vs UNGUARDED pure hyperbolic (d_min=0)
    unguarded_eur30_bcf = np.array([
        compute_eur_py(float(qi[i]), float(Di[i]), float(b[i]), 0.0, hdr["horizon_yr"], 365.25)[0] / 1e6
        for i in range(n)
    ])
    guard_delta_bcf = unguarded_eur30_bcf - eur30_bcf
    guard_pct_reduction_total = 100.0 * float(np.sum(guard_delta_bcf)) / float(np.sum(unguarded_eur30_bcf))

    # Pick a clean illustrative primary-gas well with high R^2, b > 1.0, and switch within 30 yr for chart panel C
    cand = [
        i for i in range(n)
        if wells_meta[i]["product_code"] == "G"
        and wells_meta[i]["n_obs"] >= 60
        and conv[i]
        and r2[i] >= 0.85
        and 1.05 <= b[i] <= 1.85
        and 3.0 <= t_sw[i] <= 18.0
    ]
    if not cand:
        cand = [
            i for i in range(n)
            if conv[i] and r2[i] >= 0.80 and 1.0 <= b[i] <= 1.9 and 2.0 <= t_sw[i] <= 22.0
        ]
    showcase_idx = max(cand, key=lambda i: (r2[i], wells_meta[i]["n_obs"])) if cand else 0

    def group_stats(mask: np.ndarray) -> dict:
        cnt = int(np.sum(mask))
        return {
            "count": cnt,
            "median_qi_mcfd": round(float(np.median(qi[mask])), 2),
            "median_Di_yr": round(float(np.median(Di[mask])), 4),
            "median_b": round(float(np.median(b[mask])), 4),
            "p25_b": round(float(np.percentile(b[mask], 25)), 4),
            "p75_b": round(float(np.percentile(b[mask], 75)), 4),
            "share_b_ge_1_pct": round(100.0 * float(np.mean(b[mask] >= 1.0)), 2),
            "median_r2": round(float(np.median(r2[mask])), 4),
            "median_eur30_bcf": round(float(np.median(eur30_bcf[mask])), 4),
            "total_eur30_tcf": round(float(np.sum(eur30_bcf[mask])) / 1e3, 4),
        }

    is_G = np.array([w["product_code"] == "G" for w in wells_meta])
    is_O = np.array([w["product_code"] == "O" for w in wells_meta])
    is_dw = np.array([w["water_class"] == "deepwater" for w in wells_meta])
    is_sh = np.array([w["water_class"] == "shelf" for w in wells_meta])

    # Price-responsiveness cross-check against FRED MHHNGSP (Henry Hub monthly spot price, 2016-2025)
    months = [m for m in price_data["months"] if m.get("henry_hub_usd_mmbtu") is not None]
    hh = np.array([m["henry_hub_usd_mmbtu"] for m in months], dtype=np.float64)
    gas_bcf = np.array([m["gas_bcf"] for m in months], dtype=np.float64)
    shutin_g = np.array([m["shutin_primary_gas_completions"] for m in months], dtype=np.float64)
    new_fp = np.array([m["new_first_prod_completions"] for m in months], dtype=np.float64)

    r_hh_gas, p_hh_gas = pearsonr(hh, gas_bcf)
    rho_hh_shutin, p_hh_shutin = spearmanr(hh, shutin_g)
    # 3-month lagged Henry Hub vs new first-production entries
    r_hh_new_lag3, p_hh_new_lag3 = spearmanr(hh[:-3], new_fp[3:])

    sw_active = (t_sw > 0.0) & (t_sw < hdr["horizon_yr"])
    return {
        "n_well_completions": n,
        "n_distinct_api_wells": meta["distinct_api_wells"],
        "n_distinct_leases": meta["distinct_leases"],
        "total_post_peak_obs": meta["total_post_peak_obs"],
        "converged_count": int(np.sum(conv)),
        "converged_pct": round(100.0 * float(np.mean(conv)), 2),
        "multistart_improved_count": int(np.sum(ms_imp)),
        "multistart_improved_pct": round(100.0 * float(np.mean(ms_imp)), 2),
        "b_factor_distribution": {
            "median": round(float(np.median(b)), 4),
            "mean": round(float(np.mean(b)), 4),
            "p10": round(float(np.percentile(b, 10)), 4),
            "p25": round(float(np.percentile(b, 25)), 4),
            "p75": round(float(np.percentile(b, 75)), 4),
            "p90": round(float(np.percentile(b, 90)), 4),
            "share_exp_bound_b_le_0_01_pct": round(100.0 * float(np.mean(b <= 0.01)), 2),
            "share_mid_hyp_0_01_to_1_pct": round(100.0 * float(np.mean((b > 0.01) & (b < 1.0))), 2),
            "share_b_ge_1_pct": round(100.0 * float(np.mean(b_ge_1)), 2),
            "count_b_ge_1": int(np.sum(b_ge_1)),
            "share_upper_bound_b_ge_1_99_pct": round(100.0 * float(np.mean(b >= 1.99)), 2),
        },
        "decline_rate_Di_yr": {
            "median": round(float(np.median(Di)), 4),
            "p25": round(float(np.percentile(Di, 25)), 4),
            "p75": round(float(np.percentile(Di, 75)), 4),
        },
        "initial_rate_qi_mcfd": {
            "median": round(float(np.median(qi)), 2),
            "p25": round(float(np.percentile(qi, 25)), 2),
            "p75": round(float(np.percentile(qi, 75)), 2),
        },
        "goodness_of_fit": {
            "median_r2": round(float(np.median(r2)), 4),
            "p75_r2": round(float(np.percentile(r2, 75)), 4),
            "median_rmse_mcfd": round(float(np.median(rmse)), 2),
        },
        "eur_30yr_modified_hyperbolic": {
            "d_min_yr": hdr["d_min"],
            "horizon_yr": hdr["horizon_yr"],
            "median_eur30_bcf": round(float(np.median(eur30_bcf)), 4),
            "p10_eur30_bcf": round(float(np.percentile(eur30_bcf, 10)), 4),
            "p90_eur30_bcf": round(float(np.percentile(eur30_bcf, 90)), 4),
            "total_portfolio_eur30_tcf": round(float(np.sum(eur30_bcf)) / 1e3, 4),
            "total_portfolio_eur_inf_tcf": round(float(np.sum(eurinf_bcf)) / 1e3, 4),
            "total_exp_b0_eur30_tcf": round(float(np.sum(exp_eur30_bcf)) / 1e3, 4),
            "total_harm_b1_eur30_tcf": round(float(np.sum(harm_eur30_bcf)) / 1e3, 4),
            "total_unguarded_hyp_eur30_tcf": round(float(np.sum(unguarded_eur30_bcf)) / 1e3, 4),
            "d_min_guard_30yr_reduction_pct": round(guard_pct_reduction_total, 2),
            "wells_switching_within_30yr": int(np.sum(sw_active)),
            "median_switch_yr_among_switched": round(float(np.median(t_sw[sw_active])), 2) if np.any(sw_active) else 0.0,
        },
        "by_subgroup": {
            "primary_gas_G": group_stats(is_G),
            "associated_gas_O": group_stats(is_O),
            "deepwater": group_stats(is_dw),
            "shelf": group_stats(is_sh),
        },
        "henry_hub_price_response": {
            "months_aligned": len(months),
            "period": f"{months[0]['ym']}..{months[-1]['ym']}",
            "latest_fred_mhhngsp_ym": price_data["latest_fred_mhhngsp_ym"],
            "latest_fred_mhhngsp_usd_mmbtu": price_data["latest_fred_mhhngsp_val"],
            "henry_hub_mean_2016_2025": round(float(np.mean(hh)), 2),
            "henry_hub_min_2016_2025": round(float(np.min(hh)), 2),
            "henry_hub_max_2016_2025": round(float(np.max(hh)), 2),
            "pearson_r_hh_vs_ocs_gas_bcf": round(float(r_hh_gas), 4),
            "p_val_hh_vs_ocs_gas_bcf": round(float(p_hh_gas), 4),
            "spearman_rho_hh_vs_shutin_primary_gas": round(float(rho_hh_shutin), 4),
            "p_val_hh_vs_shutin": round(float(p_hh_shutin), 4),
            "spearman_rho_hh_lag3_vs_new_completions": round(float(r_hh_new_lag3), 4),
            "p_val_hh_lag3_vs_new_completions": round(float(p_hh_new_lag3), 4),
        },
        "showcase_well": {
            "well_id": showcase_idx,
            "api": wells_meta[showcase_idx]["api"],
            "completion": wells_meta[showcase_idx]["completion"],
            "area_block": wells_meta[showcase_idx]["area_block"],
            "operator": wells_meta[showcase_idx]["operator"],
            "water_class": wells_meta[showcase_idx]["water_class"],
            "product_code": wells_meta[showcase_idx]["product_code"],
            "n_obs": wells_meta[showcase_idx]["n_obs"],
            "qi": round(float(qi[showcase_idx]), 3),
            "Di": round(float(Di[showcase_idx]), 4),
            "b": round(float(b[showcase_idx]), 4),
            "r2": round(float(r2[showcase_idx]), 4),
            "eur30_bcf": round(float(eur30_bcf[showcase_idx]), 4),
            "t_switch_yr": round(float(t_sw[showcase_idx]), 2),
            "exp_qi": round(float(fits_arr[showcase_idx, 12]), 3),
            "exp_Di": round(float(fits_arr[showcase_idx, 13]), 4),
            "exp_eur30_bcf": round(float(exp_eur30_bcf[showcase_idx]), 4),
            "harm_qi": round(float(fits_arr[showcase_idx, 16]), 3),
            "harm_Di": round(float(fits_arr[showcase_idx, 17]), 4),
            "harm_eur30_bcf": round(float(harm_eur30_bcf[showcase_idx]), 4),
        },
    }


def main() -> int:
    # 1. Run hardened verification & ULP receipts directly on shipped binary
    gate1 = test_binary_hardened_gates()
    gate2 = test_shipped_binary_ulp()
    gate3 = test_class_a_exact_jacobian_and_eur()
    gate4 = test_class_b_nlls_vs_scipy_and_c()

    # 2. Interleaved multi-rep benchmark across ARM64, NEON-C, Scalar-C
    n_reps = 9
    bins = [("arm64_raw", BIN_ARM64), ("neon_c", BIN_SIMD), ("scalar_c", BIN_SCALAR)]
    runs: dict[str, list[dict]] = {k: [] for k, _ in bins}

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        # Warmup rep (1x each, discarded)
        for name, bp in bins:
            run_binary_once(bp, DATA_IN, td_p / f"warm_{name}.out")

        # 9 interleaved reps with rotating execution order
        for rep in range(n_reps):
            order = bins[rep % 3 :] + bins[: rep % 3]
            for name, bp in order:
                res = run_binary_once(bp, DATA_IN, td_p / f"rep{rep}_{name}.out")
                runs[name].append(res)

    # Write canonical ARM64 fit output for chart generation
    run_binary_once(BIN_ARM64, DATA_IN, OUT_FITS_BIN)

    # 3. Full 2,623-well independent SciPy TRF benchmark (measured, zero extrapolation!)
    print("Running full 2,623-well SciPy TRF baseline benchmark...")
    _, scipy_ms = run_scipy_batch(DATA_IN, limit=None)
    print(f"SciPy TRF full 2,623 wells: {scipy_ms:.2f} ms")

    def summarize(recs: list[dict], bp: Path) -> dict:
        cms = [r["compute_ms"] for r in recs]
        wms = [r["wall_ms"] for r in recs]
        med_c = statistics.median(cms)
        return {
            "binary": str(bp.relative_to(ROOT)),
            "binary_sha256": sha256_file(bp),
            "binary_bytes": bp.stat().st_size,
            "cntfrq_hz": recs[0]["cntfrq"],
            "reps": len(recs),
            "compute_ms_median": round(med_c, 3),
            "compute_ms_min": round(min(cms), 3),
            "compute_ms_max": round(max(cms), 3),
            "compute_ms_iqr": round(float(np.percentile(cms, 75) - np.percentile(cms, 25)), 3),
            "wall_ms_median": round(statistics.median(wms), 3),
            "wells_per_sec": round(recs[0]["n_wells"] / (med_c / 1e3), 1),
            "fits_per_sec": round((recs[0]["n_wells"] * 5) / (med_c / 1e3), 1),
            "n_converged": recs[0]["n_converged"],
            "total_iters": recs[0]["total_iters"],
            "compute_ms_all": [round(x, 3) for x in cms],
        }

    s_arm = summarize(runs["arm64_raw"], BIN_ARM64)
    s_simd = summarize(runs["neon_c"], BIN_SIMD)
    s_scal = summarize(runs["scalar_c"], BIN_SCALAR)

    hdr, _ = read_arps_input(DATA_IN)
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    price_data = json.loads(PRICE_PATH.read_text(encoding="utf-8"))
    fits_arr = np.frombuffer(OUT_FITS_BIN.read_bytes(), dtype="<f8", offset=64).reshape(-1, 24)
    empirical = analyze_empirical_fits(fits_arr, meta, price_data, hdr)

    receipt = {
        "schema_version": 1,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": {
            "cpu": cpu_brand(),
            "arch": platform.machine(),
            "os": f"{platform.system()} {platform.release()}",
            "python": platform.python_version(),
        },
        "workload": {
            "input_file": "data/arps_input.bin",
            "input_sha256": sha256_file(DATA_IN),
            "n_wells": hdr["n_wells"],
            "total_obs": hdr["total_obs"],
            "solves_per_well": 5,
            "total_nlls_fits": hdr["n_wells"] * 5,
            "d_min_yr": hdr["d_min"],
            "horizon_yr": hdr["horizon_yr"],
            "b_max": hdr["b_max"],
            "max_iter": hdr["max_iter"],
            "tol": hdr["tol"],
        },
        "verification": {
            **gate1,
            **gate2,
            **gate3,
            **gate4,
        },
        "benchmarks": {
            "arm64_raw": s_arm,
            "neon_c": s_simd,
            "scalar_c": s_scal,
            "scipy_trf": {
                "reps": 1,
                "compute_ms_median": round(scipy_ms, 2),
                "wells_per_sec": round(hdr["n_wells"] / (scipy_ms / 1e3), 1),
                "fits_per_sec": round((hdr["n_wells"] * 5) / (scipy_ms / 1e3), 1),
            },
            "speedups": {
                "arm64_vs_neon_c": round(s_simd["compute_ms_median"] / s_arm["compute_ms_median"], 3),
                "arm64_vs_scalar_c": round(s_scal["compute_ms_median"] / s_arm["compute_ms_median"], 2),
                "arm64_vs_scipy_trf": round(scipy_ms / s_arm["compute_ms_median"], 1),
                "neon_c_vs_scalar_c": round(s_scal["compute_ms_median"] / s_simd["compute_ms_median"], 2),
            },
        },
        "empirical_analytics": empirical,
    }

    OUT_JSON.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote benchmark receipt -> {OUT_JSON}")
    print(
        f"Summary: ARM64={s_arm['compute_ms_median']:.3f} ms | NEON-C={s_simd['compute_ms_median']:.3f} ms "
        f"| Scalar-C={s_scal['compute_ms_median']:.3f} ms | SciPy={scipy_ms:.1f} ms"
    )
    print(
        f"Speedups: {receipt['benchmarks']['speedups']['arm64_vs_neon_c']}x vs NEON-C | "
        f"{receipt['benchmarks']['speedups']['arm64_vs_scalar_c']}x vs Scalar-C | "
        f"{receipt['benchmarks']['speedups']['arm64_vs_scipy_trf']}x vs SciPy TRF"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
