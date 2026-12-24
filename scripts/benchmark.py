#!/usr/bin/env python3
"""Interleaved multi-rep benchmark harness + empirical petroleum-economics analytics
for deluair/arps-silicon. Writes complete receipt to data/benchmark_results.json.
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from scipy.stats import norm, pearsonr, spearmanr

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


def newey_west_ols(x: np.ndarray, y: np.ndarray, max_lag: int = 4) -> dict:
    """Simple OLS y = a + b*x with Newey-West (1987) Bartlett-kernel HAC SEs."""
    n = len(x)
    X = np.column_stack((np.ones(n), x))
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    u = y - X @ beta
    # Meat matrix S = sum_{l=-L}^L w_l * Gamma_l
    Xu = X * u[:, None]
    S = Xu.T @ Xu
    for lag in range(1, max_lag + 1):
        w = 1.0 - lag / (max_lag + 1.0)
        G = Xu[lag:].T @ Xu[:-lag]
        S = S + w * (G + G.T)
    V = XtX_inv @ S @ XtX_inv
    # Finite-sample degrees-of-freedom adjustment n / (n - 2)
    V *= n / (n - 2)
    se_b = float(math.sqrt(V[1, 1]))
    t_b = float(beta[1] / se_b) if se_b > 0 else 0.0
    p_b = float(2.0 * norm.sf(abs(t_b)))
    return {
        "n_obs": n,
        "max_lag": max_lag,
        "slope": round(float(beta[1]), 6),
        "hac_se": round(se_b, 6),
        "hac_t": round(t_b, 4),
        "hac_p": round(p_b, 4),
    }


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
    except (OSError, subprocess.SubprocessError):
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
    eur30_bcf = fits_arr[:, 5] / 1e6     # MCF -> BCF (full-uptime 365.25 d/yr idealized)
    eurinf_bcf = fits_arr[:, 6] / 1e6    # MCF -> BCF
    t_sw = fits_arr[:, 7]
    exp_eur30_bcf = fits_arr[:, 15] / 1e6
    harm_eur30_bcf = fits_arr[:, 19] / 1e6
    conv = fits_arr[:, 21] == 1.0
    unconv = ~conv
    ms_imp = fits_arr[:, 22] == 1.0

    uptime_obs = np.array([w["uptime_ratio_observed"] for w in wells_meta], dtype=np.float64)
    uptime_span = np.array([w["uptime_ratio_span"] for w in wells_meta], dtype=np.float64)
    cum_post_peak_bcf = np.array([w["cum_post_peak_mcf"] / 1e6 for w in wells_meta], dtype=np.float64)

    eur30_up_obs_bcf = eur30_bcf * uptime_obs
    eur30_up_span_bcf = eur30_bcf * uptime_span

    # Compare 30-yr EUR WITH D_min=6%/yr guard vs UNGUARDED pure hyperbolic (d_min=0)
    unguarded_eur30_bcf = np.array([
        compute_eur_py(float(qi[i]), float(Di[i]), float(b[i]), 0.0, hdr["horizon_yr"], 365.25)[0] / 1e6
        for i in range(n)
    ])
    guard_delta_conv = unguarded_eur30_bcf[conv] - eur30_bcf[conv]
    guard_pct_reduction_conv = 100.0 * float(np.sum(guard_delta_conv)) / float(np.sum(unguarded_eur30_bcf[conv]))

    # Pick a clean illustrative primary-gas converged well with high R^2, b > 1.0, and switch within 30 yr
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
        m_conv = mask & conv
        cnt_all = int(np.sum(mask))
        cnt_conv = int(np.sum(m_conv))
        return {
            "count_total": cnt_all,
            "count_converged": cnt_conv,
            "median_qi_mcfd": round(float(np.median(qi[m_conv])), 2),
            "median_Di_yr": round(float(np.median(Di[m_conv])), 4),
            "median_b": round(float(np.median(b[m_conv])), 4),
            "p25_b": round(float(np.percentile(b[m_conv], 25)), 4),
            "p75_b": round(float(np.percentile(b[m_conv], 75)), 4),
            "share_b_ge_1_pct": round(100.0 * float(np.mean(b[m_conv] >= 1.0)), 2),
            "median_r2": round(float(np.median(r2[m_conv])), 4),
            "median_eur30_bcf_full_uptime": round(float(np.median(eur30_bcf[m_conv])), 4),
            "total_eur30_tcf_converged_full_uptime": round(float(np.sum(eur30_bcf[m_conv])) / 1e3, 4),
            "total_eur30_tcf_converged_uptime_obs": round(float(np.sum(eur30_up_obs_bcf[m_conv])) / 1e3, 4),
            "total_eur30_tcf_converged_uptime_span": round(float(np.sum(eur30_up_span_bcf[m_conv])) / 1e3, 4),
        }

    is_G = np.array([w["product_code"] == "G" for w in wells_meta])
    is_O = np.array([w["product_code"] == "O" for w in wells_meta])
    is_dw = np.array([w["water_class"] == "deepwater" for w in wells_meta])
    is_sh = np.array([w["water_class"] == "shelf" for w in wells_meta])

    # Price-responsiveness descriptive diagnostics (2016-2025):
    # Levels are strongly autocorrelated -> report lag-1 ACFs + first-differenced Newey-West HAC regressions!
    months = [m for m in price_data["months"] if m.get("henry_hub_usd_mmbtu") is not None]
    hh = np.array([m["henry_hub_usd_mmbtu"] for m in months], dtype=np.float64)
    gas_bcf = np.array([m["gas_bcf"] for m in months], dtype=np.float64)
    shutin_g = np.array([m["shutin_primary_gas_completions"] for m in months], dtype=np.float64)

    acf1_hh = float(pearsonr(hh[:-1], hh[1:])[0])
    acf1_gas = float(pearsonr(gas_bcf[:-1], gas_bcf[1:])[0])
    acf1_shutin = float(pearsonr(shutin_g[:-1], shutin_g[1:])[0])

    d_hh = np.diff(hh)
    d_gas = np.diff(gas_bcf)
    d_shutin = np.diff(shutin_g)
    d_log_hh = np.diff(np.log(hh))
    d_log_gas = np.diff(np.log(gas_bcf))

    r_lvl_gas = float(pearsonr(hh, gas_bcf)[0])
    rho_lvl_shutin = float(spearmanr(hh, shutin_g)[0])
    r_diff_gas = float(pearsonr(d_hh, d_gas)[0])
    rho_diff_shutin = float(spearmanr(d_hh, d_shutin)[0])

    nw_dgas_dhh = newey_west_ols(d_hh, d_gas, max_lag=4)
    nw_dloggas_dloghh = newey_west_ols(d_log_hh, d_log_gas, max_lag=4)
    nw_dshutin_dhh = newey_west_ols(d_hh, d_shutin, max_lag=4)

    sw_active_conv = conv & (t_sw > 0.0) & (t_sw < hdr["horizon_yr"])

    tot_conv_full = float(np.sum(eur30_bcf[conv])) / 1e3
    tot_unconv_full = float(np.sum(eur30_bcf[unconv])) / 1e3
    tot_conv_up_obs = float(np.sum(eur30_up_obs_bcf[conv])) / 1e3
    tot_conv_up_span = float(np.sum(eur30_up_span_bcf[conv])) / 1e3
    tot_all_up_obs = float(np.sum(eur30_up_obs_bcf)) / 1e3
    tot_all_up_span = float(np.sum(eur30_up_span_bcf)) / 1e3

    b_conv = b[conv]
    exact_b_zero = b_conv <= 1e-12
    exact_b_two = b_conv >= (hdr["b_max"] - 1e-12)
    near_b_zero = b_conv <= 0.01
    near_b_two = b_conv >= (hdr["b_max"] - 0.01)
    interior_b = (~near_b_zero) & (~near_b_two)

    return {
        "n_well_completions": n,
        "n_distinct_api_wells": meta["distinct_api_wells"],
        "n_distinct_leases": meta["distinct_leases"],
        "total_post_peak_obs": meta["total_post_peak_obs"],
        "total_span_months": meta["total_span_months"],
        "observed_month_coverage_pct": meta["observed_month_coverage_pct"],
        "converged_count": int(np.sum(conv)),
        "converged_pct": round(100.0 * float(np.mean(conv)), 2),
        "unconverged_count": int(np.sum(unconv)),
        "multistart_improved_count_all": int(np.sum(ms_imp)),
        "multistart_improved_count_converged": int(np.sum(ms_imp & conv)),
        "multistart_improved_pct_converged": round(100.0 * float(np.sum(ms_imp & conv)) / int(np.sum(conv)), 2),
        "wells_eur_inf_below_cum_post_peak_converged": int(np.sum(conv & (eurinf_bcf < cum_post_peak_bcf))),
        "uptime_diagnostics": meta["uptime_diagnostics"],
        "left_censoring_and_spike_diagnostics": meta["left_censoring_and_spike_diagnostics"],
        "b_factor_distribution": {
            "cohort": "converged_only",
            "median": round(float(np.median(b_conv)), 4),
            "mean": round(float(np.mean(b_conv)), 4),
            "p10": round(float(np.percentile(b_conv, 10)), 4),
            "p25": round(float(np.percentile(b_conv, 25)), 4),
            "p75": round(float(np.percentile(b_conv, 75)), 4),
            "p90": round(float(np.percentile(b_conv, 90)), 4),
            "exact_lower_bound_b_eq_0_count": int(np.sum(exact_b_zero)),
            "exact_lower_bound_b_eq_0_pct": round(100.0 * float(np.mean(exact_b_zero)), 2),
            "share_exp_bound_b_le_0_01_pct": round(100.0 * float(np.mean(near_b_zero)), 2),
            "share_mid_hyp_0_01_to_1_pct": round(100.0 * float(np.mean((b_conv > 0.01) & (b_conv < 1.0))), 2),
            "share_b_ge_1_pct": round(100.0 * float(np.mean(b_conv >= 1.0)), 2),
            "count_b_ge_1_converged": int(np.sum(b_conv >= 1.0)),
            "exact_upper_bound_b_eq_2_count": int(np.sum(exact_b_two)),
            "exact_upper_bound_b_eq_2_pct": round(100.0 * float(np.mean(exact_b_two)), 2),
            "share_upper_bound_b_ge_1_99_pct": round(100.0 * float(np.mean(near_b_two)), 2),
            "share_interior_valid_3x3_se_pct": round(100.0 * float(np.mean(interior_b)), 2),
        },
        "decline_rate_Di_yr": {
            "cohort": "converged_only",
            "median": round(float(np.median(Di[conv])), 4),
            "p25": round(float(np.percentile(Di[conv], 25)), 4),
            "p75": round(float(np.percentile(Di[conv], 75)), 4),
        },
        "initial_rate_qi_mcfd": {
            "cohort": "converged_only",
            "median": round(float(np.median(qi[conv])), 2),
            "p25": round(float(np.percentile(qi[conv], 25)), 2),
            "p75": round(float(np.percentile(qi[conv], 75)), 2),
        },
        "goodness_of_fit": {
            "cohort": "converged_only",
            "median_r2": round(float(np.median(r2[conv])), 4),
            "p75_r2": round(float(np.percentile(r2[conv], 75)), 4),
            "median_rmse_mcfd": round(float(np.median(rmse[conv])), 2),
        },
        "eur_30yr_modified_hyperbolic": {
            "d_min_yr": hdr["d_min"],
            "horizon_yr": hdr["horizon_yr"],
            "median_eur30_bcf_converged_full_uptime": round(float(np.median(eur30_bcf[conv])), 4),
            "p10_eur30_bcf_converged_full_uptime": round(float(np.percentile(eur30_bcf[conv], 10)), 4),
            "p90_eur30_bcf_converged_full_uptime": round(float(np.percentile(eur30_bcf[conv], 90)), 4),
            "total_portfolio_eur30_tcf_converged": round(tot_conv_full, 4),
            "total_portfolio_eur30_tcf_unconverged": round(tot_unconv_full, 4),
            "total_portfolio_eur30_tcf_all": round(tot_conv_full + tot_unconv_full, 4),
            "total_portfolio_eur30_tcf_uptime_adjusted_observed": round(tot_conv_up_obs, 4),
            "total_portfolio_eur30_tcf_uptime_adjusted_full_span": round(tot_conv_up_span, 4),
            "total_portfolio_eur30_tcf_all_uptime_obs": round(tot_all_up_obs, 4),
            "total_portfolio_eur30_tcf_all_uptime_span": round(tot_all_up_span, 4),
            "uptime_obs_eur30_reduction_pct": round(100.0 * (1.0 - tot_conv_up_obs / tot_conv_full), 2),
            "uptime_full_span_eur30_reduction_pct": round(100.0 * (1.0 - tot_conv_up_span / tot_conv_full), 2),
            "total_portfolio_eur_inf_tcf_converged": round(float(np.sum(eurinf_bcf[conv])) / 1e3, 4),
            "total_portfolio_eur_inf_tcf_unconverged": round(float(np.sum(eurinf_bcf[unconv])) / 1e3, 4),
            "total_exp_b0_eur30_tcf_converged": round(float(np.sum(exp_eur30_bcf[conv])) / 1e3, 4),
            "total_harm_b1_eur30_tcf_converged": round(float(np.sum(harm_eur30_bcf[conv])) / 1e3, 4),
            "total_unguarded_hyp_eur30_tcf_converged": round(float(np.sum(unguarded_eur30_bcf[conv])) / 1e3, 4),
            "d_min_guard_30yr_reduction_pct": round(guard_pct_reduction_conv, 2),
            "wells_switching_within_30yr_converged": int(np.sum(sw_active_conv)),
            "median_switch_yr_among_switched": round(float(np.median(t_sw[sw_active_conv])), 2) if np.any(sw_active_conv) else 0.0,
        },
        "by_subgroup": {
            "primary_gas_G": group_stats(is_G),
            "associated_gas_O": group_stats(is_O),
            "deepwater_area_proxy": group_stats(is_dw),
            "shelf_area_proxy": group_stats(is_sh),
        },
        "henry_hub_price_response": {
            "method": "Descriptive time-series diagnostics: lag-1 ACFs + first-differenced OLS with Newey-West (1987) Bartlett HAC SEs (lag=4); lease-level FIRST_PROD_DATE omitted",
            "months_aligned": len(months),
            "period": f"{months[0]['ym']}..{months[-1]['ym']}",
            "latest_fred_mhhngsp_ym": price_data["latest_fred_mhhngsp_ym"],
            "latest_fred_mhhngsp_usd_mmbtu": price_data["latest_fred_mhhngsp_val"],
            "henry_hub_mean_2016_2025": round(float(np.mean(hh)), 2),
            "henry_hub_min_2016_2025": round(float(np.min(hh)), 2),
            "henry_hub_max_2016_2025": round(float(np.max(hh)), 2),
            "lag1_autocorr_hh": round(acf1_hh, 4),
            "lag1_autocorr_ocs_gas_bcf": round(acf1_gas, 4),
            "lag1_autocorr_shutin_primary_gas": round(acf1_shutin, 4),
            "descriptive_level_pearson_r_hh_vs_ocs_gas": round(r_lvl_gas, 4),
            "descriptive_level_spearman_rho_hh_vs_shutin": round(rho_lvl_shutin, 4),
            "first_diff_pearson_r_dhh_vs_dgas": round(r_diff_gas, 4),
            "first_diff_spearman_rho_dhh_vs_dshutin": round(rho_diff_shutin, 4),
            "hac_ols_dgas_on_dhh": nw_dgas_dhh,
            "hac_ols_dloggas_on_dloghh": nw_dloggas_dloghh,
            "hac_ols_dshutin_on_dhh": nw_dshutin_dhh,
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
            "exp_eur30_bcf": round(float(fits_arr[showcase_idx, 15] / 1e6), 4),
            "harm_qi": round(float(fits_arr[showcase_idx, 16]), 3),
            "harm_Di": round(float(fits_arr[showcase_idx, 17]), 4),
            "harm_eur30_bcf": round(float(fits_arr[showcase_idx, 19] / 1e6), 4),
        },
    }


def main() -> int:
    # 1. Run hardened verification & ULP receipts directly on shipped binaries
    gate1 = test_binary_hardened_gates()
    gate2 = test_shipped_binary_ulp()
    gate3 = test_class_a_exact_jacobian_and_eur()
    gate4 = test_class_b_nlls_vs_scipy_and_c()

    # 2. Interleaved multi-rep benchmark across ARM64, fair -O3 -mcpu=native NEON-C & Scalar-C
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

    # 3. Full cohort independent SciPy TRF benchmark (1 full measured rep, zero extrapolation!)
    hdr, _ = read_arps_input(DATA_IN)
    print(f"Running full {hdr['n_wells']:,}-well SciPy TRF baseline benchmark (1 rep)...")
    _, scipy_ms = run_scipy_batch(DATA_IN, limit=None)
    print(f"SciPy TRF full {hdr['n_wells']:,} wells: {scipy_ms:.2f} ms")

    def summarize(recs: list[dict], bp: Path, build_flags: str) -> dict:
        cms = [r["compute_ms"] for r in recs]
        wms = [r["wall_ms"] for r in recs]
        med_c = statistics.median(cms)
        return {
            "binary": str(bp.relative_to(ROOT)),
            "build_flags": build_flags,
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

    s_arm = summarize(runs["arm64_raw"], BIN_ARM64, "Python raw AArch64+NEON Mach-O emitter (0 imported symbols)")
    s_simd = summarize(runs["neon_c"], BIN_SIMD, "clang -O3 -mcpu=native -Wall -Wextra")
    s_scal = summarize(runs["scalar_c"], BIN_SCALAR, "clang -O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize -Wall -Wextra")

    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    price_data = json.loads(PRICE_PATH.read_text(encoding="utf-8"))
    fits_arr = np.frombuffer(OUT_FITS_BIN.read_bytes(), dtype="<f8", offset=64).reshape(-1, 24)
    empirical = analyze_empirical_fits(fits_arr, meta, price_data, hdr)

    receipt = {
        "schema_version": 2,
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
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
