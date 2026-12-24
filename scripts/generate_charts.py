#!/usr/bin/env python3
"""Generate publication-grade dark-mode benchmark & empirical well-decline charts
(assets/arps_benchmark.png) and clean dark-mode banner (assets/header.jpg) directly
from data/benchmark_results.json (zero hardcoded numbers, zero premature badges).
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-arps-silicon")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "baselines" / "python"))

from arps_oracle import arps_eval_np, read_arps_input

BENCH_JSON = ROOT / "data" / "benchmark_results.json"
FITS_BIN = ROOT / "data" / "arps_fits_arm64.bin"
DATA_IN = ROOT / "data" / "arps_input.bin"
PRICE_JSON = ROOT / "data" / "price_response_series.json"
OUT_BENCH_PNG = ROOT / "assets" / "arps_benchmark.png"
OUT_HEADER_JPG = ROOT / "assets" / "header.jpg"

BG = "#0D1117"
PANEL = "#161B22"
GRID = "#262C36"
TEXT = "#E6EDF3"
MUTED = "#8B949E"
CYAN = "#58A6FF"
EMERALD = "#3FB950"
AMBER = "#D29922"
CORAL = "#F85149"
VIOLET = "#BC8CFF"


def eval_mod_hyp_curve(t_grid: np.ndarray, qi: float, Di: float, b: float, d_min: float) -> tuple[np.ndarray, float]:
    """Evaluate C^1 Modified-Hyperbolic curve with terminal D_min exponential switch."""
    q_hyp, _, _, _ = arps_eval_np(t_grid, qi, Di, b)
    if b <= 1e-15 or d_min <= 0.0:
        if b <= 1e-15 and d_min > Di:
            return qi * np.exp(-d_min * t_grid), 0.0
        return q_hyp, 0.0
    if Di <= d_min:
        return qi * np.exp(-d_min * t_grid), 0.0
    t_s = (Di - d_min) / (b * Di * d_min)
    q_s = float(arps_eval_np(np.array([t_s]), qi, Di, b)[0][0])
    q_mod = np.where(t_grid <= t_s, q_hyp, q_s * np.exp(-d_min * np.maximum(0.0, t_grid - t_s)))
    return q_mod, t_s


def make_benchmark_chart(bench: dict) -> None:
    b = bench["benchmarks"]
    emp = bench["empirical_analytics"]
    wk = bench["workload"]
    fits_arr = np.frombuffer(FITS_BIN.read_bytes(), dtype="<f8", offset=64).reshape(-1, 24)
    _, wells = read_arps_input(DATA_IN)
    price_data = json.loads(PRICE_JSON.read_text(encoding="utf-8"))

    plt.rcParams.update({
        "figure.facecolor": BG,
        "axes.facecolor": PANEL,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT,
        "text.color": TEXT,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "grid.color": GRID,
        "font.family": "DejaVu Sans",
    })

    fig, axes = plt.subplots(2, 2, figsize=(15.2, 9.4), dpi=240)
    fig.subplots_adjust(left=0.125, right=0.955, top=0.89, bottom=0.08, wspace=0.27, hspace=0.36)

    cpu = bench["environment"]["cpu"]
    fig.suptitle(
        f"arps-silicon — Batched Arps (1945) Decline Curve Analysis on {cpu}",
        fontsize=15.5,
        fontweight="bold",
        color=TEXT,
        y=0.965,
    )
    fig.text(
        0.5,
        0.927,
        f"{wk['n_wells']:,} real BSEE OCS gas well-completions (2016–2025) · {wk['total_obs']:,} post-peak months · "
        f"{wk['total_nlls_fits']:,} NLLS fits ({emp['converged_count']:,} converged, {emp['converged_pct']:.2f}%) · D_min = {wk['d_min_yr']*100:.0f}%/yr guard",
        ha="center",
        fontsize=9.8,
        color=MUTED,
    )

    # --- Panel A: Compute Latency & Speedup (Log Scale, exact rep labels, zero text overflow) ---
    ax = axes[0, 0]
    labels = [
        f"ARM64+NEON\n(raw {bench['verification']['binary_bytes']//1024} KB, 9 reps)",
        "NEON-C (-O3\n-mcpu=native, 9 reps)",
        "Scalar-C (-mcpu=native\nno-vec, 9 reps)",
        "SciPy TRF\n(least_squares, 1 rep)",
    ]
    vals = [
        b["arm64_raw"]["compute_ms_median"],
        b["neon_c"]["compute_ms_median"],
        b["scalar_c"]["compute_ms_median"],
        b["scipy_trf"]["compute_ms_median"],
    ]
    colors = [EMERALD, CYAN, AMBER, CORAL]
    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, vals, color=colors, height=0.56, edgecolor="none", zorder=3)
    ax.set_xscale("log")
    ax.invert_yaxis()
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.8, color=TEXT)
    ax.set_xlabel("Median Compute Latency (ms, log scale — lower is better)", fontsize=9.2)
    ax.set_title("A. Fair Compute Latency (9 Native Reps vs 1 SciPy Rep, CNTFRQ_EL0)", fontsize=10.4, fontweight="bold", pad=10, loc="left")
    ax.grid(True, axis="x", linestyle="--", alpha=0.5, zorder=0)
    ax.set_xlim(min(vals) * 0.45, max(vals) * 18.0)

    sp = b["speedups"]
    annots = [
        f"{vals[0]:.1f} ms  (1.00×)",
        f"{vals[1]:.1f} ms  ({sp['arm64_vs_neon_c']:.2f}× slower)",
        f"{vals[2]:.1f} ms  ({sp['arm64_vs_scalar_c']:.2f}× slower)",
        f"{vals[3]/1e3:.2f} s  ({sp['arm64_vs_scipy_trf']:.0f}× slower)",
    ]
    for bar, txt in zip(bars, annots):
        ax.text(
            bar.get_width() * 1.14,
            bar.get_y() + bar.get_height() / 2,
            txt,
            va="center",
            fontsize=8.6,
            color=TEXT,
            fontweight="bold",
        )

    # --- Panel B: Converged BSEE b-Factor Distribution & Infinite-EUR Hazard Zone ---
    ax = axes[0, 1]
    conv_mask = fits_arr[:, 21] == 1.0
    b_vals = fits_arr[conv_mask, 2]
    bins = np.linspace(0.0, 2.0, 41)
    ax.hist(b_vals[b_vals < 1.0], bins=bins, color=CYAN, alpha=0.85, label="b < 1.0 (finite pure EUR)", zorder=3)
    ax.hist(b_vals[b_vals >= 1.0], bins=bins, color=CORAL, alpha=0.82, label="b ≥ 1.0 (infinite pure EUR → D_min guard)", zorder=3)
    ax.axvline(1.0, color=TEXT, linestyle="--", linewidth=1.3, zorder=4)
    bf = emp["b_factor_distribution"]
    med_b = bf["median"]
    ax.axvline(med_b, color=EMERALD, linestyle=":", linewidth=1.6, zorder=4)
    ax.text(
        1.03,
        ax.get_ylim()[1] * 0.65,
        f"Converged n = {emp['converged_count']:,}\n"
        f"b ≥ 1.0: {bf['count_b_ge_1_converged']:,} ({bf['share_b_ge_1_pct']:.1f}%)\n"
        f"Exact b = 2: {bf['exact_upper_bound_b_eq_2_pct']:.2f}%\n"
        f"Median b = {med_b:.2f}",
        fontsize=8.3,
        color=TEXT,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": BG, "edgecolor": CORAL, "alpha": 0.9},
    )
    ax.set_xlabel("Fitted Arps Hyperbolic Exponent (b ∈ [0, 2], converged fits)", fontsize=9.2)
    ax.set_ylabel("Well-Completions (count)", fontsize=9.2)
    ax.set_title("B. Empirical b-Factor Distribution & D_min Guard Zone", fontsize=10.6, fontweight="bold", pad=10, loc="left")
    ax.grid(True, axis="y", linestyle="--", alpha=0.5, zorder=0)
    ax.legend(fontsize=8.0, facecolor=BG, edgecolor=GRID, loc="upper center")

    # --- Panel C: Real Showcase Well Decline Fit (Guarded Mod-Hyp vs Exp vs Guarded Harm) ---
    ax = axes[1, 0]
    sw = emp["showcase_well"]
    wid = sw["well_id"]
    t_obs = wells[wid]["t"]
    q_obs = wells[wid]["q"]
    t_grid = np.linspace(0.0, 25.0, 300)

    d_min = wk["d_min_yr"]
    q_hyp_all, _, _, _ = arps_eval_np(t_grid, sw["qi"], sw["Di"], sw["b"])
    q_mod, ts = eval_mod_hyp_curve(t_grid, sw["qi"], sw["Di"], sw["b"], d_min)
    q_exp, _ = eval_mod_hyp_curve(t_grid, sw["exp_qi"], sw["exp_Di"], 0.0, d_min)
    # Guarded Harmonic (b=1 with D_min switch) so plotted curve matches guarded harm_eur30_bcf!
    q_harm_guarded, _ = eval_mod_hyp_curve(t_grid, sw["harm_qi"], sw["harm_Di"], 1.0, d_min)

    ax.scatter(t_obs, q_obs, s=16, color=TEXT, alpha=0.65, label=f"Observed BSEE ({sw['n_obs']} mo)", zorder=4)
    ax.plot(t_grid, q_mod, color=EMERALD, linewidth=2.2, label=f"Mod-Hyp (b={sw['b']:.2f}, EUR₃₀={sw['eur30_bcf']:.2f} BCF)", zorder=5)
    ax.plot(t_grid, q_hyp_all, color=CORAL, linewidth=1.2, linestyle="--", alpha=0.8, label="Unguarded Hyp (divergent tail)", zorder=3)
    ax.plot(t_grid, q_exp, color=AMBER, linewidth=1.4, linestyle=":", label=f"Exp b=0 (EUR₃₀={sw['exp_eur30_bcf']:.2f} BCF)", zorder=3)
    ax.plot(t_grid, q_harm_guarded, color=VIOLET, linewidth=1.2, linestyle="-.", alpha=0.85, label=f"Mod-Harm b=1 (guarded, EUR₃₀={sw['harm_eur30_bcf']:.2f} BCF)", zorder=3)
    if 0.0 < ts < 25.0:
        ax.axvline(ts, color=CYAN, linestyle="--", linewidth=1.1, alpha=0.9)
        ax.text(
            ts + 0.45,
            max(q_obs) * 0.06,
            f"D_min switch\nt_s = {ts:.1f} yr",
            fontsize=8.2,
            color=CYAN,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": BG, "edgecolor": CYAN, "alpha": 0.85},
        )

    ax.set_yscale("log")
    ax.set_xlim(-0.3, 25.0)
    ax.set_ylim(max(1.0, min(q_obs) * 0.25), max(q_obs) * 1.45)
    ax.set_xlabel("Elapsed Time Since Peak Rate (years)", fontsize=9.2)
    ax.set_ylabel("Producing-Day Gas Rate (MCF/day, log)", fontsize=9.2)
    area_clean = " ".join(sw["area_block"].split())
    ax.set_title(
        f"C. Real Well Fit: API {sw['api']} ({area_clean}, R²={sw['r2']:.3f})",
        fontsize=10.6,
        fontweight="bold",
        pad=10,
        loc="left",
    )
    ax.grid(True, linestyle="--", alpha=0.4, zorder=0)
    ax.legend(fontsize=7.3, facecolor=BG, edgecolor=GRID, loc="upper right")

    # --- Panel D: OCS Monthly Gas Output vs FRED Henry Hub (MHHNGSP, 2016–2025) ---
    ax = axes[1, 1]
    months = [m for m in price_data["months"] if m.get("henry_hub_usd_mmbtu") is not None]
    x_yr = np.array([int(m["ym"][:4]) + (int(m["ym"][4:6]) - 1) / 12.0 for m in months])
    gas_bcf = np.array([m["gas_bcf"] for m in months])
    hh = np.array([m["henry_hub_usd_mmbtu"] for m in months])
    ax.plot(x_yr, gas_bcf, color=CYAN, linewidth=2.0, label="BSEE OCS Gas Output (BCF/mo)")
    ax.set_xlabel("Calendar Year (2016–2025)", fontsize=9.2)
    ax.set_ylabel("BSEE OCS Monthly Gas (BCF)", fontsize=9.2, color=CYAN)
    ax.tick_params(axis="y", labelcolor=CYAN)
    ax.grid(True, linestyle="--", alpha=0.45)

    ax2 = ax.twinx()
    ax2.plot(x_yr, hh, color=AMBER, linewidth=1.7, alpha=0.92, label="FRED MHHNGSP Henry Hub ($/MMBtu)")
    ax2.set_ylabel("Henry Hub Spot Price ($/MMBtu)", fontsize=9.2, color=AMBER)
    ax2.tick_params(axis="y", labelcolor=AMBER)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color(AMBER)
    ax2.spines["left"].set_color(CYAN)

    hh_st = emp["henry_hub_price_response"]
    ax.set_title(
        f"D. OCS Gas vs Henry Hub (Δr={hh_st['first_diff_pearson_r_dhh_vs_dgas']:+.2f}, NW-HAC p={hh_st['hac_ols_dgas_on_dhh']['hac_p']:.2f})",
        fontsize=10.3,
        fontweight="bold",
        pad=10,
        loc="left",
    )
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8.0, facecolor=BG, edgecolor=GRID, loc="upper right")

    OUT_BENCH_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_BENCH_PNG, dpi=240, facecolor=BG)
    plt.close(fig)
    print(f"Wrote chart -> {OUT_BENCH_PNG}")


def make_header_banner(bench: dict) -> None:
    """Create a crisp dark-mode 1280x640 README header JPEG with factual live numbers."""
    w, h = 1280, 640
    img = Image.new("RGB", (w, h), (13, 17, 23))
    draw = ImageDraw.Draw(img)

    for x in range(0, w, 64):
        draw.line([(x, 0), (x, h)], fill=(22, 29, 38), width=1)
    for y in range(0, h, 64):
        draw.line([(0, y), (w, y)], fill=(22, 29, 38), width=1)

    for b_val, col in [(0.0, (70, 52, 22)), (0.6, (26, 72, 110)), (1.4, (28, 92, 54))]:
        pts = []
        for px in range(520, 1240, 6):
            t = (px - 520) / 140.0
            rate = math.exp(-0.55 * t) if b_val == 0.0 else (1.0 + b_val * 0.75 * t) ** (-1.0 / b_val)
            py = int(535 - 390 * rate)
            pts.append((px, py))
        draw.line(pts, fill=col, width=3)

    draw.rectangle([(0, 0), (w, 6)], fill=(63, 185, 80))

    def load_font(size: int, mono: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        candidates = (
            ["/System/Library/Fonts/SFNSMono.ttf", "/System/Library/Fonts/Menlo.ttc"]
            if mono
            else ["/System/Library/Fonts/SFNS.ttf", "/System/Library/Fonts/HelveticaNeue.ttc", "/Library/Fonts/Arial.ttf"]
        )
        for p in candidates:
            if Path(p).exists():
                try:
                    return ImageFont.truetype(p, size)
                except OSError:
                    continue
        return ImageFont.load_default()

    f_title = load_font(74)
    f_sub = load_font(28)
    f_eq = load_font(26, mono=True)
    f_stat = load_font(30, mono=True)
    f_lbl = load_font(15)

    draw.text((76, 86), "arps-silicon", font=f_title, fill=(230, 237, 243))
    draw.text((78, 178), "Raw Apple Silicon AArch64+NEON Oil & Gas Decline Curve Analysis", font=f_sub, fill=(139, 148, 158))
    draw.text((78, 232), "q(t) = q_i / (1 + b D_i t)^(1/b)   |   Modified-Hyperbolic D_min Guard", font=f_eq, fill=(88, 166, 255))

    # 4 factual live metric cards (strictly from data/benchmark_results.json, including NEON-C ratio!)
    b = bench["benchmarks"]
    v = bench["verification"]
    wk = bench["workload"]
    sp = b["speedups"]
    cards = [
        (f"{v['binary_bytes']:,} B", "Raw ARM64 Mach-O, 0 imports", (63, 185, 80)),
        (f"{b['arm64_raw']['compute_ms_median']:.1f} ms", f"{wk['total_nlls_fits']:,} NLLS fits / {wk['n_wells']:,} wells", (88, 166, 255)),
        (f"{sp['arm64_vs_neon_c']:.2f}x / {sp['arm64_vs_scipy_trf']:.0f}x", "vs NEON-C (-mcpu=native) / SciPy", (210, 153, 34)),
        (f"<= {max(v['exp_2d_max_ulp'], v['ln_2d_max_ulp'])} ULP", "NEON .2d exp_2d & ln_2d", (188, 140, 255)),
    ]
    cw, ch, gap = 266, 138, 22
    x0, y0 = 76, 368
    for i, (val_s, lbl_s, accent) in enumerate(cards):
        cx = x0 + i * (cw + gap)
        draw.rounded_rectangle([(cx, y0), (cx + cw, y0 + ch)], radius=12, fill=(22, 27, 34), outline=(48, 54, 61), width=2)
        draw.rectangle([(cx, y0 + 12), (cx + 5, y0 + ch - 12)], fill=accent)
        draw.text((cx + 20, y0 + 28), val_s, font=f_stat, fill=(230, 237, 243))
        draw.text((cx + 20, y0 + 84), lbl_s, font=f_lbl, fill=(139, 148, 158))

    draw.text(
        (78, 558),
        f"Primary-Source BSEE OGOR-A (2016-2025) + FRED Henry Hub (MHHNGSP)  ·  {bench['environment']['cpu']}  ·  Zero libc / libm calls",
        font=f_lbl,
        fill=(125, 133, 144),
    )

    OUT_HEADER_JPG.parent.mkdir(parents=True, exist_ok=True)
    img.save(OUT_HEADER_JPG, "JPEG", quality=94)
    print(f"Wrote banner -> {OUT_HEADER_JPG}")


def main() -> int:
    bench = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
    make_benchmark_chart(bench)
    make_header_banner(bench)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
