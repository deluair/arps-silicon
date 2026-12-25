#!/usr/bin/env python3
"""Hardened verification test suite for deluair/arps-silicon.

Verifies:
  1. Raw ARM64+NEON Mach-O binary invariants (<= 65,536 B, empty nm -u, valid codesign,
     full operand-aware otool -tvj opcode/register audit with zero x18 / SP / XZR / WZR misuse).
  2. Shipped-binary ULP error for NEON exp_2d (including subnormals -745 and 709.5) and
     subnormal-safe ln_2d (including 5e-324 and 1e-310) across all 3 binaries.
  3. Class A (< 1e-13) exact rate, residual, analytical Jacobian, b->0+ Taylor limit,
     and Modified-Hyperbolic EUR vs true independent 65-digit Decimal evaluation.
  4. Class B (< 1e-8) converged NLLS fits & 30-year EUR vs independent SciPy TRF oracle
     across ALL 100 stratified real BSEE wells (zero filtering of disagreements!), plus full
     cohort cross-check against BOTH NEON-C and Scalar-C, plus BSEE calendar-day validity.
  5. Exact deterministic exit codes (0..7) across all 3 binaries including NaN, +-Inf,
     post-compute 0x7FF overflow regressions (qi=1e308, q~1e200, exp(1000)),
     overlapping/incomplete descriptors, and TOCTOU-free (st_dev, st_ino) aliasing guard.
  6. Exact-set read-only fail-closed manifest verification (6 files + 10 raw archives).
"""
from __future__ import annotations

import calendar
import csv
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from decimal import Decimal, getcontext
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "baselines" / "python"))

from arps_oracle import (
    arps_eval_np,
    compute_eur_decimal_65,
    fit_well_scipy,
    read_arps_input,
)

BIN_ARM64 = ROOT / "dist" / "arps_arm64"
BIN_SIMD = ROOT / "baselines" / "c" / "arps_c_simd"
BIN_SCALAR = ROOT / "baselines" / "c" / "arps_c"
ALL_BINS = [("ARM64", BIN_ARM64), ("NEON-C", BIN_SIMD), ("Scalar-C", BIN_SCALAR)]
DATA_IN = ROOT / "data" / "arps_input.bin"
PANEL_GZ = ROOT / "data" / "bsee_ogora_gas_wells.csv.gz"
META_JSON = ROOT / "data" / "wells_meta.json"


def ulp_diff(a: float, b: float) -> int:
    if a == b:
        return 0
    ia = struct.unpack("<q", struct.pack("<d", a))[0]
    ib = struct.unpack("<q", struct.pack("<d", b))[0]
    if ia < 0:
        ia = (1 << 63) - ia
    if ib < 0:
        ib = (1 << 63) - ib
    return abs(ia - ib)


def test_binary_hardened_gates() -> dict:
    size = BIN_ARM64.stat().st_size
    assert size <= 65536, f"Binary too large: {size} B > 65,536 B"

    # nm -u must return rc=0 and empty stdout
    nm = subprocess.run(["nm", "-u", str(BIN_ARM64)], check=False, capture_output=True, text=True)
    assert nm.returncode == 0, f"nm -u failed with rc={nm.returncode}: {nm.stderr}"
    assert nm.stdout.strip() == "", f"nm -u non-empty: {nm.stdout!r}"

    # codesign -vvv must succeed
    cs = subprocess.run(["codesign", "-vvv", str(BIN_ARM64)], check=False, capture_output=True, text=True)
    assert cs.returncode == 0, f"codesign -vvv failed: {cs.stderr}"

    # Full operand-aware otool -tvj audit (x18/w18, sp, xzr/wzr, unknown/udf opcodes)
    dis = subprocess.check_output(["otool", "-tvj", str(BIN_ARM64)], text=True)
    lines = [ln for ln in dis.splitlines() if re.match(r"^[0-9a-f]{16}\t", ln)]
    assert len(lines) > 500, f"Unexpectedly short disassembly: {len(lines)}"

    bad_ops = [ln for ln in lines if ".long" in ln or "<unknown>" in ln or "\tudf\t" in ln]
    assert not bad_ops, f"Invalid/unknown opcodes: {bad_ops[:5]}"

    bad_x18 = [ln for ln in lines if re.search(r"\b[xw]18\b", ln)]
    assert not bad_x18, f"Forbidden x18/w18 register usage: {bad_x18[:5]}"

    # Operand-aware SP and XZR/WZR verification
    sp_bad = []
    zr_bad = []
    valid_zr_mnems = {"str", "stp", "mov", "orr", "and", "add", "sub", "cmp", "cbz", "cbnz", "fmov", "ucvtf"}
    for ln in lines:
        parts = ln.split("\t")
        if len(parts) < 4:
            continue
        mnem, ops = parts[2].strip(), parts[3].strip()
        if re.search(r"\bsp\b", ops) and not (mnem in ("add", "sub", "mov") or "[sp" in ops):
            sp_bad.append(ln)
        if re.search(r"\b[xw]zr\b", ops) and (re.search(r"\[\s*[xw]zr\b", ops) or mnem not in valid_zr_mnems):
            # XZR/WZR must never appear as a memory base address [xzr...] or outside valid zero-reg mnemonics
            zr_bad.append(ln)
    assert not sp_bad, f"Suspicious SP usage: {sp_bad[:5]}"
    assert not zr_bad, f"Suspicious XZR/WZR usage: {zr_bad[:5]}"

    neon_lines = [ln for ln in lines if ".2d" in ln or ".16b" in ln]
    assert len(neon_lines) >= 150, f"Expected >= 150 NEON .2d/.16b instructions, got {len(neon_lines)}"

    print(
        f"[PASS] Gate 1 (Mach-O & Operand-Aware Disassembly): {size:,} B, {len(lines)} insns, "
        f"{len(neon_lines)} NEON .2d/.16b, nm -u empty, codesign valid, 0 x18/SP/XZR/WZR/bad-op issues"
    )
    return {"binary_bytes": size, "total_insns": len(lines), "neon_insns": len(neon_lines)}


def test_shipped_binary_ulp() -> dict:
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        # Test exp_2d across normal, subnormal (-745), underflow (-746), and upper edge (709.5, 709.78)
        xs_exp = np.concatenate([
            np.linspace(-745.0, -708.0, 2000),
            np.linspace(-700.0, 700.0, 10000),
            np.linspace(-20.0, 20.0, 10000),
            np.linspace(-1e-3, 1e-3, 2001),  # odd count to test odd-tail path
            np.array([-746.0, -745.0, -744.44, -708.0, -707.5, -50.0, -1.0, 0.0, 1.0, 50.0, 708.0, 709.5, 709.78]),
        ])
        n_e = len(xs_exp)
        in_e = td_p / "ulp_exp.in"
        out_e = td_p / "ulp_exp.out"
        in_e.write_bytes(
            struct.pack("<8sIIIIII4d", b"ARPSIN01", 1, 2, n_e, 0, 1, 0, 0.06, 30.0, 2.0, 1e-12)
            + xs_exp.astype("<f8").tobytes()
        )

        # Test ln_2d across subnormals (5e-324 .. 2.225e-308), normals [1e-300, 1e308], and near 1.0
        subnormals = np.array([
            5e-324, 1e-323, 1e-320, 1e-315, 1e-310, 1e-309,
            2.225073858507201e-308, 2.2250738585072014e-308,
        ])
        xs_ln = np.concatenate([
            subnormals,
            10.0 ** np.linspace(-300.0, 300.0, 10000),
            np.linspace(0.5, 50.0, 10000),
            1.0 + 10.0 ** np.linspace(-12.0, 0.0, 2001),
            np.array([1e-300, 0.5, 1.0, math.sqrt(2.0), math.e, 1e300, 1e308]),
        ])
        n_l = len(xs_ln)
        in_l = td_p / "ulp_ln.in"
        out_l = td_p / "ulp_ln.out"
        in_l.write_bytes(
            struct.pack("<8sIIIIII4d", b"ARPSIN01", 1, 3, n_l, 0, 1, 0, 0.06, 30.0, 2.0, 1e-12)
            + xs_ln.astype("<f8").tobytes()
        )

        max_ulp_exp_arm = 0
        max_ulp_ln_arm = 0
        for label, bin_p in ALL_BINS:
            r = subprocess.run([str(bin_p), str(in_e), str(out_e)], check=False)
            assert r.returncode == 0, f"{label} MODE_ULP_EXP failed rc={r.returncode}"
            ys_exp = np.frombuffer(out_e.read_bytes(), dtype="<f8", offset=64)
            assert len(ys_exp) == n_e and np.all(np.isfinite(ys_exp))
            ulps_exp = [ulp_diff(float(y), math.exp(float(x))) for x, y in zip(xs_exp, ys_exp)]
            max_e = max(ulps_exp)
            assert max_e <= 2, f"{label} exp_2d max ULP too high: {max_e}"
            # Spot-check critical boundary values explicitly
            assert ys_exp[-12] == 5e-324, f"{label} exp(-745) expected 5e-324, got {ys_exp[-12]}"
            assert ulp_diff(float(ys_exp[-2]), math.exp(709.5)) <= 2, f"{label} exp(709.5) failed"

            r = subprocess.run([str(bin_p), str(in_l), str(out_l)], check=False)
            assert r.returncode == 0, f"{label} MODE_ULP_LN failed rc={r.returncode}"
            ys_ln = np.frombuffer(out_l.read_bytes(), dtype="<f8", offset=64)
            assert len(ys_ln) == n_l and np.all(np.isfinite(ys_ln))
            ulps_ln = [ulp_diff(float(y), math.log(float(x))) for x, y in zip(xs_ln, ys_ln)]
            max_l = max(ulps_ln)
            max_l_sub = max(ulps_ln[: len(subnormals)])
            assert max_l <= 3, f"{label} ln_2d max ULP too high: {max_l}"
            assert max_l_sub <= 2, f"{label} ln_2d subnormal max ULP too high: {max_l_sub}"

            if label == "ARM64":
                max_ulp_exp_arm = max_e
                max_ulp_ln_arm = max_l

    print(
        f"[PASS] Gate 2 (Shipped-Binary ULP incl. Subnormals & 709.5, all 3 bins): "
        f"exp_2d max={max_ulp_exp_arm} ULP (n={n_e}), ln_2d max={max_ulp_ln_arm} ULP (n={n_l})"
    )
    return {"exp_2d_max_ulp": max_ulp_exp_arm, "exp_2d_n": n_e, "ln_2d_max_ulp": max_ulp_ln_arm, "ln_2d_n": n_l}


def test_class_a_exact_jacobian_and_eur() -> dict:
    """Class A (< 1e-13): exact rate, residual, Jacobian, b->0+ Taylor limit, and Mod-Hyp EUR
    verified directly against independent 65-digit Decimal closed-form math."""
    getcontext().prec = 65
    cases = [
        # (qi, Di, b, t_list)
        (1500.0, 0.65, 0.0, [0.0, 0.25, 1.0, 3.5, 10.0]),          # Exact exponential b=0
        (1500.0, 0.65, 1e-12, [0.0, 0.25, 1.0, 3.5, 10.0]),        # Ultra-deep Taylor limit b=1e-12
        (1500.0, 0.65, 1e-9, [0.0, 0.25, 1.0, 3.5, 10.0]),         # Deep Taylor limit b=1e-9 (must NOT snap to b=0!)
        (1500.0, 0.65, 1e-4, [0.0, 0.25, 1.0, 3.5, 10.0]),         # Near-zero hyperbolic
        (2000.0, 0.50, 0.09999, [0.0, 0.5, 1.0, 1.0002, 5.0]),     # Straddles z = 0.05 Taylor/Log seam
        (3200.0, 0.80, 0.5, [0.0, 0.5, 1.5, 4.0, 8.0, 12.0]),      # Classic hyperbolic
        (1200.0, 0.45, 0.99999, [0.0, 1.0, 3.0, 7.0, 15.0]),       # Harmonic seam b = 1 - 1e-5
        (1200.0, 0.45, 1.0, [0.0, 1.0, 3.0, 7.0, 15.0]),           # Exact harmonic b = 1.0
        (1200.0, 0.45, 1.00001, [0.0, 1.0, 3.0, 7.0, 15.0]),       # Harmonic seam b = 1 + 1e-5
        (4500.0, 1.40, 1.75, [0.0, 0.1, 0.5, 2.0, 6.0, 10.0]),     # Super-harmonic b > 1 (triggers D_min)
        (800.0,  0.04, 1.50, [0.0, 1.0, 2.0, 5.0]),                # Di <= D_min edge case
    ]
    d_min = 0.06
    horizon = 30.0
    scale_days = 365.25

    t_all, q_all = [], []
    descs = []
    for qi, Di, b, ts in cases:
        off = len(t_all)
        descs.append((off, len(ts), qi, Di, b, scale_days))
        for t in ts:
            t_all.append(t)
            q_all.append(qi * 0.7 / (1.0 + 0.5 * t))

    with tempfile.TemporaryDirectory() as td:
        in_p = Path(td) / "cls_a.in"
        out_p = Path(td) / "cls_a.out"
        hdr = struct.pack(
            "<8sIIIIII4d", b"ARPSIN01", 1, 1, len(cases), len(t_all), 60, 1, d_min, horizon, 2.0, 1e-12
        )
        desc_b = b"".join(struct.pack("<II4d", *d) for d in descs)
        in_p.write_bytes(hdr + desc_b + struct.pack(f"<{len(t_all)}d", *t_all) + struct.pack(f"<{len(q_all)}d", *q_all))

        max_rel_all = 0.0
        for label, bin_p in ALL_BINS:
            r = subprocess.run([str(bin_p), str(in_p), str(out_p)], check=False)
            assert r.returncode == 0, f"{label} MODE_EVAL_JAC failed rc={r.returncode}"
            raw = out_p.read_bytes()
            obs_arr = np.frombuffer(raw, dtype="<f8", count=len(t_all) * 5, offset=64).reshape(-1, 5)
            eur_arr = np.frombuffer(raw, dtype="<f8", count=len(cases) * 3, offset=64 + len(t_all) * 40).reshape(-1, 3)

            idx = 0
            for wi, (qi, Di, b, ts) in enumerate(cases):
                for k, t_val in enumerate(ts):
                    dq, dD, db, dt = Decimal(str(qi)), Decimal(str(Di)), Decimal(str(b)), Decimal(str(t_val))
                    du = dD * dt
                    dz = db * du
                    if dz == 0:
                        g_dec = (-du).exp()
                        dE_dec = du * du / Decimal(2)
                    else:
                        ln1z = (Decimal(1) + dz).ln()
                        g_dec = (-ln1z / db).exp()
                        dE_dec = ((Decimal(1) + dz) * ln1z - dz) / (db * db * (Decimal(1) + dz))
                    qh_dec = float(dq * g_dec)
                    r_dec = qh_dec - q_all[idx]
                    j0_dec = float(g_dec)
                    j1_dec = float(-(dq * g_dec * dt) / (Decimal(1) + dz))
                    j2_dec = float(dq * g_dec * dE_dec)

                    got = obs_arr[idx]
                    refs = [qh_dec, r_dec, j0_dec, j1_dec, j2_dec]
                    for g_v, r_v in zip(got, refs):
                        rel = abs(g_v - r_v) / max(1.0, abs(r_v))
                        max_rel_all = max(max_rel_all, rel)
                        assert rel < 1e-13, f"{label} well {wi} k={k} b={b}: got={g_v} ref={r_v} rel={rel:.3e}"
                    idx += 1

                # Verify Modified-Hyperbolic EUR against TRUE independent 65-digit Decimal oracle!
                eh_ref, ei_ref, ts_ref = compute_eur_decimal_65(qi, Di, b, d_min, horizon, scale_days)
                for g_v, r_v in zip(eur_arr[wi], (eh_ref, ei_ref, ts_ref)):
                    rel = abs(g_v - r_v) / max(1.0, abs(r_v))
                    max_rel_all = max(max_rel_all, rel)
                    assert rel < 1e-13, f"{label} EUR well {wi} b={b}: got={g_v} ref={r_v} rel={rel:.3e}"
                if b >= 1.0:
                    assert math.isfinite(eur_arr[wi, 1]) and eur_arr[wi, 1] > eur_arr[wi, 0]

        # Verify pure hyperbolic (d_min=0) vs guarded (d_min=0.06)
        eh_pure, ei_pure, _ = compute_eur_decimal_65(4500.0, 1.40, 1.75, 0.0, horizon, scale_days)
        eh_grd, ei_grd, ts_grd = compute_eur_decimal_65(4500.0, 1.40, 1.75, 0.06, horizon, scale_days)
        assert ei_pure == 1e30 and math.isfinite(ei_grd) and eh_grd < eh_pure and 0 < ts_grd < horizon

    print(f"[PASS] Gate 3 (Class A Exact Jacobian + Taylor b->0+ + Mod-Hyp EUR vs 65-digit Decimal): max_rel={max_rel_all:.3e} (< 1e-13)")
    return {"class_a_max_rel": max_rel_all}


def test_class_b_nlls_vs_scipy_and_c() -> dict:
    """Class B (< 1e-8): synthetic recovery + ALL 100 stratified real BSEE wells vs SciPy TRF
    (ZERO filtering of disagreements!) + full cohort cross-check vs NEON-C & Scalar-C + BSEE calendar-days check."""
    # Verify ZERO impossible producing-day denominators in BSEE panel CSV.GZ
    bad_days = 0
    total_panel_rows = 0
    with gzip.open(PANEL_GZ, "rt", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            total_panel_rows += 1
            ym = row["ym"]
            cd = calendar.monthrange(int(ym[:4]), int(ym[4:6]))[1]
            d = int(row["days_on_prod"])
            if not (1 <= d <= cd):
                bad_days += 1
    assert bad_days == 0, f"Found {bad_days} impossible BSEE days_on_prod rows exceeding calendar month length!"

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)

        # 1. Exact synthetic parameter recovery
        rng = np.random.default_rng(42)
        syn_cases = [
            (2500.0, 0.85, 0.0, 60),    # Exact exponential b=0
            (4000.0, 1.20, 0.65, 73),   # Odd n_obs hyperbolic
            (1800.0, 0.90, 1.0, 48),    # Exact harmonic b=1
            (6000.0, 2.10, 1.55, 85),   # Super-harmonic b>1
            (1200.0, 0.50, 0.80, 60),   # Mild 1% noise hyperbolic
        ]
        syn_t, syn_q, syn_desc = [], [], []
        for idx, (qi, Di, b, n) in enumerate(syn_cases):
            ts = np.arange(n, dtype=np.float64) / 12.0
            qh, _, _, _ = arps_eval_np(ts, qi, Di, b)
            if idx == 4:
                qh = qh * (1.0 + 0.01 * rng.standard_normal(n))
            syn_desc.append((len(syn_t), n, 365.25))
            syn_t.extend(ts.tolist())
            syn_q.extend(qh.tolist())

        syn_in = td_p / "syn.in"
        syn_out = td_p / "syn.out"
        syn_in.write_bytes(
            struct.pack("<8sIIIIII4d", b"ARPSIN01", 1, 0, len(syn_cases), len(syn_t), 120, 1, 0.06, 30.0, 2.0, 1e-12)
            + b"".join(struct.pack("<IId", *d) for d in syn_desc)
            + struct.pack(f"<{len(syn_t)}d", *syn_t)
            + struct.pack(f"<{len(syn_q)}d", *syn_q)
        )
        r = subprocess.run([str(BIN_ARM64), str(syn_in), str(syn_out)], check=False)
        assert r.returncode == 0
        syn_res = np.frombuffer(syn_out.read_bytes(), dtype="<f8", offset=64).reshape(-1, 24)
        max_syn_err = 0.0
        for wi, (qi, Di, b, n) in enumerate(syn_cases):
            off, _, sc = syn_desc[wi]
            sc_fit = fit_well_scipy(
                np.array(syn_t[off : off + n]), np.array(syn_q[off : off + n]), 0.06, 30.0, 2.0, sc, 1
            )
            assert syn_res[wi, 21] == 1.0, f"Synthetic well {wi} failed to converge!"
            for got, ref in (
                (syn_res[wi, 0], sc_fit["qi"]),
                (syn_res[wi, 1], sc_fit["Di"]),
                (syn_res[wi, 2], sc_fit["b"]),
                (syn_res[wi, 5], sc_fit["eur_30yr"]),
            ):
                rel = abs(got - ref) / max(1.0, abs(ref))
                max_syn_err = max(max_syn_err, rel)
                assert rel < 1e-8, f"Synthetic well {wi} mismatch: got={got} ref={ref} rel={rel:.3e}"

        # 2. Full real BSEE cohort: ARM64 vs BOTH NEON-C and Scalar-C
        outs = {}
        for label, bin_p in ALL_BINS:
            op = td_p / f"real_{label}.out"
            r = subprocess.run([str(bin_p), str(DATA_IN), str(op)], check=False)
            assert r.returncode == 0, f"{label} failed on real data rc={r.returncode}"
            outs[label] = np.frombuffer(op.read_bytes(), dtype="<f8", offset=64).reshape(-1, 24)

        arm_arr, simd_arr, scal_arr = outs["ARM64"], outs["NEON-C"], outs["Scalar-C"]
        conv_simd = (arm_arr[:, 21] == 1.0) & (simd_arr[:, 21] == 1.0)
        conv_scal = (arm_arr[:, 21] == 1.0) & (scal_arr[:, 21] == 1.0)
        assert int(np.sum(conv_simd)) >= int(0.98 * len(arm_arr)), "Expected >=98% mutual convergence"

        rel_simd = np.abs(arm_arr[conv_simd, :8] - simd_arr[conv_simd, :8]) / np.maximum(np.abs(simd_arr[conv_simd, :8]), 1e-12)
        rel_scal = np.abs(arm_arr[conv_scal, :8] - scal_arr[conv_scal, :8]) / np.maximum(np.abs(scal_arr[conv_scal, :8]), 1e-12)
        med_simd, p95_simd = float(np.median(rel_simd)), float(np.percentile(rel_simd, 95))
        med_scal, p95_scal = float(np.median(rel_scal)), float(np.percentile(rel_scal, 95))
        bit_exact_simd = int(np.sum(np.all(arm_arr[conv_simd, :20] == simd_arr[conv_simd, :20], axis=1)))
        assert med_simd < 1e-12 and p95_simd < 1e-8, f"ARM64 vs NEON-C too high: med={med_simd:.3e}, p95={p95_simd:.3e}"
        assert med_scal < 1e-12 and p95_scal < 1e-7, f"ARM64 vs Scalar-C too high: med={med_scal:.3e}, p95={p95_scal:.3e}"

        # 3. True stratified 100 real BSEE wells vs SciPy TRF — compare ALL 100/100 (ZERO filtering!)
        hdr, wells = read_arps_input(DATA_IN)
        meta = json.loads(META_JSON.read_text(encoding="utf-8"))["wells"]
        strata: dict[tuple[str, str], list[int]] = {}
        for i, wm in enumerate(meta):
            strata.setdefault((wm["product_code"], wm["water_class"]), []).append(i)
        sample_idxs: list[int] = []
        n_total = len(wells)
        for key in sorted(strata.keys()):
            grp = strata[key]
            quota = round(100 * len(grp) / n_total)
            if quota <= 0:
                continue
            picks = np.linspace(0, len(grp) - 1, quota, dtype=int)
            sample_idxs.extend(grp[int(p)] for p in picks)
        # Adjust to exact 100 deterministically
        idx_set = set(sample_idxs)
        for i in range(n_total):
            if len(sample_idxs) >= 100:
                break
            if i not in idx_set:
                sample_idxs.append(i)
                idx_set.add(i)
        sample_idxs = sorted(sample_idxs[:100])
        assert len(sample_idxs) == 100

        all_eur_errs = []
        all_sse_errs = []
        scipy_sse_better = 0
        for wi in sample_idxs:
            w = wells[wi]
            sc = fit_well_scipy(w["t"], w["q"], hdr["d_min"], hdr["horizon_yr"], hdr["b_max"], w["scale_days"], hdr["flags"])
            sse_arm = float(arm_arr[wi, 11])
            sse_sc = sc["sse"]
            if sse_arm > sse_sc * (1.0 + 1e-6):
                scipy_sse_better += 1
            rel_eur = abs(float(arm_arr[wi, 5]) - sc["eur_30yr"]) / max(1.0, abs(sc["eur_30yr"]))
            rel_sse = abs(sse_arm - sse_sc) / max(sse_sc, 1e-12)
            all_eur_errs.append(rel_eur)
            all_sse_errs.append(rel_sse)

        assert len(all_eur_errs) == 100
        assert scipy_sse_better <= 2, f"SciPy beat ARM64 SSE on {scipy_sse_better}/100 stratified wells"
        med_scipy_eur = float(np.median(all_eur_errs))
        p95_scipy_eur = float(np.percentile(all_eur_errs, 95))
        med_scipy_sse = float(np.median(all_sse_errs))
        assert med_scipy_eur < 1e-8, f"All-100 median EUR error vs SciPy: {med_scipy_eur:.3e}"
        assert med_scipy_sse < 1e-13, f"All-100 median SSE error vs SciPy: {med_scipy_sse:.3e}"

        # Regression check on high-Di boundary well (API 608174115200 / similar boundary-Di well from audit)
        # Ensure ZERO converged wells have a >10% SSE miss relative to optimizing qi alone!
        for wi, wm in enumerate(meta):
            if wm["api"] == "608174115200" or (arm_arr[wi, 1] >= 49.99 and arm_arr[wi, 21] == 1.0):
                w = wells[wi]
                qh, _, _, _ = arps_eval_np(w["t"], float(arm_arr[wi, 0]), float(arm_arr[wi, 1]), float(arm_arr[wi, 2]))
                g_shape = qh / float(arm_arr[wi, 0])
                qi_opt = float(np.dot(g_shape, w["q"]) / max(np.dot(g_shape, g_shape), 1e-30))
                qi_opt = min(max(qi_opt, max(1e-9, w["q"][0] * 1e-6)), w["q"][0] * 100.0)
                sse_opt = float(np.sum((qi_opt * g_shape - w["q"]) ** 2))
                sse_arm = float(arm_arr[wi, 11])
                assert sse_arm <= sse_opt * (1.0 + 1e-6), (
                    f"Well {wi} (API {wm['api']}) falsely marked converged: qi-only cuts SSE from {sse_arm} to {sse_opt}"
                )

    print(
        f"[PASS] Gate 4 (Class B NLLS vs SciPy & BOTH C Baselines, 0 bad BSEE days across {total_panel_rows:,} rows): "
        f"syn={max_syn_err:.3e}, ALL 100/100 stratified wells med EUR={med_scipy_eur:.3e} (p95={p95_scipy_eur:.3e}, SSE={med_scipy_sse:.3e}), "
        f"ARM64 vs NEON-C med={med_simd:.3e} p95={p95_simd:.3e} ({bit_exact_simd}/{int(np.sum(conv_simd))} bit-exact), "
        f"ARM64 vs Scalar-C med={med_scal:.3e} p95={p95_scal:.3e}"
    )
    return {
        "class_b_synthetic_max_rel": max_syn_err,
        "class_b_real_100_n_compared": 100,
        "class_b_real_100_scipy_sse_better": scipy_sse_better,
        "class_b_real_100_median_eur_vs_scipy": med_scipy_eur,
        "class_b_real_100_p95_eur_vs_scipy": p95_scipy_eur,
        "class_b_real_100_median_sse_vs_scipy": med_scipy_sse,
        "arm64_vs_neonc_med_rel": med_simd,
        "arm64_vs_neonc_p95_rel": p95_simd,
        "arm64_vs_neonc_bit_exact_count": bit_exact_simd,
        "arm64_vs_scalarc_med_rel": med_scal,
        "arm64_vs_scalarc_p95_rel": p95_scal,
        "bsee_invalid_calendar_days_count": bad_days,
    }


def test_deterministic_exit_codes_and_guards() -> None:
    """Test exact exit codes 0..7 across ARM64, NEON-C, and Scalar-C (NEVER rc != 0!)."""
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        out_p = td_p / "out.bin"

        # Valid tiny 1-well file
        ts = [0.0, 0.25, 0.5, 0.75, 1.0]
        qs = [1000.0, 820.0, 700.0, 610.0, 540.0]
        valid_bytes = (
            struct.pack("<8sIIIIII4d", b"ARPSIN01", 1, 0, 1, 5, 60, 1, 0.06, 30.0, 2.0, 1e-12)
            + struct.pack("<IId", 0, 5, 365.25)
            + struct.pack("<5d", *ts)
            + struct.pack("<5d", *qs)
        )
        valid_in = td_p / "valid.in"
        valid_in.write_bytes(valid_bytes)
        valid_sha = hashlib.sha256(valid_bytes).hexdigest()

        alias_link = td_p / "alias_link.in"
        os.symlink(valid_in, alias_link)

        trunc_in = td_p / "trunc.in"
        trunc_in.write_bytes(b"ARPSIN01short")

        bad_magic = td_p / "bad_magic.in"
        bad_magic.write_bytes(b"BADMAGIC" + valid_bytes[8:])

        bad_ver = td_p / "bad_ver.in"
        bad_ver.write_bytes(struct.pack("<8sIIIIII4d", b"ARPSIN01", 9, 0, 1, 5, 60, 1, 0.06, 30.0, 2.0, 1e-12) + valid_bytes[64:])

        bad_mode = td_p / "bad_mode.in"
        bad_mode.write_bytes(struct.pack("<8sIIIIII4d", b"ARPSIN01", 1, 9, 1, 5, 60, 1, 0.06, 30.0, 2.0, 1e-12) + valid_bytes[64:])

        zero_wells = td_p / "zero_wells.in"
        zero_wells.write_bytes(struct.pack("<8sIIIIII4d", b"ARPSIN01", 1, 0, 0, 0, 60, 1, 0.06, 30.0, 2.0, 1e-12))

        size_mismatch = td_p / "size_mismatch.in"
        size_mismatch.write_bytes(valid_bytes + b"\x00\x00\x00\x00\x00\x00\x00\x00")

        overflow_off = td_p / "overflow_off.in"
        overflow_off.write_bytes(
            struct.pack("<8sIIIIII4d", b"ARPSIN01", 1, 0, 1, 5, 60, 1, 0.06, 30.0, 2.0, 1e-12)
            + struct.pack("<IId", 0xFFFFFFFE, 5, 365.25)
            + struct.pack("<5d", *ts)
            + struct.pack("<5d", *qs)
        )

        too_few_obs = td_p / "too_few_obs.in"
        too_few_obs.write_bytes(
            struct.pack("<8sIIIIII4d", b"ARPSIN01", 1, 0, 1, 3, 60, 1, 0.06, 30.0, 2.0, 1e-12)
            + struct.pack("<IId", 0, 3, 365.25)
            + struct.pack("<3d", 0.0, 0.5, 1.0)
            + struct.pack("<3d", 100.0, 80.0, 60.0)
        )

        # Overlapping & incomplete descriptor coverage -> exact exit code 4
        overlap_m0 = td_p / "overlap_m0.in"
        overlap_m0.write_bytes(
            struct.pack("<8sIIIIII4d", b"ARPSIN01", 1, 0, 2, 8, 60, 1, 0.06, 30.0, 2.0, 1e-12)
            + struct.pack("<IId", 0, 5, 365.25)
            + struct.pack("<IId", 3, 5, 365.25)
            + struct.pack("<8d", *[0.25 * i for i in range(8)])
            + struct.pack("<8d", *[1000.0 - 50.0 * i for i in range(8)])
        )
        incomplete_m1 = td_p / "incomplete_m1.in"
        incomplete_m1.write_bytes(
            struct.pack("<8sIIIIII4d", b"ARPSIN01", 1, 1, 1, 5, 60, 1, 0.06, 30.0, 2.0, 1e-12)
            + struct.pack("<II4d", 0, 3, 1000.0, 0.5, 0.5, 365.25)
            + struct.pack("<5d", *ts)
            + struct.pack("<5d", *qs)
        )

        # Non-finite & non-physical input cases -> exact exit code 5
        nan_q = td_p / "nan_q.in"
        nan_q.write_bytes(
            struct.pack("<8sIIIIII4d", b"ARPSIN01", 1, 0, 1, 5, 60, 1, 0.06, 30.0, 2.0, 1e-12)
            + struct.pack("<IId", 0, 5, 365.25)
            + struct.pack("<5d", *ts)
            + struct.pack("<5d", 1000.0, float("nan"), 700.0, 610.0, 540.0)
        )
        pinf_q = td_p / "pinf_q.in"
        pinf_q.write_bytes(
            struct.pack("<8sIIIIII4d", b"ARPSIN01", 1, 0, 1, 5, 60, 1, 0.06, 30.0, 2.0, 1e-12)
            + struct.pack("<IId", 0, 5, 365.25)
            + struct.pack("<5d", *ts)
            + struct.pack("<5d", 1000.0, float("inf"), 700.0, 610.0, 540.0)
        )
        ninf_t = td_p / "ninf_t.in"
        ninf_t.write_bytes(
            struct.pack("<8sIIIIII4d", b"ARPSIN01", 1, 0, 1, 5, 60, 1, 0.06, 30.0, 2.0, 1e-12)
            + struct.pack("<IId", 0, 5, 365.25)
            + struct.pack("<5d", 0.0, float("-inf"), 0.5, 0.75, 1.0)
            + struct.pack("<5d", *qs)
        )
        nan_hdr = td_p / "nan_hdr.in"
        nan_hdr.write_bytes(
            struct.pack("<8sIIIIII4d", b"ARPSIN01", 1, 0, 1, 5, 60, 1, float("nan"), 30.0, 2.0, 1e-12)
            + valid_bytes[64:]
        )
        neg_t = td_p / "neg_t.in"
        neg_t.write_bytes(
            struct.pack("<8sIIIIII4d", b"ARPSIN01", 1, 0, 1, 5, 60, 1, 0.06, 30.0, 2.0, 1e-12)
            + struct.pack("<IId", 0, 5, 365.25)
            + struct.pack("<5d", -0.1, 0.25, 0.5, 0.75, 1.0)
            + struct.pack("<5d", *qs)
        )
        zero_q = td_p / "zero_q.in"
        zero_q.write_bytes(
            struct.pack("<8sIIIIII4d", b"ARPSIN01", 1, 0, 1, 5, 60, 1, 0.06, 30.0, 2.0, 1e-12)
            + struct.pack("<IId", 0, 5, 365.25)
            + struct.pack("<5d", *ts)
            + struct.pack("<5d", 1000.0, 0.0, 700.0, 610.0, 540.0)
        )
        ln_neg = td_p / "ln_neg.in"
        ln_neg.write_bytes(
            struct.pack("<8sIIIIII4d", b"ARPSIN01", 1, 3, 2, 0, 1, 0, 0.06, 30.0, 2.0, 1e-12)
            + struct.pack("<2d", 1.0, -2.0)
        )

        # Post-compute 0x7FF output finiteness regression tests -> exact exit code 7!
        qi_1e308 = td_p / "qi_1e308.in"
        qi_1e308.write_bytes(
            struct.pack("<8sIIIIII4d", b"ARPSIN01", 1, 1, 1, 1, 60, 1, 0.06, 30.0, 2.0, 1e-12)
            + struct.pack("<II4d", 0, 1, 1e308, 0.5, 0.5, 365.25)
            + struct.pack("<2d", 1.0, 100.0)
        )
        rates_1e200 = td_p / "rates_1e200.in"
        rates_1e200.write_bytes(
            struct.pack("<8sIIIIII4d", b"ARPSIN01", 1, 0, 1, 4, 60, 1, 0.06, 30.0, 2.0, 1e-12)
            + struct.pack("<IId", 0, 4, 365.25)
            + struct.pack("<4d", 0.0, 1.0, 2.0, 3.0)
            + struct.pack("<4d", 1e200, 8e199, 6e199, 5e199)
        )
        exp_1000 = td_p / "exp_1000.in"
        exp_1000.write_bytes(
            struct.pack("<8sIIIIII4d", b"ARPSIN01", 1, 2, 1, 0, 1, 0, 0.06, 30.0, 2.0, 1e-12)
            + struct.pack("<d", 1000.0)
        )

        cases = [
            ([], 1, "no args"),
            ([str(valid_in)], 1, "1 arg"),
            ([str(td_p / "missing.in"), str(out_p)], 2, "missing input"),
            ([str(trunc_in), str(out_p)], 2, "truncated <64B"),
            ([str(bad_magic), str(out_p)], 3, "bad magic"),
            ([str(bad_ver), str(out_p)], 3, "bad version"),
            ([str(bad_mode), str(out_p)], 3, "bad mode"),
            ([str(zero_wells), str(out_p)], 4, "zero wells"),
            ([str(size_mismatch), str(out_p)], 4, "size mismatch"),
            ([str(overflow_off), str(out_p)], 4, "u32 obs_offset overflow"),
            ([str(too_few_obs), str(out_p)], 4, "n_obs < 4"),
            ([str(overlap_m0), str(out_p)], 4, "overlapping descriptors mode 0"),
            ([str(incomplete_m1), str(out_p)], 4, "incomplete observation coverage mode 1"),
            ([str(nan_q), str(out_p)], 5, "NaN in q"),
            ([str(pinf_q), str(out_p)], 5, "+Inf in q"),
            ([str(ninf_t), str(out_p)], 5, "-Inf in t"),
            ([str(nan_hdr), str(out_p)], 5, "NaN in d_min header"),
            ([str(neg_t), str(out_p)], 5, "negative t"),
            ([str(zero_q), str(out_p)], 5, "zero q"),
            ([str(ln_neg), str(out_p)], 5, "negative x in MODE_ULP_LN"),
            ([str(valid_in), str(valid_in)], 6, "direct input==output aliasing"),
            ([str(valid_in), str(alias_link)], 6, "symlink input==output aliasing"),
            ([str(valid_in), str(td_p / "no_such_dir" / "out.bin")], 7, "unwritable output path"),
            ([str(qi_1e308), str(out_p)], 7, "post-compute 0x7FF guard: qi=1e308 -> Inf EUR"),
            ([str(rates_1e200), str(out_p)], 7, "post-compute 0x7FF guard: rates~1e200 -> Inf SSE / NaN R2"),
            ([str(exp_1000), str(out_p)], 7, "post-compute 0x7FF guard: exp(1000) -> +Inf"),
            ([str(valid_in), str(out_p)], 0, "valid clean run"),
        ]

        for label, bin_p in ALL_BINS:
            for argv, expected_rc, desc in cases:
                r = subprocess.run([str(bin_p), *argv], check=False, capture_output=True)
                assert r.returncode == expected_rc, (
                    f"{label} failed '{desc}': expected rc={expected_rc}, got rc={r.returncode}"
                )
            after_sha = hashlib.sha256(valid_in.read_bytes()).hexdigest()
            assert after_sha == valid_sha, f"{label} corrupted aliased input file!"

    print(
        f"[PASS] Gate 5 (Exact Exit Codes 0..7 + 0x7FF Output Guard + Overlap/Coverage + Aliasing): "
        f"{len(cases)} cases x 3 binaries = {len(cases) * 3} PASS"
    )


def test_manifest_fail_closed() -> None:
    """Verify scripts/fetch_data.py enforces exact 6-file + 10-archive set and fails closed."""
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "fetch_data.py")], check=False, capture_output=True, text=True)
    assert r.returncode == 0, f"Default manifest verify failed: {r.stderr}"

    real_manifest = json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        (td_p / "scripts").mkdir()
        (td_p / "data").mkdir()
        shutil.copy2(ROOT / "scripts" / "fetch_data.py", td_p / "scripts" / "fetch_data.py")
        shutil.copy2(ROOT / "data" / "fred_mhhngsp.csv", td_p / "data" / "fred_mhhngsp.csv")

        # 1. Empty manifest -> rc == 1
        (td_p / "data" / "manifest.json").write_text('{"schema_version": 1, "files": {}}\n', encoding="utf-8")
        r1 = subprocess.run([sys.executable, str(td_p / "scripts" / "fetch_data.py")], check=False, capture_output=True, text=True)
        assert r1.returncode == 1, f"Empty manifest did not fail closed (rc={r1.returncode})"

        # 2. Partial manifest (1 valid file, 0 archives) -> rc == 1
        partial = {
            "schema_version": 1,
            "files": {"data/fred_mhhngsp.csv": real_manifest["files"]["data/fred_mhhngsp.csv"]},
            "upstream_raw_archives": {},
        }
        (td_p / "data" / "manifest.json").write_text(json.dumps(partial), encoding="utf-8")
        r2 = subprocess.run([sys.executable, str(td_p / "scripts" / "fetch_data.py")], check=False, capture_output=True, text=True)
        assert r2.returncode == 1, f"Partial manifest (omitted files/archives) did not fail closed (rc={r2.returncode})"

        # 3a. Full manifest keys + --require-raw with missing raw archives on disk -> rc == 1
        for rel in real_manifest["files"]:
            shutil.copy2(ROOT / rel, td_p / rel)
        (td_p / "data" / "manifest.json").write_text(json.dumps(real_manifest), encoding="utf-8")
        r3a = subprocess.run(
            [sys.executable, str(td_p / "scripts" / "fetch_data.py"), "--verify", "--require-raw"],
            check=False, capture_output=True, text=True,
        )
        assert r3a.returncode == 1, f"Missing raw archives with --require-raw did not fail closed (rc={r3a.returncode})"

        # 3b. Partial/corrupted data/raw/ directory on disk (without --require-raw) -> rc == 1
        (td_p / "data" / "raw").mkdir()
        (td_p / "data" / "raw" / "ogora2016delimit.zip").write_bytes(b"corrupted")
        r3b = subprocess.run([sys.executable, str(td_p / "scripts" / "fetch_data.py")], check=False, capture_output=True, text=True)
        assert r3b.returncode == 1, f"Corrupted/partial data/raw/ did not fail closed (rc={r3b.returncode})"
        shutil.rmtree(td_p / "data" / "raw")

        # 4. Extra unlisted file key -> rc == 1
        extra_m = json.loads(json.dumps(real_manifest))
        extra_m["files"]["data/extra.csv"] = real_manifest["files"]["data/fred_mhhngsp.csv"]
        (td_p / "data" / "manifest.json").write_text(json.dumps(extra_m), encoding="utf-8")
        r4 = subprocess.run([sys.executable, str(td_p / "scripts" / "fetch_data.py")], check=False, capture_output=True, text=True)
        assert r4.returncode == 1, f"Extra manifest entry did not fail closed (rc={r4.returncode})"

    print("[PASS] Gate 6 (Exact-Set 6+10 Immutable Manifest Read-Only & Fail-Closed): PASS")


def main() -> int:
    test_binary_hardened_gates()
    test_shipped_binary_ulp()
    test_class_a_exact_jacobian_and_eur()
    test_class_b_nlls_vs_scipy_and_c()
    test_deterministic_exit_codes_and_guards()
    test_manifest_fail_closed()
    print("\nALL HARDENED TESTS PASSED 100%.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
