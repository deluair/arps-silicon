#!/usr/bin/env python3
"""Independent SciPy reference oracle for Arps (1945) Decline Curve Analysis.

Provides:
  - High-precision (Decimal / numpy) exact Arps rate, analytical Jacobian, and
    Modified-Hyperbolic EUR evaluation (Class A reference).
  - Independent `scipy.optimize.least_squares(..., method='trf')` multi-start
    NLLS solver for Class B cross-verification & benchmark comparison.
"""
from __future__ import annotations

import math
import struct
import time
from decimal import Decimal, getcontext
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares


def compute_eur_decimal_65(
    qi: float, Di: float, b: float, d_min: float, horizon_yr: float, scale_days: float
) -> tuple[float, float, float]:
    """Independent 65-digit Decimal Modified-Hyperbolic EUR oracle (no float64 shortcuts)."""
    getcontext().prec = 65
    dq = Decimal(str(qi))
    dD = Decimal(str(Di))
    db = Decimal(str(b))
    ddm = Decimal(str(d_min))
    dH = Decimal(str(horizon_yr))
    dS = Decimal(str(scale_days))

    if db == 0:
        D_term = max(dD, ddm)
        eh = dS * (dq / D_term) * (Decimal(1) - (-D_term * dH).exp())
        ei = dS * (dq / D_term)
        return float(eh), float(ei), 0.0
    if ddm <= 0:
        t_s = Decimal("1e30")
        q_s = Decimal(0)
        D_term = dD
    elif dD <= ddm:
        t_s = Decimal(0)
        q_s = dq
        D_term = ddm
    else:
        t_s = (dD - ddm) / (db * dD * ddm)
        q_s = dq * (-(dD / ddm).ln() / db).exp()
        D_term = ddm

    def hyp_int(t_h: Decimal) -> Decimal:
        if t_h <= 0:
            return Decimal(0)
        u = dD * t_h
        z = db * u
        one_p_z = Decimal(1) + z
        ln1z = one_p_z.ln()
        if db == Decimal(1):
            return (dq / dD) * ln1z
        w = (Decimal(1) - db) * ln1z / db
        return (dq / (dD * (Decimal(1) - db))) * (Decimal(1) - (-w).exp())

    t_h = min(dH, t_s)
    I_h = hyp_int(t_h)
    t_e = max(Decimal(0), dH - t_s)
    I_e = (q_s / D_term) * (Decimal(1) - (-D_term * t_e).exp()) if t_e > 0 else Decimal(0)
    eh = dS * (I_h + I_e)
    if ddm > 0:
        ei = dS * (hyp_int(t_s) + q_s / D_term)
    elif db < 1:
        ei = dS * dq / (dD * (Decimal(1) - db))
    else:
        ei = Decimal("1e30")
    return float(eh), float(ei), float(t_s)


def arps_eval_np(t: np.ndarray, qi: float, Di: float, b: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact Arps rate & analytical Jacobian with smooth b -> 0+ limit (numpy)."""
    u = Di * t
    z = b * u
    one_p_z = 1.0 + z
    mask = z > 0.05

    # Taylor branch
    pe = np.full_like(z, -0.1)
    for k in range(9, 0, -1):
        pe = pe * z + (((-1.0) ** (k - 1)) / k)
    E_tay = -u * pe

    pd = np.full_like(z, -1.0 / 110.0)
    for k in range(8, -1, -1):
        pd = pd * z + (((-1.0) ** k) / ((k + 1) * (k + 2)))
    dE_tay = (u * u / one_p_z) * pd

    # Log branch (safe denominator)
    b_safe = max(b, 1e-6)
    ln1z = np.log1p(z)
    E_log = -ln1z / b_safe
    dE_log = (one_p_z * ln1z - z) / (b_safe * b_safe * one_p_z)

    E = np.where(mask, E_log, E_tay)
    dE = np.where(mask, dE_log, dE_tay)
    g = np.exp(E)
    qhat = qi * g
    J_qi = g
    J_Di = -(qhat * t) / one_p_z
    J_b = qhat * dE
    return qhat, J_qi, J_Di, J_b


def compute_eur_py(
    qi: float, Di: float, b: float, d_min: float, horizon_yr: float, scale_days: float
) -> tuple[float, float, float]:
    """Exact Modified-Hyperbolic 30-year & infinite-horizon EUR with D_min guard."""
    if b <= 1e-15:
        t_s, q_s, D_term = 0.0, qi, max(Di, d_min)
    elif d_min <= 0.0:
        t_s, q_s, D_term = 1e30, 0.0, Di
    elif Di <= d_min:
        t_s, q_s, D_term = 0.0, qi, d_min
    else:
        t_s = (Di - d_min) / (b * Di * d_min)
        arg = -math.log(Di / d_min) / b
        q_s = 0.0 if arg < -747.0 else qi * math.exp(arg)
        D_term = d_min

    def hyp_int(t_h: float) -> float:
        if t_h <= 0.0:
            return 0.0
        u = Di * t_h
        z = b * u
        if z < 0.05:
            p = -0.1
            for k in range(9, 0, -1):
                p = p * z + (((-1.0) ** (k - 1)) / k)
            Lb = u * p
        else:
            Lb = math.log1p(z) / b
        w = (1.0 - b) * Lb
        if abs(w) < 0.05:
            phi = -1.0 / 40320.0
            for k in range(6, -1, -1):
                phi = phi * w + (((-1.0) ** k) / math.factorial(k + 1))
        else:
            phi = (1.0 / w) if -w < -747.0 else (-math.expm1(-w) / w)
        return (qi * Lb / Di) * phi

    t_h = min(horizon_yr, t_s)
    I_h = hyp_int(t_h)
    t_e = max(0.0, horizon_yr - t_s)
    I_e = (q_s / D_term) * (1.0 if -D_term * t_e < -747.0 else -math.expm1(-D_term * t_e)) if t_e > 0.0 else 0.0
    eur_h = scale_days * (I_h + I_e)
    if d_min > 0.0 or b <= 1e-15:
        eur_inf = scale_days * (hyp_int(t_s) + q_s / D_term)
    elif b < 1.0:
        eur_inf = scale_days * qi / (Di * (1.0 - b))
    else:
        eur_inf = 1e30
    return eur_h, eur_inf, t_s


def fit_well_scipy(
    t: np.ndarray,
    q: np.ndarray,
    d_min: float,
    horizon_yr: float,
    b_max: float,
    scale_days: float,
    flags: int = 1,
) -> dict:
    """Independent SciPy TRF least_squares solver with exact same multi-start & bounds."""
    q0 = float(q[0])
    q_min = max(1e-9, q0 * 1e-6)
    q_max = q0 * 100.0
    # Log-linear initial D_est
    n = len(t)
    st = float(np.sum(t))
    stt = float(np.sum(t * t))
    sy = float(np.sum(np.log(q)))
    sty = float(np.sum(t * np.log(q)))
    denom = n * stt - st * st
    D_est = float(np.clip(-(n * sty - st * sy) / denom, 0.02, 5.0)) if denom > 1e-12 else 0.5

    def res_hyp(p: np.ndarray) -> np.ndarray:
        qh, _, _, _ = arps_eval_np(t, float(p[0]), float(p[1]), float(p[2]))
        return qh - q

    def jac_hyp(p: np.ndarray) -> np.ndarray:
        _, j0, j1, j2 = arps_eval_np(t, float(p[0]), float(p[1]), float(p[2]))
        return np.column_stack((j0, j1, j2))

    starts = [(q0, D_est, min(0.5, b_max))]
    if flags & 1:
        starts.append((q0, min(5.0, 2.0 * D_est), min(1.2, b_max)))
        starts.append((q0, max(0.02, 0.5 * D_est), min(0.05, b_max)))

    best = None
    for s in starts:
        r = least_squares(
            res_hyp,
            x0=np.array(s, dtype=np.float64),
            jac=jac_hyp,
            bounds=([q_min, 1e-5, 0.0], [q_max, 50.0, b_max]),
            method="trf",
            ftol=1e-15,
            xtol=1e-15,
            gtol=1e-15,
            max_nfev=300,
        )
        sse = float(np.dot(r.fun, r.fun))
        if best is None or sse < best["sse"]:
            best = {"qi": float(r.x[0]), "Di": float(r.x[1]), "b": float(r.x[2]), "sse": sse}

    assert best is not None
    eur30, eur_inf, t_s = compute_eur_py(best["qi"], best["Di"], best["b"], d_min, horizon_yr, scale_days)
    best["eur_30yr"] = eur30
    best["eur_inf"] = eur_inf
    best["t_switch_yr"] = t_s

    if flags & 1:
        for name, b_fix in (("exp", 0.0), ("harm", 1.0)):
            def res_2(p: np.ndarray, bf: float = b_fix) -> np.ndarray:
                qh, _, _, _ = arps_eval_np(t, float(p[0]), float(p[1]), bf)
                return qh - q

            def jac_2(p: np.ndarray, bf: float = b_fix) -> np.ndarray:
                _, j0, j1, _ = arps_eval_np(t, float(p[0]), float(p[1]), bf)
                return np.column_stack((j0, j1))

            r2 = least_squares(
                res_2,
                x0=np.array([q0, D_est], dtype=np.float64),
                jac=jac_2,
                bounds=([q_min, 1e-5], [q_max, 50.0]),
                method="trf",
                ftol=1e-12,
                xtol=1e-12,
                gtol=1e-12,
                max_nfev=200,
            )
            e30, _, _ = compute_eur_py(float(r2.x[0]), float(r2.x[1]), b_fix, d_min, horizon_yr, scale_days)
            best[f"{name}_qi"] = float(r2.x[0])
            best[f"{name}_Di"] = float(r2.x[1])
            best[f"{name}_rmse"] = math.sqrt(float(np.dot(r2.fun, r2.fun)) / n)
            best[f"{name}_eur_30yr"] = e30
    return best


def read_arps_input(path: Path) -> tuple[dict, list[dict]]:
    raw = path.read_bytes()
    magic, ver, mode, n_wells, total_obs, max_iter, flags, d_min, horizon_yr, b_max, tol = struct.unpack(
        "<8sIIIIII4d", raw[:64]
    )
    assert magic == b"ARPSIN01" and ver == 1 and mode == 0
    descs = [
        struct.unpack("<IId", raw[64 + w * 16 : 64 + (w + 1) * 16])
        for w in range(n_wells)
    ]
    t_off = 64 + n_wells * 16
    t_all = np.frombuffer(raw, dtype="<f8", count=total_obs, offset=t_off)
    q_all = np.frombuffer(raw, dtype="<f8", count=total_obs, offset=t_off + total_obs * 8)
    wells = []
    for off, n_obs, scale_days in descs:
        wells.append({
            "t": t_all[off : off + n_obs].copy(),
            "q": q_all[off : off + n_obs].copy(),
            "scale_days": scale_days,
        })
    hdr = {
        "n_wells": n_wells,
        "total_obs": total_obs,
        "max_iter": max_iter,
        "flags": flags,
        "d_min": d_min,
        "horizon_yr": horizon_yr,
        "b_max": b_max,
        "tol": tol,
    }
    return hdr, wells


def run_scipy_batch(in_path: Path, limit: int | None = None) -> tuple[list[dict], float]:
    hdr, wells = read_arps_input(in_path)
    if limit is not None:
        wells = wells[:limit]
    t0 = time.perf_counter_ns()
    results = [
        fit_well_scipy(
            w["t"], w["q"], hdr["d_min"], hdr["horizon_yr"], hdr["b_max"], w["scale_days"], hdr["flags"]
        )
        for w in wells
    ]
    elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
    return results, elapsed_ms


if __name__ == "__main__":
    import sys

    inp = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/arps_input.bin")
    lim = int(sys.argv[2]) if len(sys.argv) > 2 else None
    res, ms = run_scipy_batch(inp, limit=lim)
    print(f"SciPy TRF oracle: {len(res)} wells in {ms:.2f} ms ({ms/len(res):.3f} ms/well)")
