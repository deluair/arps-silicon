#!/usr/bin/env python3
"""Fetch, parse, pack, and SHA-256 verify real BSEE OGOR-A (2016-2025) well-completion
natural gas production microdata and FRED Henry Hub / WTI monthly spot prices.

Default mode (`--verify` or no flags) is strictly READ-ONLY and fails closed on
missing, empty, or mismatched `data/manifest.json`.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import struct
import sys
import urllib.request
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
MANIFEST_PATH = DATA_DIR / "manifest.json"

BSEE_YEARS = list(range(2016, 2026))
BSEE_URL_TMPL = "https://www.data.bsee.gov/Production/Files/ogora{year}delimit.zip"
FRED_MHHNGSP_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=MHHNGSP"
FRED_MCOILWTICO_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=MCOILWTICO"

MAGIC_IN = b"ARPSIN01"
DEFAULT_D_MIN = 0.06       # 6%/yr Modified-Hyperbolic terminal decline guard
DEFAULT_HORIZON = 30.0     # 30-year EUR horizon
DEFAULT_B_MAX = 2.0        # Physical hyperbolic b-factor upper bound
DEFAULT_TOL = 1e-12        # Levenberg-Marquardt convergence tolerance
DEFAULT_MAX_ITER = 80
MIN_POST_PEAK_MONTHS = 24
MAX_POST_PEAK_MONTHS = 120
MIN_PEAK_RATE_MCFD = 10.0  # Exclude trace/venting noise (<10 MCF/day peak)
SCALE_DAYS_PER_YEAR = 365.25

DEEPWATER_AREAS = {
    "AC", "AT", "DC", "EB", "GB", "GC", "KC", "LL", "MC", "VK", "WR",
    "EW", "LU", "NG", "NH",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_url(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "arps-silicon/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    if len(data) < 64:
        raise RuntimeError(f"Download too small ({len(data)} B) from {url}")
    dest.write_bytes(data)


def parse_fred_csv(path: Path, col_name: str) -> dict[str, float]:
    out: dict[str, float] = {}
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            dt = (row.get("observation_date") or row.get("DATE") or "").strip()
            val = (row.get(col_name) or "").strip()
            if len(dt) >= 7 and val and val != ".":
                ym = dt[:4] + dt[5:7]
                v = float(val)
                if math.isfinite(v):
                    out[ym] = v
    return out


def pack_arps_input(
    wells: list[dict],
    out_path: Path,
    *,
    mode: int = 0,
    max_iter: int = DEFAULT_MAX_ITER,
    flags: int = 1,
    d_min: float = DEFAULT_D_MIN,
    horizon_yr: float = DEFAULT_HORIZON,
    b_max: float = DEFAULT_B_MAX,
    tol: float = DEFAULT_TOL,
) -> tuple[int, int]:
    n_wells = len(wells)
    total_obs = sum(len(w["t"]) for w in wells)
    header = struct.pack(
        "<8sIIIIII4d",
        MAGIC_IN,
        1,          # version
        mode,
        n_wells,
        total_obs,
        max_iter,
        flags,
        d_min,
        horizon_yr,
        b_max,
        tol,
    )
    assert len(header) == 64
    desc_buf = bytearray()
    t_all: list[float] = []
    q_all: list[float] = []
    offset = 0
    for w in wells:
        n_obs = len(w["t"])
        desc_buf += struct.pack("<IId", offset, n_obs, SCALE_DAYS_PER_YEAR)
        t_all.extend(w["t"])
        q_all.extend(w["q"])
        offset += n_obs
    assert offset == total_obs
    with out_path.open("wb") as f:
        f.write(header)
        f.write(desc_buf)
        f.write(struct.pack(f"<{total_obs}d", *t_all))
        f.write(struct.pack(f"<{total_obs}d", *q_all))
    return n_wells, total_obs


def fetch_and_build(force_download: bool = False) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    raw_records: dict[str, dict] = {}
    for y in BSEE_YEARS:
        zp = RAW_DIR / f"ogora{y}delimit.zip"
        url = BSEE_URL_TMPL.format(year=y)
        if force_download or not zp.exists():
            print(f"Downloading {url} ...")
            download_url(url, zp)
        raw_records[f"data/raw/ogora{y}delimit.zip"] = {
            "url": url,
            "sha256": sha256_file(zp),
            "bytes": zp.stat().st_size,
        }

    mhh_path = DATA_DIR / "fred_mhhngsp.csv"
    wti_path = DATA_DIR / "fred_mcoilwtico.csv"
    if force_download or not mhh_path.exists():
        print(f"Downloading {FRED_MHHNGSP_URL} ...")
        download_url(FRED_MHHNGSP_URL, mhh_path)
    if force_download or not wti_path.exists():
        print(f"Downloading {FRED_MCOILWTICO_URL} ...")
        download_url(FRED_MCOILWTICO_URL, wti_path)

    hh_prices = parse_fred_csv(mhh_path, "MHHNGSP")
    wti_prices = parse_fred_csv(wti_path, "MCOILWTICO")

    # Parse all 10 years of BSEE OGOR-A well-completion production
    # Official schema (https://www.data.bsee.gov/Main/HtmlPage.aspx?page=ogora):
    # 0=LEASE_NUMBER, 1=COMPLETION_NAME, 2=PRODUCTION_DATE(YYYYMM), 3=DAYS_ON_PROD,
    # 4=PRODUCT_CODE, 5=MON_O_PROD_VOL(BBL), 6=MON_G_PROD_VOL(MCF), 7=MON_WTR_PROD_VOL(BBL),
    # 8=API_WELL_NUMBER, 9=WELL_STAT_CD, 10=AREA_BLOCK, 11=OPERATOR_NUM,
    # 12=OPERATOR_NAME, 13=FIELD_NAME_CODE, 14=INJECTION_VOLUME, 15=PROD_INTERVAL_CD,
    # 16=FIRST_PROD_DATE(YYYYMMDD)
    by_comp: dict[tuple[str, str], dict[int, tuple[int, int, int, int]]] = defaultdict(dict)
    comp_info: dict[tuple[str, str], dict] = {}
    monthly_agg: dict[str, dict[str, float]] = defaultdict(
        lambda: {"gas_mcf": 0.0, "oil_bbl": 0.0, "active_completions": 0, "shutin_completions": 0, "new_first_prod": 0}
    )
    seen_first_prod: set[tuple[str, str]] = set()
    total_raw_rows = 0

    for y in BSEE_YEARS:
        zp = RAW_DIR / f"ogora{y}delimit.zip"
        with zipfile.ZipFile(zp) as zf:
            inner = zf.namelist()[0]
            with zf.open(inner) as f:
                reader = csv.reader(io.TextIOWrapper(f, encoding="latin-1"))
                for row in reader:
                    if len(row) < 17:
                        continue
                    total_raw_rows += 1
                    lease = row[0].strip()
                    comp = row[1].strip()
                    ym_str = row[2].strip()
                    if len(ym_str) != 6 or not ym_str.isdigit():
                        continue
                    api = row[8].strip()
                    if not api:
                        continue
                    days = int(row[3].strip() or "0")
                    pcode = row[4].strip()
                    oil = int(row[5].strip() or "0")
                    gas = int(row[6].strip() or "0")
                    area_block = row[10].strip()
                    area = area_block[:2].strip() if area_block else ""
                    operator = row[12].strip()
                    field = row[13].strip()
                    first_prod = row[16].strip()

                    ma = monthly_agg[ym_str]
                    if gas > 0 and days > 0:
                        ma["gas_mcf"] += gas
                        ma["active_completions"] += 1
                    elif pcode == "G" and days == 0:
                        ma["shutin_completions"] += 1
                    if oil > 0 and days > 0:
                        ma["oil_bbl"] += oil

                    key = (api, comp)
                    if len(first_prod) >= 6 and first_prod[:6] == ym_str and key not in seen_first_prod:
                        seen_first_prod.add(key)
                        ma["new_first_prod"] += 1

                    if days > 0 and gas > 0:
                        ym_idx = int(ym_str[:4]) * 12 + (int(ym_str[4:6]) - 1)
                        prev = by_comp[key].get(ym_idx)
                        if prev is None:
                            by_comp[key][ym_idx] = (gas, oil, days, int(ym_str))
                        else:
                            by_comp[key][ym_idx] = (
                                prev[0] + gas,
                                prev[1] + oil,
                                min(31, prev[2] + days),
                                int(ym_str),
                            )
                        if key not in comp_info:
                            comp_info[key] = {
                                "api": api,
                                "completion": comp,
                                "lease": lease,
                                "product_code": pcode,
                                "area": area,
                                "area_block": area_block,
                                "field": field,
                                "operator": operator,
                                "first_prod_date": first_prod,
                                "water_class": "deepwater" if area in DEEPWATER_AREAS else "shelf",
                            }

    selected_wells: list[dict] = []
    panel_rows: list[tuple] = []

    for key in sorted(by_comp.keys()):
        obs_map = by_comp[key]
        if len(obs_map) < MIN_POST_PEAK_MONTHS:
            continue
        sorted_months = sorted(obs_map.keys())
        rates = [obs_map[m][0] / obs_map[m][2] for m in sorted_months]
        peak_i = max(range(len(rates)), key=lambda i: rates[i])
        q_peak = rates[peak_i]
        if q_peak < MIN_PEAK_RATE_MCFD:
            continue
        post_months = sorted_months[peak_i : peak_i + MAX_POST_PEAK_MONTHS]
        if len(post_months) < MIN_POST_PEAK_MONTHS:
            continue
        m0 = post_months[0]
        t_vals = [(m - m0) / 12.0 for m in post_months]
        q_vals = [obs_map[m][0] / obs_map[m][2] for m in post_months]
        cum_gas_mcf = sum(obs_map[m][0] for m in post_months)
        info = comp_info[key]
        wid = len(selected_wells)
        selected_wells.append({
            "well_id": wid,
            "api": info["api"],
            "completion": info["completion"],
            "lease": info["lease"],
            "product_code": info["product_code"],
            "area": info["area"],
            "area_block": info["area_block"],
            "water_class": info["water_class"],
            "field": info["field"],
            "operator": info["operator"],
            "first_prod_date": info["first_prod_date"],
            "peak_ym": str(obs_map[m0][3]),
            "last_ym": str(obs_map[post_months[-1]][3]),
            "n_obs": len(post_months),
            "peak_rate_mcfd": round(q_peak, 4),
            "cum_post_peak_mcf": cum_gas_mcf,
            "t": t_vals,
            "q": q_vals,
        })
        for m, tv, qv in zip(post_months, t_vals, q_vals):
            gas_mcf, oil_bbl, days, ym_int = obs_map[m]
            panel_rows.append((
                wid, info["api"], info["completion"], ym_int,
                f"{tv:.6f}", gas_mcf, oil_bbl, days, f"{qv:.6f}",
            ))

    if len(selected_wells) < 500:
        raise RuntimeError(f"Expected >=500 qualifying wells, got {len(selected_wells)}")

    # Write packed binary input
    in_bin = DATA_DIR / "arps_input.bin"
    n_wells, total_obs = pack_arps_input(selected_wells, in_bin)

    # Write compressed well-completion panel CSV (deterministic mtime=0 for reproducible gzip SHA-256!)
    panel_gz = DATA_DIR / "bsee_ogora_gas_wells.csv.gz"
    csv_buf = io.StringIO()
    w = csv.writer(csv_buf, lineterminator="\n")
    w.writerow(["well_id", "api_well_number", "completion_name", "ym", "t_yr", "gas_mcf", "oil_bbl", "days_on_prod", "rate_mcfd"])
    w.writerows(panel_rows)
    with panel_gz.open("wb") as raw_f, gzip.GzipFile(
        filename="bsee_ogora_gas_wells.csv", mode="wb", fileobj=raw_f, mtime=0
    ) as gz:
        gz.write(csv_buf.getvalue().encode("utf-8"))

    # Write wells metadata (without raw t/q arrays to keep JSON concise)
    meta_out = []
    for item in selected_wells:
        meta_out.append({k: v for k, v in item.items() if k not in ("t", "q")})
    meta_path = DATA_DIR / "wells_meta.json"
    meta_path.write_text(json.dumps({
        "source": "U.S. Department of the Interior, Bureau of Safety and Environmental Enforcement (BSEE) OGOR-A (2016-2025)",
        "unit_of_observation": "Well-Completion (API_WELL_NUMBER + COMPLETION_NAME), distinct from Lease-level aggregation",
        "total_raw_records_parsed": total_raw_rows,
        "qualifying_well_completions": n_wells,
        "total_post_peak_obs": total_obs,
        "distinct_api_wells": len({m["api"] for m in meta_out}),
        "distinct_leases": len({m["lease"] for m in meta_out}),
        "primary_gas_count": sum(1 for m in meta_out if m["product_code"] == "G"),
        "associated_gas_oil_count": sum(1 for m in meta_out if m["product_code"] == "O"),
        "deepwater_count": sum(1 for m in meta_out if m["water_class"] == "deepwater"),
        "shelf_count": sum(1 for m in meta_out if m["water_class"] == "shelf"),
        "selection_criteria": {
            "years": f"{BSEE_YEARS[0]}-{BSEE_YEARS[-1]}",
            "min_post_peak_months": MIN_POST_PEAK_MONTHS,
            "max_post_peak_months": MAX_POST_PEAK_MONTHS,
            "min_peak_rate_mcfd": MIN_PEAK_RATE_MCFD,
            "rate_definition": "MON_G_PROD_VOL (MCF) / DAYS_ON_PROD = producing-day rate (MCF/day)",
            "d_min_yr": DEFAULT_D_MIN,
            "horizon_yr": DEFAULT_HORIZON,
        },
        "wells": meta_out,
    }, indent=2) + "\n", encoding="utf-8")

    # Write aligned monthly production vs FRED Henry Hub & WTI spot price series (2016-01..2025-12)
    price_rows = []
    for ym in sorted(monthly_agg.keys()):
        if not (201601 <= int(ym) <= 202512):
            continue
        ma = monthly_agg[ym]
        price_rows.append({
            "ym": ym,
            "gas_bcf": round(ma["gas_mcf"] / 1e6, 4),
            "oil_mmbbl": round(ma["oil_bbl"] / 1e6, 4),
            "active_gas_completions": ma["active_completions"],
            "shutin_primary_gas_completions": ma["shutin_completions"],
            "new_first_prod_completions": ma["new_first_prod"],
            "henry_hub_usd_mmbtu": hh_prices.get(ym),
            "wti_usd_bbl": wti_prices.get(ym),
        })
    price_path = DATA_DIR / "price_response_series.json"
    price_path.write_text(json.dumps({
        "sources": {
            "production": "BSEE OGOR-A (2016-2025)",
            "henry_hub": "FRED MHHNGSP (EIA Henry Hub Natural Gas Spot Price, Monthly, $/MMBtu)",
            "wti": "FRED MCOILWTICO (EIA Crude Oil Prices: WTI Cushing, Monthly, $/BBL)",
        },
        "latest_fred_mhhngsp_ym": max(hh_prices.keys()),
        "latest_fred_mhhngsp_val": hh_prices[max(hh_prices.keys())],
        "months": price_rows,
    }, indent=2) + "\n", encoding="utf-8")

    # Pin all committed files in immutable manifest.json
    pinned_files = [
        "data/arps_input.bin",
        "data/bsee_ogora_gas_wells.csv.gz",
        "data/wells_meta.json",
        "data/price_response_series.json",
        "data/fred_mhhngsp.csv",
        "data/fred_mcoilwtico.csv",
    ]
    manifest = {
        "schema_version": 1,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sources": {
            "bsee_ogora_schema": "https://www.data.bsee.gov/Main/HtmlPage.aspx?page=ogora",
            "bsee_ogora_years": f"{BSEE_YEARS[0]}-{BSEE_YEARS[-1]}",
            "fred_mhhngsp": FRED_MHHNGSP_URL,
            "fred_mcoilwtico": FRED_MCOILWTICO_URL,
        },
        "files": {
            rel: {
                "sha256": sha256_file(ROOT / rel),
                "bytes": (ROOT / rel).stat().st_size,
            }
            for rel in pinned_files
        },
        "upstream_raw_archives": raw_records,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Built real dataset: {n_wells} well-completions ({len({m['api'] for m in meta_out})} distinct API wells, {len({m['lease'] for m in meta_out})} leases), {total_obs} post-peak obs.")
    print(f"  Primary gas (G): {sum(1 for m in meta_out if m['product_code']=='G')}, Oil-associated gas (O): {sum(1 for m in meta_out if m['product_code']=='O')}")
    print(f"  Deepwater: {sum(1 for m in meta_out if m['water_class']=='deepwater')}, Shelf: {sum(1 for m in meta_out if m['water_class']=='shelf')}")
    print(f"  Binary input: {in_bin.stat().st_size:,} B, Panel CSV.GZ: {panel_gz.stat().st_size:,} B")


def verify_manifest() -> int:
    if not MANIFEST_PATH.exists():
        print(f"FAIL: missing manifest {MANIFEST_PATH}", file=sys.stderr)
        return 1
    try:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"FAIL: invalid JSON in {MANIFEST_PATH}: {exc}", file=sys.stderr)
        return 1
    files = manifest.get("files")
    if not isinstance(files, dict) or len(files) == 0:
        print("FAIL: manifest has empty or missing 'files' table", file=sys.stderr)
        return 1
    for rel, info in files.items():
        p = ROOT / rel
        if not p.exists():
            print(f"FAIL: missing pinned file {rel}", file=sys.stderr)
            return 1
        expected_sha = info.get("sha256", "")
        expected_bytes = info.get("bytes", -1)
        actual_sha = sha256_file(p)
        actual_bytes = p.stat().st_size
        if not expected_sha or actual_sha != expected_sha or actual_bytes != expected_bytes:
            print(
                f"FAIL: checksum/size mismatch for {rel}: "
                f"expected ({expected_sha[:12]}..., {expected_bytes} B), "
                f"got ({actual_sha[:12]}..., {actual_bytes} B)",
                file=sys.stderr,
            )
            return 1
    # Also verify any raw archive present locally matches upstream pin
    for rel, info in manifest.get("upstream_raw_archives", {}).items():
        p = ROOT / rel
        if p.exists():
            actual_sha = sha256_file(p)
            if actual_sha != info.get("sha256"):
                print(f"FAIL: raw archive mismatch for {rel}", file=sys.stderr)
                return 1
    print(f"PASS: verified {len(files)} pinned files against {MANIFEST_PATH.name}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="BSEE OGOR-A + FRED data fetcher and SHA-256 verifier.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--verify", action="store_true", help="Read-only SHA-256 verification against data/manifest.json (default)")
    group.add_argument("--fetch", action="store_true", help="Download (if missing) and rebuild derived files + manifest.json")
    parser.add_argument("--force", action="store_true", help="Re-download raw files even if present (with --fetch)")
    args = parser.parse_args()

    if args.fetch:
        fetch_and_build(force_download=args.force)
        return verify_manifest()
    return verify_manifest()


if __name__ == "__main__":
    raise SystemExit(main())
