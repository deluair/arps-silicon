#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "=== [1/6] Verify pinned primary-source data manifest (read-only, exact 6+10 set) ==="
python3 scripts/fetch_data.py --verify

echo "=== [2/6] Rebuild raw ARM64+NEON Mach-O & compile fair -O3 -mcpu=native C baselines ==="
python3 asm/build_arps_arm64.py
clang -O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize -Wall -Wextra -Werror baselines/c/arps_c.c -lm -o baselines/c/arps_c
clang -O3 -mcpu=native -Wall -Wextra -Werror baselines/c/arps_c_simd.c -lm -o baselines/c/arps_c_simd

echo "=== [3/6] Binary size, codesign & zero-import checks ==="
BIN_SIZE="$(stat -f%z dist/arps_arm64)"
echo "dist/arps_arm64 size: ${BIN_SIZE} bytes (limit: 65536)"
if [ "$BIN_SIZE" -gt 65536 ]; then
    echo "FAIL: dist/arps_arm64 exceeds 65,536 bytes" >&2
    exit 1
fi
codesign -vvv dist/arps_arm64
NM_OUT="$(nm -u dist/arps_arm64)"
if [ -n "$NM_OUT" ]; then
    echo "FAIL: nm -u is not empty: $NM_OUT" >&2
    exit 1
fi

echo "=== [4/6] Run full hardened test suite (Gates 1-6) ==="
python3 tests/test_arps.py

echo "=== [5/6] Verify benchmark receipt & generated chart assets ==="
python3 - <<'PY'
import hashlib, json
from pathlib import Path

root = Path(".")
bench = json.loads((root / "data" / "benchmark_results.json").read_text(encoding="utf-8"))
in_sha = hashlib.sha256((root / "data" / "arps_input.bin").read_bytes()).hexdigest()
assert bench["workload"]["input_sha256"] == in_sha, "benchmark_results.json input_sha256 stale"
arm_sha = hashlib.sha256((root / "dist" / "arps_arm64").read_bytes()).hexdigest()
assert bench["benchmarks"]["arm64_raw"]["binary_sha256"] == arm_sha, "benchmark_results.json binary_sha256 stale"
emp = bench["empirical_analytics"]
assert "initial_rate_qi_mcfd" in emp and "median" in emp["initial_rate_qi_mcfd"], "Missing median q_i receipt"
eur = emp["eur_30yr_modified_hyperbolic"]
for req_key in (
    "total_portfolio_eur30_tcf_converged",
    "total_portfolio_eur30_tcf_unconverged",
    "total_portfolio_eur30_tcf_uptime_adjusted_observed",
    "total_portfolio_eur30_tcf_uptime_adjusted_full_span",
):
    assert req_key in eur, f"Missing EUR receipt key: {req_key}"
for asset in ("assets/arps_benchmark.png", "assets/header.jpg"):
    p = root / asset
    assert p.exists() and p.stat().st_size > 10000, f"Missing or tiny asset: {asset}"
print(f"PASS: benchmark receipt & assets verified (binary sha256={arm_sha[:12]}...)")
PY

echo "=== [6/6] Repo hygiene & privacy audit (ALL tracked files, ZERO exemptions) ==="
if [ -d ".github/workflows" ]; then
    echo "FAIL: .github/workflows must not exist (local CI only)" >&2
    exit 1
fi
python3 - <<'PY'
import re
import subprocess
from pathlib import Path

root = Path(".")
tracked = subprocess.check_output(["git", "ls-files"], text=True).splitlines()
assert "scripts/verify.sh" in tracked, "verify.sh must be tracked and scanned"

# Build generic privacy/secret byte patterns programmatically so this scanner
# carries ZERO private identifiers and needs ZERO self-exemption.
slash = b"/"
at = b"@"
patterns = [
    (b"macos_home_path", slash + b"Users" + slash + rb"[a-zA-Z0-9._-]+"),
    (b"linux_home_path", slash + b"home" + slash + rb"[a-zA-Z0-9._-]+"),
    (b"personal_gmail", rb"[a-zA-Z0-9._%+-]+" + at + rb"gmail\.com"),
    (b"private_key_hdr", b"-----BEGIN " + rb"(RSA|OPENSSH|EC|PGP) PRIVATE KEY-----"),
    (b"gh_pat_token", b"gh" + rb"p_[A-Za-z0-9]{20,}"),
    (b"openai_key", b"sk" + rb"-[A-Za-z0-9]{24,}"),
]
compiled = [(name.decode(), re.compile(pat)) for name, pat in patterns]

checked = 0
for rel in tracked:
    p = root / rel
    if not p.is_file():
        continue
    raw = p.read_bytes()
    for name, rx in compiled:
        m = rx.search(raw)
        assert m is None, f"Privacy/hygiene violation ({name}) in {rel}: matched {m.group(0)!r}"
    checked += 1

print(f"PASS: zero-exemption privacy & hygiene scan clean across ALL {checked} tracked files (including verify.sh, assets/, dist/)")
PY

echo "=== ALL VERIFY.SH GATES PASSED 100% ==="
