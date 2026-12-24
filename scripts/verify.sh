#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "=== [1/6] Verify pinned primary-source data manifest (read-only) ==="
python3 scripts/fetch_data.py --verify

echo "=== [2/6] Rebuild raw ARM64+NEON Mach-O & compile matched C baselines ==="
python3 asm/build_arps_arm64.py
clang -O3 -fno-tree-vectorize -fno-slp-vectorize -Wall -Wextra baselines/c/arps_c.c -lm -o baselines/c/arps_c
clang -O3 -Wall -Wextra baselines/c/arps_c_simd.c -lm -o baselines/c/arps_c_simd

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
for asset in ("assets/arps_benchmark.png", "assets/header.jpg"):
    p = root / asset
    assert p.exists() and p.stat().st_size > 10000, f"Missing or tiny asset: {asset}"
print(f"PASS: benchmark receipt & assets verified (binary sha256={arm_sha[:12]}...)")
PY

echo "=== [6/6] Repo hygiene & privacy audit ==="
if [ -d ".github/workflows" ]; then
    echo "FAIL: .github/workflows must not exist (local CI only)" >&2
    exit 1
fi
python3 - <<'PY'
import re
from pathlib import Path

root = Path(".")
patterns = [
    r"/Users/",
    r"dotfiles",
    r"@gmail\.com",
    r"\b(mm4|dulalm5|dulalm4|agentbox2?|agentbox3)\b",
]
rx = re.compile("|".join(patterns))
checked = 0
for p in root.rglob("*"):
    if not p.is_file():
        continue
    rel = str(p.relative_to(root))
    if rel.startswith((".git/", "data/raw/", "assets/", "dist/")) or p.suffix in (".bin", ".gz", ".png", ".jpg", ".pyc"):
        continue
    if rel in ("baselines/c/arps_c", "baselines/c/arps_c_simd", "scripts/verify.sh"):
        continue
    txt = p.read_text(encoding="utf-8", errors="ignore")
    m = rx.search(txt)
    assert m is None, f"Privacy/hygiene violation in {rel}: matched {m.group(0)!r}"
    checked += 1
print(f"PASS: hygiene & privacy scan clean across {checked} text files, zero .github/workflows")
PY

echo "=== ALL VERIFY.SH GATES PASSED 100% ==="
