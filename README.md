# arps-silicon

![arps-silicon header](assets/header.jpg)

Raw, Python-emitted **Apple Silicon AArch64+NEON** Mach-O executable (**16,736 bytes**, zero `libc`/`libm` function calls, `nm -u` empty; loads minimal `LC_LOAD_DYLINKER` + `LC_LOAD_DYLIB` `/usr/lib/libSystem.B.dylib` headers required by Apple Silicon XNU/`dyld` and issues direct Darwin `svc #0x80` syscalls) for batched **Arps (1945) Hyperbolic, Harmonic & Exponential Well Decline Curve Analysis (DCA)**, **Modified-Hyperbolic Estimated Ultimate Recovery (EUR)** with explicit terminal decline guard ($D_{\min}$), and **Production Depletion & Price-Responsiveness Diagnostics** across **2,619 real U.S. Federal BSEE OCS gas well-completions (2016–2025)**.

Every number and visual in this README is derived directly from [`data/benchmark_results.json`](data/benchmark_results.json) and primary-source public regulatory records pinned in [`data/manifest.json`](data/manifest.json).

---

## Key Results (Apple M5 Max, Real BSEE OGOR-A 2016–2025 Microdata)

| Implementation | Binary Size | Build Flags | Live `CNTFRQ_EL0` | Median Compute (ms) | IQR (ms) | Throughput (NLLS fits/s) | Ratio vs ARM64 (`baseline / arm64`) |
|---|---:|---|---:|---:|---:|---:|---:|
| **`dist/arps_arm64`** (raw AArch64+NEON Mach-O, 0 imported symbols — published M5 Max) | **16,736 B** | Python Mach-O emitter | 24,000,000 Hz | **110.566** | 0.417 | **118,435.7** | **1.000×** |
| **`baselines/c/arps_c_simd`** *(original published 1×-unrolled C baseline, 9 reps)* | 50,680 B | `clang -O3 -mcpu=native` | 1,000,000,000 Hz | 139.415 | 0.558 | 93,928.0 | 1.261× *(handicapped; superseded below)* |
| **Fair-C Re-Audit (`baselines/c/arps_c_simd.c`, M5 Max, 7 interleaved reps vs `105.922 ms` ASM)** | **50,648 B** | `clang -O3 -mcpu=native -Wall -Wextra -Werror` | 1,000,000,000 Hz | **97.324** | — | **134,550.0** | **`0.919×` (`RECLASSIFIED_PARITY` / LLVM wins by 8.1%)** |
| **`baselines/c/arps_c`** (scalar C, 9 reps) | 34,152 B | `clang -O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize` | 1,000,000,000 Hz | 186.554 | 0.718 | 70,194.1 | 1.69× slower |
| **`baselines/python/arps_oracle.py`** (`scipy.optimize.least_squares` TRF, 1 rep) | — | SciPy TRF | — | 16,203.25 | — | 808.2 | 146.5× slower |

*Workload: **2,619** producing gas well-completions (**2,592** distinct API wells, **784** OCS leases), **156,324** post-peak monthly observations (24–120 months/well across **180,669** span months), **5 full NLLS solves per well** (3-start box-constrained hyperbolic $b \in [0, 2]$ + exponential $b=0$ + harmonic $b=1$ = **13,095 NLLS fits**, **190,359** Levenberg-Marquardt iterations; **2,609 / 2,619 = 99.62%** converged identically across all three native binaries) + analytical $3 \times 3$ Gauss-Newton standard errors + Modified-Hyperbolic 30-year & infinite-horizon EUR ($D_{\min} = 6\%/\text{yr}$). All three native binaries run **identical output-page zero-fill/pre-touch before the timer**, **identical full post-compute IEEE-754 `0x7FF` output finiteness scans**, and interleaved repetitions (after 1 warmup) with rotating execution order and overflow-safe integer `ns` conversion from each binary's live `CNTFRQ_EL0`. SciPy TRF is timed over **1 full measured repetition** (zero extrapolation). **Fair-C Remediation Notice:** The original `1.261×` figure (`110.566 ms` vs `139.415 ms`, reflected in `assets/arps_benchmark.png`) compared 2×/3×-unrolled ASM against a 1×-unrolled, per-iteration-masked C baseline; matching the unroll width and normal-domain `ln(1+z)` in `baselines/c/arps_c_simd.c` (strict IEEE-754, zero `-ffast-math`, zero inline compute asm) flips the result to **`0.919×`** on M5 Max (`97.324 ms` vs `105.922 ms` ASM; original C `133.566 ms` = `1.261×`) and **`0.981×`** live on Apple M4 (`128.622 ms` vs `131.135 ms` ASM; original C `177.296 ms` = `1.352×`). See full analysis below.*

![arps-silicon benchmark and empirical decline curves](assets/arps_benchmark.png)

---

## Petroleum-Economics & Mathematical Specification

### 1. Arps (1945) Hyperbolic Rate & Cancellation-Free $b \to 0^+$ Limit
For initial producing-day rate $q_i > 0$ (`MCF/day`), initial nominal decline rate $D_i > 0$ ($\text{yr}^{-1}$), and hyperbolic exponent $b \in [0, 2.0]$ at elapsed post-peak time $t \ge 0$ (years), let $u = D_i t$ and $z = b u$:

$$q(t) = q_i (1 + b D_i t)^{-1/b} = q_i \exp\!\left(E(u, b)\right), \qquad E(u, b) = -\frac{\ln(1 + b u)}{b}$$

To eliminate catastrophic $0/0$ cancellation as $b \to 0^+$ (exponential limit) in both $q(t)$ and $\partial q / \partial b$, the kernel evaluates a **branch-free NEON `.2d`** selection (`fcmgt.2d` + `bsl.16b`) at $z = 0.05$:

- **$z \le 0.05$ (10-term Taylor series, $\le 9 \times 10^{-15}$ truncation error at $z = 0.05$):**
  $$E = -u \sum_{k=1}^{10} \frac{(-z)^{k-1}}{k}, \qquad \frac{\partial E}{\partial b} = \frac{u^2}{1 + z} \sum_{k=0}^{9} \frac{(-z)^k}{(k+1)(k+2)}$$
- **$z > 0.05$ (custom subnormal-safe NEON `.2d` `ln_2d`):**
  $$E = -\frac{\ln(1 + z)}{b}, \qquad \frac{\partial E}{\partial b} = \frac{(1+z)\ln(1+z) - z}{b^2 (1 + z)}$$

With $g = \exp(E)$ via custom split-$k$ NEON `.2d` `exp_2d`, the analytical Jacobian is exact everywhere on $b \in [0, 2]$:

$$\frac{\partial q}{\partial q_i} = g(t), \qquad \frac{\partial q}{\partial D_i} = -\frac{q(t)\, t}{1 + z}, \qquad \frac{\partial q}{\partial b} = q(t)\frac{\partial E}{\partial b}$$

### 2. Modified-Hyperbolic Terminal Decline Guard ($D_{\min}$) & Exact EUR
Pure hyperbolic decline with $b \ge 1$ has mathematically **divergent** cumulative production ($\int_0^\infty q(t)\,dt = +\infty$). We enforce the Robertson (1988) / SPEE **Modified-Hyperbolic Terminal Decline Guard** ($D_{\min} = 0.06\text{ yr}^{-1}$, configurable in the binary header):

- Instantaneous decline rate $D(t) = D_i / (1 + b D_i t)$ switches smoothly ($C^1$-continuous in rate and slope) to exponential decline at rate $D_{\min}$ at switch year:
  $$t_s = \frac{D_i - D_{\min}}{b D_i D_{\min}} \quad (D_i > D_{\min},\; b > 10^{-15}), \qquad q_s = q_i \left(\frac{D_{\min}}{D_i}\right)^{1/b}$$
- For exact exponential decline ($b \le 10^{-15}$) or flat/choke-constrained wells with $D_i \le D_{\min}$, the terminal floor enforces $D_{\text{term}} = \max(D_i, D_{\min})$ from $t_s = 0$, while keeping the full $O(b)$ Taylor hyperbolic integral for all $b > 10^{-15}$ (including $b = 10^{-12}$ and $b = 10^{-9}$, verified to $< 10^{-13}$ against independent 65-digit `Decimal` closed-form integration).
- The hyperbolic cumulative integral on $[0, t_h]$ ($t_h = \min(T, t_s)$) uses a single cancellation-free formulation covering $b \to 0^+$ and the harmonic seam $b \to 1$ simultaneously:
  $$I_h(t_h) = \frac{q_i L_b}{D_i}\,\phi\!\left((1 - b) L_b\right), \qquad L_b = \frac{\ln(1 + b D_i t_h)}{b}, \qquad \phi(w) = \frac{1 - e^{-w}}{w}$$
  with an 8-term Horner series for $\phi(w)$ when $|w| < 0.05$. Idealized full-uptime 30-year EUR is $\text{EUR}_{30}^{\text{full}} = 365.25\,(I_h(t_h) + I_e)$ in `MCF`; see below for empirical uptime-adjusted EUR.

### 3. Full 3-Variable Box KKT Active-Set Levenberg-Marquardt & True Stationarity Convergence
Each well solves box-constrained NLLS over $q_i \in [\max(10^{-9}, 10^{-6} q_0), 100 q_0]$, $D_i \in [10^{-5}, 50.0]$, $b \in [0, b_{\max}]$ via scale-invariant Marquardt-damped normal equations and **closed-form $3 \times 3$ Cholesky** ($L L^T$), projecting **all three variables** onto active box constraints whenever a variable sits on a bound with an outward gradient. Convergence requires true KKT first-order stationarity via the dimensionless **Bates-Watts (1981) orthogonality cosine** $\max_{j \text{ free}} |J_j^T r| / (\|J_j\|\|r\|) < 10^{-8}$ (corresponding to $\Delta\text{SSE}/\text{SSE} < 10^{-16}$, machine epsilon) or exact machine-zero residual; damping exhaustion ($\lambda > 10^{12}$) never declares convergence unless stationarity is verified ($< 10^{-6}$). All FP comparisons use ordered NaN-rejecting branches (`b.pl`/`b.mi`/`b.ls` in ARM64) matching IEEE-754 C semantics.

---

## Primary-Source Public Data & Empirical Findings

### Data Provenance & Calendar-Day Hygiene (Zero Mock Data)
- **Well Production Microdata:** U.S. Department of the Interior, **Bureau of Safety and Environmental Enforcement (BSEE) OGOR-A** (`ogora2016delimit.zip`–`ogora2025delimit.zip`, 10 complete annual archives, **894,783** raw well-completion-month records; schema verified at `https://www.data.bsee.gov/Main/HtmlPage.aspx?page=ogora`).
- **Unit of Observation & Exact Calendar-Day Denominators:** **Well-Completion** (`API_WELL_NUMBER + COMPLETION_NAME`), finer than lease-level aggregation (**2,619** qualifying well-completions across **2,592** distinct API wells and **784** OCS leases; post-peak window $24 \le N_w \le 120$ months, peak rate $\ge 10\text{ MCF/day}$). Concurrent multi-interval records (`PROD_INTERVAL_CD`) within the same `(API, completion, YYYYMM)` sum gas/oil volumes and deduplicate producing days via `min(calendar.monthrange(year, month)[1], max(days))`, guaranteeing **0 impossible producing-day denominators** across all **156,324** panel rows.
- **Natural Gas & Crude Spot Prices:** **FRED `MHHNGSP`** (EIA Henry Hub Natural Gas Spot Price, Monthly, `$/MMBtu`, latest vintage `2026-11`: `$3.03/MMBtu`) and **FRED `MCOILWTICO`** (WTI Cushing, Monthly, `$/BBL`).
- **Immutable Exact-Set Verification:** All **6** derived/FRED data files and **10** raw BSEE archive hashes are pinned in [`data/manifest.json`](data/manifest.json). `scripts/fetch_data.py` defaults to strictly read-only `--verify` enforcing the exact 6-file + 10-archive key set in `manifest.json` (verifying all 6 committed files on disk and verifying all 10 raw BSEE archives on disk whenever gitignored `data/raw/` is present or `--require-raw` is passed; failing closed on omissions, extra keys, or tampered files); `--fetch` compares existing archives against prior pinned SHA-256 hashes before rebuilding.

### Empirical Decline & Reserve Distribution (Converged Cohort: 2,609 / 2,619 Completions = 99.62%)

All medians and subgroup totals below report **converged fits only** (**2,609** completions); the **10** unconverged completions (`0.38%`) are reported separately (**0.0604 TCF** idealized 30-yr EUR / **0.0703 TCF** infinite-horizon EUR) and never mixed silently into converged totals.

| Cohort (Converged / Total) | Median $q_i$ (MCF/d) | Median $D_i$ ($\text{yr}^{-1}$) | Median $b$ | Share $b \ge 1$ | Median $R^2$ | Median $\text{EUR}_{30}^{\text{full}}$ (BCF) | Full-Uptime $\text{EUR}_{30}$ (TCF) | Uptime-Adj. Obs. $\text{EUR}_{30}$ (TCF) | Uptime-Adj. Span $\text{EUR}_{30}$ (TCF) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **All Converged (2,609 / 2,619)** | **626.85** | **0.9742** | **1.6975** | **62.44%** (1,629) | **0.6188** | **0.6207** | **12.8194** | **11.3445** | **10.4693** |
| Primary Gas (`PRODUCT_CODE = G`, 551 / 554) | 1,760.57 | 0.9196 | 1.1926 | 53.72% | 0.6993 | 1.6620 | 3.7833 | 3.2691 | 2.8979 |
| Oil-Associated Gas (`PRODUCT_CODE = O`, 2,037 / 2,044) | 432.27 | 1.0123 | 1.8314 | 65.14% | 0.5932 | 0.4731 | 8.7292 | 7.8046 | 7.3106 |
| Deepwater Area-Prefix Proxy (858 / 861) | 3,006.45 | 0.5163 | 1.2342 | 53.85% | 0.6981 | 5.0420 | 9.7066 | 8.6161 | 7.9820 |
| Shelf Area-Prefix Proxy (1,751 / 1,758) | 288.82 | 1.4456 | 1.8329 | 66.65% | 0.5879 | 0.3431 | 3.1128 | 2.7285 | 2.4872 |

*Notes: (1) Primary Gas (`G`, 554) + Oil-Associated Gas (`O`, 2,044) excludes 21 completions carrying other/blank BSEE product codes that are included in All Qualifying Completions (2,619). (2) Deepwater vs Shelf is classified by **OCS area-prefix proxy** (`DEEPWATER_AREAS = {AC, AT, DC, EB, EW, GB, GC, KC, LL, LU, MC, NG, NH, VK, WR}`), not measured bathymetric water depth. (3) Unconverged 10 completions add `0.0604 TCF` idealized full-uptime (`12.8799 TCF` all-well total; `11.3988 TCF` observed-uptime / `10.5206 TCF` full-span uptime).*

- **Full-Uptime Idealized EUR vs Empirical Uptime-Adjusted EUR (Critical Econometric Disclosure):** Because monthly rates are defined per *producing day* ($q_k = \text{gas} / \text{days\_on\_prod}$), integrating $q(t)$ over `365.25` calendar days/year yields an **idealized 100%-uptime EUR** (**12.8194 TCF** converged). On the observed BSEE panel, aggregate producing days equal **85.56%** of calendar days within active months (so the 100%-uptime convention overstates actual observed gas by **+10.86%** in aggregate and **+12.17%** at the median well, with **513** wells exceeding 25%), and only **156,324 / 180,669 (86.53%)** of well-span months report positive gas (**74.03%** producing days / full calendar span). Weighting each well's 30-year EUR by its historical observed-month uptime reduces converged portfolio EUR by **11.51%** to **11.3445 TCF**; weighting by full-span uptime (incorporating missing-month shut-in gaps) reduces it by **18.33%** to **10.4693 TCF**.
- **Why the $D_{\min} = 6\%/\text{yr}$ Guard Matters:** **62.44%** (**1,629 / 2,609**) of converged completions fit $b \ge 1.0$, and **1,686** hit the $D_{\min}$ terminal switch within 30 years (median switch year **$t_s = 8.29\text{ yr}$**). Applying $D_{\min} = 6\%/\text{yr}$ reduces converged idealized 30-year portfolio EUR by **10.92%** (**14.3908 TCF** unguarded vs **12.8194 TCF** guarded; guarded infinite-horizon EUR is **14.3965 TCF**). By comparison, forced exponential ($b=0$) yields **10.7276 TCF** and forced guarded harmonic ($b=1$) yields **14.4840 TCF**. Multi-start alternate basins improved **30** wells overall (**25** converged, `0.96%`). On **69** converged completions, modeled post-peak $\text{EUR}_\infty$ falls below already-recorded cumulative post-peak production due to late-life workover/flush spikes or sharp initial decline.
- **Henry Hub (`MHHNGSP`) Descriptive Time-Series Diagnostics (120 months, 2016–2025, mean `$3.18`, range `$1.49`–`$8.81/MMBtu`):**
  - Both monthly series are strongly persistent (lag-1 autocorrelations: Henry Hub **$0.8829$**, BSEE OCS gas **$0.8742$**, shut-in primary gas completions **$0.9948$**), so raw-level correlations ($r = -0.1839$ for gas, Spearman $\rho = -0.1727$ for shut-ins) are descriptive only and do not support naive level p-values or causal claims.
  - Using **first-differenced OLS with Newey-West (1987) Bartlett-kernel HAC standard errors** ($\text{lag} = 4$, $n = 119$ monthly changes):
    - $\Delta\text{OCS Gas (BCF)}$ on $\Delta\text{Henry Hub (\$/MMBtu)}$: Pearson $r = -0.1233$, slope $= -1.4680$ (HAC SE $= 0.8644$, $t = -1.70$, $p = 0.0894$); in log differences ($\Delta\ln\text{Gas}$ on $\Delta\ln\text{HH}$): elasticity $= -0.0948$ (HAC SE $= 0.0602$, $t = -1.58$, $p = 0.1150$).
    - $\Delta\text{Shut-in Primary Gas Completions}$ on $\Delta\text{Henry Hub}$: Spearman $\rho = -0.0206$, slope $= +2.4766$ (HAC SE $= 3.5748$, $t = +0.69$, $p = 0.4884$).
  - None of the first-differenced HAC slopes is statistically significant at 5%, consistent with short-run offshore output being dominated by reservoir depletion, facility turnarounds, and oil-associated gas coproduction (`78%` `PRODUCT_CODE = O`). Lease-level `FIRST_PROD_DATE` is intentionally omitted from monthly completion counts because BSEE defines it at lease rather than completion level.

---

## Hardened Verification & Accuracy Receipts

Run `bash scripts/verify.sh` (or `pytest`) to reproduce all 6 automated gates end-to-end:

1. **Mach-O & Operand-Aware Disassembly Audit (`dist/arps_arm64`):** `16,736 B` ($\le 65,536\text{ B}$), `2,552` raw Python-emitted AArch64 instructions, **`760`** genuine NEON `.2d`/`.16b` instructions (inlined 2×-unrolled 4-obs/iter `eval_normals` and 3×-unrolled 6-obs/iter `eval_sse_only` with post-index `LDP Q`), `nm -u` empty (`rc=0`), valid ad-hoc `codesign -vvv`, full `otool -tvj` scan with **0** invalid opcodes, **0** `x18`/`w18` references, and **0** `SP`/`XZR`/`WZR` operand violations.
2. **Shipped-Binary NEON ULP Audit (All 3 Binaries, incl. Subnormals & `709.5`):** Measured directly via `MODE_ULP_EXP` and `MODE_ULP_LN`:
   - `exp_2d` (split-$k$, NaN-propagating `fmax`/`fmin` on $[-747, 710]$): **max 1 ULP** across `24,014` FP64 points spanning subnormal `-745.0` (`5e-324`), `[-700, 700]`, and `709.5` (`1.35499e308`); inputs $\ge 709.7828$ (e.g. `1000.0`) naturally overflow to `+Inf` and trigger exit `7`.
   - `ln_2d` (branchless $2^{54}$ subnormal normalization): **max 2 ULP** across `22,016` FP64 points including subnormals `5e-324` (`-744.440072`) and `1e-310` (`-713.801379`) up to `1e308`.
3. **Class A Exact Pointwise & EUR Oracle (`MODE_EVAL_JAC`):** Max relative error **`1.821e-14`** ($< 10^{-13}$) vs **true independent 65-digit `Decimal` closed-form formulas** across $b = 0$, $b = 10^{-12}$, $b = 10^{-9}$ (`EUR₃₀ = 842884.613363 MCF`), $z = 0.05$ seam, $b = 1 \pm 10^{-5}$ (harmonic EUR seam), $b = 1.75$ ($D_{\min}$ guard), and $D_i \le D_{\min}$.
4. **Class B Converged NLLS Fits (Zero Disagreement Filtering):**
   - Synthetic recovery vs independent SciPy TRF: **max relative error `3.242e-09`** ($< 10^{-8}$), 5/5 converged.
   - **All 100 / 100** stratified real BSEE wells vs independent SciPy TRF (`ftol=1e-15`, zero wells dropped): **0 / 100** SciPy SSE wins, **median 30-yr EUR error `3.019e-09`** (p95 **`2.781e-08`**), **median SSE error `1.567e-16`**.
   - Full **2,609**-well mutually converged cross-check: `ARM64` vs fair algorithm-matched `NEON-C` median **`0.000e+00`** (p95 **`9.768e-10`**, **760 / 2,609** bit-exact across cols 0–19; original 1×-unrolled `NEON-C` p95 `1.848e-09`, 675 / 2,609 bit-exact); `ARM64` vs `Scalar-C` median **`1.814e-16`** (p95 **`1.709e-08`**).
   - BSEE panel calendar-day integrity: **0 / 156,324** rows exceed `calendar.monthrange(year, month)[1]`.
5. **Exact Deterministic Exit Codes & Security Guards (`0..7`):** **81 / 81** pass (`27` cases × `3` binaries) — private anonymous `MAP_PRIVATE | MAP_ANON` `read()`-loop input snapshot (immune to concurrent file writes / SIGBUS truncation), contiguous non-overlapping observation descriptor validation, output zero-fill before compute, **post-compute IEEE-754 `0x7FF` output finiteness guard** (rejecting `qi = 1e308`, rates `~1e200`, and `exp(1000)` with exact exit `7`), checked `munmap`/`close` return codes, and TOCTOU-free `(st_dev, st_ino)` input==output aliasing guard (direct path and symlink, SHA-256 preserved).
6. **Manifest & Zero-Exemption Hygiene Audit:** Exact 6-file + 10-archive read-only fail-closed `data/manifest.json` verification, zero `.github/workflows` (local CI only), and zero-exemption privacy/secret scan across **all** tracked files (including `scripts/verify.sh`, `assets/`, and `dist/`).

---

## Reproducing Locally

```bash
# 1. Verify pinned primary-source data (read-only, offline, exact 6+10 set)
python3 scripts/fetch_data.py --verify

# 2. Rebuild raw ARM64+NEON Mach-O + fair -O3 -mcpu=native C baselines & run all 6 gates
bash scripts/verify.sh

# 3. Re-run interleaved benchmarks & regenerate charts from data/benchmark_results.json
python3 scripts/benchmark.py
python3 scripts/generate_charts.py
```

---

## Scope, Limitations & Where We Lose

- **Left-Censoring & Pre-Peak Output Exclusion:** Because the BSEE window starts in January 2016, **2,086 / 2,619 (79.65%)** qualifying completions belong to leases whose `FIRST_PROD_DATE` precedes 2016, and **222** record their observed peak in `201601`. For those completions, fitted $(q_i, D_i, b)$ describe a late-life segment rather than initial reservoir life, and post-peak EUR excludes all pre-peak production.
- **Peak-Month Spike Sensitivity:** Selecting $t = 0$ at the single highest monthly rate is sensitive to flush production or short-day denominator noise: the median peak rate is **1.296×** the next observed month, and **958 / 2,619** completions exceed **1.5×**, which can push fitted $D_i$ and $b$ upward.
- **Boundary Pileup & Invalid $3 \times 3$ SEs at $b \in \{0, 2\}$:** Exact box-boundary fits occur at $b = 2.0$ in **44.31%** (**1,156 / 2,609**; `44.54%` with $b \ge 1.99$) and at $b = 0.0$ in **20.93%** (**546 / 2,609**; `21.04%` with $b \le 0.01$). Standard unconstrained $3 \times 3$ Gauss-Newton standard errors $\sqrt{s^2 (J^T J)^{-1}_{jj}}$ are **not statistically valid** on active boundary constraints; only **34.42%** of converged completions lie strictly in the interior $b \in (0.01, 1.99)$ where 3×3 asymptotic SEs apply.
- **Unbounded EUR Without $D_{\min}$ & Uptime Sensitivity:** Pure Arps hyperbolic decline with $b \ge 1$ integrates to $+\infty$ as $t \to \infty$ (**62.44%** of converged completions here). Changing $D_{\min}$ (e.g., 5% vs 8%/yr) or uptime assumptions (`12.82 TCF` full-uptime vs `11.34 TCF` observed-uptime vs `10.47 TCF` full-span uptime) materially shifts reserve estimates and must be sensitivity-tested per reservoir.
- **Transient vs Boundary-Dominated Flow & Operational Discontinuities:** Arps (1945) is strictly valid only under boundary-dominated flow at constant flowing pressure. Deepwater transient flow, hurricane shut-ins, choke changes, gas-lift changes, and workovers degrade single-segment $R^2$ (median `0.619`; primary gas `0.699`).
- **Where We Lose (Honest Systems Trade-offs):**
  - *Single-threaded only:* `dist/arps_arm64` runs on 1 Apple Silicon core (~110.6 ms for 13,095 fits). A multi-threaded C/Rust implementation using `pthread`/GCD scales across performance cores on large batches.
  - *Platform portability:* `dist/arps_arm64` targets macOS Apple Silicon ARM64 Mach-O exclusively (direct `svc #0x80` Darwin syscalls). Use `baselines/c/arps_c.c` for portable Linux/x86_64 execution.
  - *Tiny batches:* For $< 50$ wells, process startup + `mmap`/read (~3–4 ms) dominates compute time; in-process C/Python extensions avoid process-spawn overhead.

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (arps-silicon — Reclassified `RECLASSIFIED_PARITY` / `LLVM_WINS`):** **No for pure speed — fair algorithm-matched `-O3 -mcpu=native` NEON-C / LLVM beats hand-emitted ARM64 (`0.919×` on Apple M5 Max: `97.32 ms` vs `105.92 ms`; `0.981×` on Apple M4: `128.62 ms` vs `131.14 ms`) under strict IEEE-754 semantics with zero `-ffast-math` and zero inline compute assembly.** The originally published `+26.1%` (`1.261×`) result (`110.57 ms` vs `139.42 ms`) was an **algorithmic & unroll-ILP baseline handicap (`ALGORITHMIC_UNROLL_ILP_AND_MASK_ASYMMETRY`)**, not an LLVM register-spill failure. Specifically, the prior metadata claim of "fusing 4-well NEON exp/ln" was inaccurate: `asm/build_arps_arm64.py` solves **1 well at a time** using 2×-unrolled (4 obs/iter, dual-interleaved A/B) `eval_normals`, 3×-unrolled (6 obs/iter, triple-interleaved A/B/C) `eval_sse_only`, zero in-loop masking/branches, and normal-domain `ln(1+z)` (`1 + b D_i t >= 1.0`). Original `baselines/c/arps_c_simd.c` ran 1×-unrolled (2 obs/iter) loops with an `if (k + 1 < n_obs)` branch + 4 `vmask` vector multiplies every iteration and dead `2^54` subnormal normalization inside `ln(1+z)`. Matching ASM's unroll factor, normal-domain `neon_ln_ge1_2d()`, `restrict` pointers, and out-of-loop branchless tail handling in `baselines/c/arps_c_simd.c` flips the ratio to LLVM's favor while preserving `146.5×` over SciPy and tightening bit-exact parity (`760 / 2,609` bit-exact converged wells). For production deployment, zero-dependency Rust (`std::arch::aarch64`) or C (`<arm_neon.h>`) is strictly preferable; raw ARM64 Mach-O remains valuable here solely for zero-import binary minimalism (`16,736 B`, `nm -u` empty) and direct instruction-level verification.

| Comparison Dimension | Raw ARM64+NEON (`dist/arps_arm64`) | Matched NEON-C / LLVM (`-O3 -mcpu=native`) | Scalar-C (`-O3` no-vec) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Original Published Run** *(M5 Max, 9 reps; 1×-unrolled handicapped C — kept transparently)* | `110.57 ms` (`1.000×`) | `139.42 ms` (`1.261×` — prior 1×-unrolled `arps_c_simd.c`) | `186.55 ms` (`1.69×`) | 16,203.25 ms (`146.5×` vs SciPy TRF) |
| **Fair-C Re-Audit (Track 5, M5 Max, 7 interleaved reps)** *(verdict: **`RECLASSIFIED_PARITY`** / `LLVM_WINS`)* | `105.92 ms` (`1.000×`) | **`97.32 ms` (`0.919×`; LLVM 8.1% faster)** *(live `orig_c_simd`: `133.57 ms`, `1.261×`)* | — | — |
| **Post-Remediation Shipped `arps_c_simd.c` (Apple M4, 9 interleaved reps)** | `131.14 ms` (`1.000×`) | **`128.62 ms` (`0.981×`; LLVM 1.9% faster)** *(live `orig_c_simd`: `177.30 ms`, `1.352×`)* | `228.26 ms` (`1.74×`) | — |
| **Fair-C vs ARM64 Parity (all 2,619 wells / 62,856 doubles)** | Reference (`2,609` converged) | `int_fields_exact=true`, `0` NaN mismatches; M5 Max `qi max_abs=7.44e-04`, `b max_abs=2.37e-06` (tighter than orig `6.68e-06`), `eur_h max_abs=17.84` (~4e-6 rel), `eur_i max_abs=43.14` (~4e-6 rel; `max_rel=1.00` on near-zero/boundary field, matching orig `0.77`); shipped M4 `med_rel=0.00e+00`, `p95_rel=9.77e-10`, **`760 / 2,609` bit-exact** | `med_rel=1.81e-16`, `p95_rel=1.71e-08` | `med EUR=3.02e-09` (100/100 stratified) |
| **Binary Footprint & Imports** | **`16,736 B`**, `760` NEON `.2d`/`.16b` insns (`2,552` total), **`0` libc/libm imports** | `50,648 B` fair (`50,680 B` orig; `clang`/LLVM, same backend as `rustc`) | `34,152 B` (`libm`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` matched NEON-C baselines):* raw published numbers showed a `1.005×` median (`1.025×` geomean, `9` claims `>= 1.20×`). After live Track 5 fair algorithm-matched `-O3 -mcpu=native` re-audits of all `9` prior `ARM64_CLEAR_WIN` claims (strict IEEE-754, zero `-ffast-math`, zero inline compute asm), **`0 / 9` survived above `1.05×`**, moving the `n = 62` suite median to **`0.990×`**, geomean to **`0.957×`**, IQR to **`[0.910×, 1.030×]`** (`0` clear wins `>= 1.20×`, `10` unaudited modest wins `1.10×–1.19×`, `28` ties `0.95×–1.09×`, `24` LLVM wins `< 0.95×`). Across the program, **nearly 100% of the 50×–150×+ speedup over Python/SciPy comes from leaving interpreted runtimes, redesigning algorithms, and writing explicit 128-bit NEON vectorization** — all of which LLVM (C/Rust) captures with full portability and often outperforms hand-emitted assembly.

---

## License

MIT — Copyright (c) 2026 Md Deluair Hossen.
