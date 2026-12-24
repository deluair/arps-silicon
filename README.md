# arps-silicon

![arps-silicon header](assets/header.jpg)

Raw, Python-emitted **Apple Silicon AArch64+NEON** Mach-O static executable (**16,736 bytes**, zero `libc`/`libm` imports, `nm -u` empty) for batched **Arps (1945) Hyperbolic, Harmonic & Exponential Well Decline Curve Analysis (DCA)**, **Modified-Hyperbolic Estimated Ultimate Recovery (EUR)** with explicit terminal decline guard ($D_{\min}$), and **Production Depletion & Price-Responsiveness Analytics** across **2,623 real U.S. Federal BSEE OCS gas well-completions (2016–2025)**.

Every number and visual in this README is derived directly from [`data/benchmark_results.json`](data/benchmark_results.json) and primary-source public regulatory records pinned in [`data/manifest.json`](data/manifest.json).

---

## Key Results (Apple M4, Real BSEE OGOR-A 2016–2025 Microdata)

| Implementation | Binary Size | Live `CNTFRQ_EL0` | Median Compute (ms) | IQR (ms) | Throughput (NLLS fits/s) | Speedup vs Baseline |
|---|---:|---:|---:|---:|---:|---:|
| **`dist/arps_arm64`** (raw AArch64+NEON Mach-O, 0 imports) | **16,736 B** | 24,000,000 Hz | **196.751** | 2.022 | **66,657.9** | **1.00×** |
| **`baselines/c/arps_c_simd`** (`clang -O3`, `<arm_neon.h>`) | 50,552 B | 1,000,000,000 Hz | 208.465 | 1.333 | 62,912.4 | 1.06× faster |
| **`baselines/c/arps_c`** (`clang -O3 -fno-tree-vectorize -fno-slp-vectorize`) | 34,024 B | 1,000,000,000 Hz | 261.378 | 2.703 | 50,176.4 | **1.33× faster** |
| **`baselines/python/arps_oracle.py`** (`scipy.optimize.least_squares` TRF) | — | — | 21,195.27 | — | 618.8 | **107.7× faster** |

*Workload: **2,623** producing gas well-completions (**2,596** distinct API wells, **785** OCS leases), **156,531** post-peak monthly observations (24–120 months/well), **5 full NLLS solves per well** (3-start unconstrained hyperbolic $b \in [0, 2]$ + exponential $b=0$ + harmonic $b=1$ = **13,115 NLLS fits**, **291,819** Levenberg-Marquardt iterations) + analytical $3 \times 3$ Gauss-Newton standard errors + Modified-Hyperbolic 30-year & infinite-horizon EUR ($D_{\min} = 6\%/\text{yr}$). Native binaries timed over **9 interleaved repetitions** (after 1 warmup) with rotating order and overflow-safe integer `ns` conversion from each binary's live `CNTFRQ_EL0`.*

![arps-silicon benchmark and empirical decline curves](assets/arps_benchmark.png)

---

## Petroleum-Economics & Mathematical Specification

### 1. Arps (1945) Hyperbolic Rate & Cancellation-Free $b \to 0^+$ Limit
For initial producing-day rate $q_i > 0$ (`MCF/day`), initial nominal decline rate $D_i > 0$ ($\text{yr}^{-1}$), and hyperbolic exponent $b \in [0, 2.0]$ at elapsed post-peak time $t \ge 0$ (years), let $u = D_i t$ and $z = b u$:

$$q(t) = q_i (1 + b D_i t)^{-1/b} = q_i \exp\!\left(E(u, b)\right), \qquad E(u, b) = -\frac{\ln(1 + b u)}{b}$$

To eliminate catastrophic $0/0$ cancellation as $b \to 0^+$ (exponential limit) in both $q(t)$ and $\partial q / \partial b$, the kernel evaluates a **branch-free NEON `.2d`** selection (`fcmgt.2d` + `bsl.16b`) at $z = 0.05$:

- **$z \le 0.05$ (10-term Taylor series, $< 10^{-15}$ error):**
  $$E = -u \sum_{k=1}^{10} \frac{(-z)^{k-1}}{k}, \qquad \frac{\partial E}{\partial b} = \frac{u^2}{1 + z} \sum_{k=0}^{9} \frac{(-z)^k}{(k+1)(k+2)}$$
- **$z > 0.05$ (custom NEON `.2d` `ln_2d`):**
  $$E = -\frac{\ln(1 + z)}{b}, \qquad \frac{\partial E}{\partial b} = \frac{(1+z)\ln(1+z) - z}{b^2 (1 + z)}$$

With $g = \exp(E)$ via custom NEON `.2d` `exp_2d`, the analytical Jacobian is exact everywhere on $b \in [0, 2]$:

$$\frac{\partial q}{\partial q_i} = g(t), \qquad \frac{\partial q}{\partial D_i} = -\frac{q(t)\, t}{1 + z}, \qquad \frac{\partial q}{\partial b} = q(t)\frac{\partial E}{\partial b}$$

### 2. Modified-Hyperbolic Terminal Decline Guard ($D_{\min}$) & Exact EUR
Pure hyperbolic decline with $b \ge 1$ has mathematically **divergent** cumulative production ($\int_0^\infty q(t)\,dt = +\infty$). We enforce the Robertson (1988) / SPEE **Modified-Hyperbolic Terminal Decline Guard** ($D_{\min} = 0.06\text{ yr}^{-1}$, configurable in the binary header):

- Instantaneous decline rate $D(t) = D_i / (1 + b D_i t)$ switches smoothly ($C^1$-continuous in rate and slope) to exponential decline at rate $D_{\min}$ at switch year:
  $$t_s = \frac{D_i - D_{\min}}{b D_i D_{\min}} \quad (D_i > D_{\min},\; b > 0), \qquad q_s = q_i \left(\frac{D_{\min}}{D_i}\right)^{1/b}$$
- For flat/choke-constrained wells with $D_i \le D_{\min}$ (or $b = 0$), the terminal floor enforces $D_{\text{term}} = \max(D_i, D_{\min})$ from $t_s = 0$, guaranteeing physically bounded 30-year and infinite-horizon EUR across all $b \in [0, 2]$.
- The hyperbolic cumulative integral on $[0, t_h]$ ($t_h = \min(T, t_s)$) uses a single cancellation-free formulation covering $b \to 0^+$ and the harmonic seam $b \to 1$ simultaneously:
  $$I_h(t_h) = \frac{q_i L_b}{D_i}\,\phi\!\left((1 - b) L_b\right), \qquad L_b = \frac{\ln(1 + b D_i t_h)}{b}, \qquad \phi(w) = \frac{1 - e^{-w}}{w}$$
  with an 8-term Horner series for $\phi(w)$ when $|w| < 0.05$. Total 30-year EUR is $\text{EUR}_{30} = 365.25\,(I_h(t_h) + I_e)$ in `MCF`.

### 3. Batched KKT Active-Set Levenberg-Marquardt & Multi-Start Basin Sweep
Each well runs scale-invariant Marquardt-damped normal equations solved via **closed-form $3 \times 3$ Cholesky** ($L L^T$), with exact KKT active-set projection onto the reduced $2 \times 2$ $(q_i, D_i)$ system whenever $b$ is active at $0$ or $b_{\max}$ with an outward gradient. Multi-start tests three basins (log-linear `b=0.5`, high-transient `b=1.2`, steep-exponential `b=0.05`) plus fixed-exponential ($b=0$) and fixed-harmonic ($b=1$) models, followed by analytical $3 \times 3$ Gauss-Newton standard errors $\text{SE}_j = \sqrt{s^2 (J^T J)^{-1}_{jj}}$.

---

## Primary-Source Public Data & Empirical Findings

### Data Provenance (Zero Mock Data)
- **Well Production Microdata:** U.S. Department of the Interior, **Bureau of Safety and Environmental Enforcement (BSEE) OGOR-A** (`ogora2016delimit.zip`–`ogora2025delimit.zip`, 10 complete annual archives, **894,783** raw well-completion-month records; schema verified directly at `https://www.data.bsee.gov/Main/HtmlPage.aspx?page=ogora`).
- **Unit of Observation:** **Well-Completion** (`API_WELL_NUMBER + COMPLETION_NAME`), strictly finer than lease-level aggregation (**2,623** qualifying well-completions across **2,596** distinct API wells and **785** OCS leases; producing-day rate $q_k = \text{MON\_G\_PROD\_VOL (MCF)} / \text{DAYS\_ON\_PROD}$, post-peak window $24 \le N_w \le 120$ months, peak rate $\ge 10\text{ MCF/day}$).
- **Natural Gas & Crude Spot Prices:** **FRED `MHHNGSP`** (EIA Henry Hub Natural Gas Spot Price, Monthly, `$/MMBtu`, latest vintage `2026-11`: `$3.03/MMBtu`) and **FRED `MCOILWTICO`** (WTI Cushing, Monthly, `$/BBL`).
- **Immutable Verification:** All 6 committed data files and 10 upstream BSEE archive hashes are pinned in [`data/manifest.json`](data/manifest.json). `scripts/fetch_data.py` defaults to strictly read-only `--verify` and fails closed on empty/mismatched manifests.

### Empirical Decline & Reserve Distribution (2,623 OCS Gas Well-Completions)

| Cohort | Completions | Median $q_i$ (MCF/d) | Median $D_i$ ($\text{yr}^{-1}$) | Median $b$ | Share $b \ge 1$ | Median $R^2$ | Median $\text{EUR}_{30}$ (BCF) | Total $\text{EUR}_{30}$ (TCF) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **All Qualifying Completions** | **2,623** | **617.68** | **0.9698** | **1.6962** | **62.30%** (1,634) | **0.6175** | **0.6184** | **12.9637** |
| Primary Gas (`PRODUCT_CODE = G`) | 557 | 1,760.57 | 0.9056 | 1.1926 | 53.86% | 0.6924 | 1.7395 | 3.8656 |
| Oil-Associated Gas (`PRODUCT_CODE = O`) | 2,045 | 424.29 | 1.0084 | 1.8314 | 64.94% | 0.5931 | 0.4731 | 8.7911 |
| Deepwater OCS | 862 | 3,001.51 | 0.5163 | 1.2367 | 53.83% | 0.6971 | 5.0420 | 9.7628 |
| Shelf OCS | 1,761 | 287.69 | 1.4136 | 1.8364 | 66.44% | 0.5873 | 0.3418 | 3.2008 |

*Note: Primary Gas (`G`, 557) + Oil-Associated Gas (`O`, 2,045) excludes 21 completions carrying other/blank BSEE product codes that are included in All Qualifying Completions (2,623).*

- **Why the $D_{\min} = 6\%/\text{yr}$ Guard Matters:** **62.30%** (**1,634 / 2,623**) of real OCS gas completions fit $b \ge 1.0$ (where unguarded pure hyperbolic implies infinite ultimate recovery), and **1,700** wells hit the $D_{\min}$ terminal switch within 30 years (median switch year **$t_s = 8.29\text{ yr}$**). Applying $D_{\min} = 6\%/\text{yr}$ reduces aggregate 30-year portfolio EUR by **10.92%** (**14.5528 TCF** unguarded vs **12.9637 TCF** guarded; guarded infinite-horizon EUR is a physically bounded **14.5662 TCF**). By comparison, forced exponential ($b=0$) yields **10.8294 TCF** and forced harmonic ($b=1$, guarded) yields **14.6010 TCF**.
- **Multi-Start Basin Gain:** Alternate starts improved converged SSE on **150 / 2,623** wells (**5.72%**). Overall LM convergence rate: **2,405 / 2,623** (**91.69%**) within 80 iterations.
- **Henry Hub (`MHHNGSP`) Price-Responsiveness Cross-Check (120 months, 2016–2025, mean `$3.18`, range `$1.49`–`$8.81/MMBtu`):**
  - OCS gas output vs contemporaneous Henry Hub: Pearson $r = -0.1839$ ($p = 0.0444$) — structural offshore depletion dominates short-run gas-price swings because 78% of gas-producing completions are oil-driven associated gas (`PRODUCT_CODE = O`).
  - Shut-in primary gas completions (`DAYS_ON_PROD = 0`) vs Henry Hub: Spearman $\rho = -0.1706$ ($p = 0.0624$) — higher gas prices modestly correlate with fewer shut-in primary gas wells.
  - 3-month lagged Henry Hub vs new first-production completions: Spearman $\rho = +0.1035$ ($p = 0.2668$), reflecting multi-year offshore capital lead times.

---

## Hardened Verification & Accuracy Receipts

Run `bash scripts/verify.sh` to reproduce all 6 automated gates end-to-end:

1. **Mach-O & Disassembly Audit (`dist/arps_arm64`):** `16,736 B` ($\le 65,536\text{ B}$), `1,672` raw Python-emitted AArch64 instructions, `186` genuine NEON `.2d`/`.16b` instructions, `nm -u` empty (`rc=0`), valid ad-hoc `codesign -vvv`, full `otool -tvj` scan with **0** invalid opcodes, **0** `x18` references, and **0** reg-31 SP/XZR misuse.
2. **Shipped-Binary NEON ULP Audit:** Measured directly on `dist/arps_arm64` via `MODE_ULP_EXP` and `MODE_ULP_LN`:
   - `exp_2d`: **max 1 ULP** across `22,008` FP64 points spanning $[-707.5, 708.0]$
   - `ln_2d`: **max 2 ULP** across `22,007` FP64 points spanning $[10^{-300}, 10^{+300}]$
3. **Class A Exact Pointwise & EUR Oracle (`MODE_EVAL_JAC`):** Max relative error **`1.821e-14`** ($< 10^{-13}$) vs 50-digit `Decimal` across $b = 0$, $b = 10^{-9}$ (Taylor limit), $z = 0.05$ seam, $b = 1 \pm 10^{-5}$ (harmonic EUR seam), $b = 1.75$ ($D_{\min}$ guard), and $D_i \le D_{\min}$.
4. **Class B Converged NLLS Fits:**
   - Synthetic recovery vs independent SciPy TRF: **max relative error `1.880e-10`** ($< 10^{-8}$)
   - Stratified 100 real BSEE wells vs independent SciPy TRF (`ftol=1e-15`): **median 30-yr EUR error `2.000e-09`** ($< 10^{-8}$), **median SSE error `1.471e-16`**
   - Full 2,623-well cross-check `ARM64` vs `NEON-C`: **median relative difference `0.000e+00`** (bit-exact on >50% of converged wells), **p95 `5.532e-09`**
5. **Exact Deterministic Exit Codes & Security Guards (`0..7`):** **66 / 66** pass across `ARM64`, `NEON-C`, and `Scalar-C` — rejecting `NaN`, `+Inf`, `-Inf` (IEEE-754 exponent mask `0x7FF`), overflowed header/offset sizes, non-physical inputs, and **TOCTOU-free `(st_dev, st_ino)` input==output aliasing** (checked on the opened output fd *before* `ftruncate`, verified via both direct path and symlink with SHA-256 preservation of the input file).
6. **Manifest & Repo Hygiene:** Read-only fail-closed `data/manifest.json` verification, zero `.github/workflows` (local CI only), zero private paths or credentials.

---

## Reproducing Locally

```bash
# 1. Verify pinned primary-source data (read-only, offline)
python3 scripts/fetch_data.py --verify

# 2. Rebuild raw ARM64+NEON Mach-O + C baselines and run all 6 hardened gates
bash scripts/verify.sh

# 3. Re-run interleaved benchmarks & regenerate charts from data/benchmark_results.json
python3 scripts/benchmark.py
python3 scripts/generate_charts.py
```

---

## Scope, Limitations & Where We Lose

- **Unbounded EUR Without $D_{\min}$:** Pure Arps hyperbolic decline with $b \ge 1$ integrates to $+\infty$ as $t \to \infty$. On our BSEE cohort, 62.3% of completions fit $b \ge 1.0$. Any reserve estimate without an explicit terminal decline floor $D_{\min}$ (or economic limit rate $q_{\text{econ}}$) is physically invalid. Changing $D_{\min}$ (e.g., 5% vs 8%/yr) materially shifts 30-year EUR and should be sensitivity-tested per reservoir.
- **Transient vs Boundary-Dominated Flow:** Arps (1945) is strictly valid only under **boundary-dominated flow (BDF)** at constant bottomhole flowing pressure. Offshore deepwater completions and tight/fractured reservoirs often spend years in transient linear/bilinear flow or facility-constrained plateau, producing apparent $b > 1$ (and upper-bound pileup at $b = 2.0$, observed in 44.4% of completions here). Multi-segment models (e.g., Duong, stretched exponential SEPD, or analytical RTA) are preferred during early transient flow.
- **Real-Well Operational Discontinuities:** Monthly BSEE OGOR-A records include platform turnarounds, Gulf of Mexico hurricane shut-ins, choke management, gas-lift changes, workovers, and recompletions. Dividing `MON_G_PROD_VOL` by `DAYS_ON_PROD` mitigates partial-month shut-ins, but step-changes from workovers or multi-month flush production still degrade single-segment $R^2$ (median $R^2 = 0.618$; primary gas $0.692$).
- **Well-Completion vs Lease Reporting:** BSEE OGOR-A reports at the **well-completion** level (`API_WELL_NUMBER + COMPLETION_NAME`), avoiding lease-level commingling bias where new infill wells mask old-well decline. However, dual/commingled zones within a single completion string or allocation metering errors can still distort individual completion histories.
- **Where We Lose (Honest Systems Trade-offs):**
  - *Single-threaded only:* `dist/arps_arm64` runs on 1 Apple M4 core (~197 ms for 13,115 fits). A multi-threaded C/Rust implementation using `pthread`/GCD across all M4 performance cores would beat our single-core binary by 3–4× on large batches.
  - *Branch-free NEON vs Scalar-C on $b = 0$:* Because `eval_arps_vec2` stays branch-free by evaluating both the 10-term Taylor polynomial and `ln_2d` per `.2d` pair, Scalar-C's `if (z > 0.05)` skips `ln` completely during the fixed-exponential ($b = 0$) sweep and on `b = 0` wells. As a result, our speedup over Scalar-C is a modest **1.33×** (and **1.06×** over Clang `-O3` NEON-C), whereas pure hyperbolic workloads ($b > 0$) realize the full ~2× NEON advantage.
  - *Platform portability:* `dist/arps_arm64` targets macOS Apple Silicon ARM64 Mach-O exclusively (direct `svc #0x80` Darwin syscalls). Use `baselines/c/arps_c.c` for portable Linux/x86_64 execution.
  - *Tiny batches:* For $< 50$ wells, process startup + `mmap` (~3 ms) dominates compute time; in-process C/Python extensions avoid process-spawn overhead.

---

## License

MIT — Copyright (c) 2026 Md Deluair Hossen.
