# BW-BPP1D-PRISM: Pure C++20 Exact L2/DFF Bounds, Gilmore-Gomory Column-Generation Diving & Bitset HI_BP / GGA-CGT Across All 188 Official OR-Library Falkenauer & Hard28 Benchmarks

**License:** CC-BY-4.0 | **Verification Status:** 100% Exact Packing Verified (`188/188` Deep + `752/752` Ablation = `940/940` Persisted `.bpp1d.json` Certificates, `0` Missing/Duplicate Items, `0` Capacity Violations, `0` Drift, `188/188` Valid Integer `L2/DFF` Lower Bounds, Zero External LP/MIP Libraries)

## 1. Executive Summary

We present **BW-BPP1D-PRISM**, a 100% pure clean-room native C++20/OpenMP solver (zero external LP/MIP libraries, zero OPT inputs, strictly blind CLI) for the **One-Dimensional Bin Packing Problem (1D-BPP)** fusing exact integer `L_1/L_2/DFF` lower bounds, Martello-Toth exact dominance presolve, `MBS'` zero-slack subset-sum packing, bitset `HI_BP` 2-bin/3-bin overload-diffusion, Quiroz-Castellanos `GGA-CGT` with Falkenauer exact `RP`, convex-fill Weight-Annealing SA, and a native C++20 Revised-Simplex **Gilmore-Gomory Column-Generation LP + Slack-Budget Residual Diving** engine (with persistent warm-start column pool and exact bounded 0-1 knapsack pricing DP). Evaluated across **ALL `188` canonical official benchmarks** (`160` OR-Library Falkenauer `binpack1..8.txt` [`u120..u1000` + exact lossless-scaled `t60..t501` triplets] + `28` canonical Schoenfield `Hard28` instances from Delorme-Iori-Martello `BPPLIB`, all `188/188` exact global optima pinned from `Solutions.xlsx`, `sum_opt = 23,220`):

- **Deep 8-Thread `BW-BPP1D-PRISM` (`188/188` Persisted Verified `.bpp1d.json` Certs across `61,080` Items):**
  - Matches the **exact published global optimum (`0.0000%` gap)** on **`182/188 (96.81%)`** official instances (**`+6` total excess bins** across `23,220` optimal bins, mean gap **`0.0492%`**, mean runtime **`0.5981 s`**)!
  - Directly **proves mathematical global optimality (`bins == LB_cert` via exact integer `L_1/L_2/DFF`)** on **`176/188`** instances (out of `182/188` where `LB_cert == OPT`, `188/188` valid bounds, `9,628` exact dominance bins, `19,259,000` HI_BP/GGA moves, `46,009,942` exact bitset subset-sums).
  - Suite breakdown: Falkenauer Uniform (`u120..u1000`, `80` inst): **`80/80 (100.00%)`** (`+0` bins); Falkenauer Triplets (`t60..t501`, `80` inst): **`80/80 (100.00%)`** (`+0` bins); Canonical `Hard28` (`28` inst): **`22/28 (78.57%)`** (`+6` bins).
- **Controlled Equal-Time 4-Arm 1T Ablation (`188` Instances x `4` Arms = `752` Verified 1T Runs, `1.0s` cap):**
  - **`BW-BPP1D-PRISM (1T)`** achieves **`161/188 (85.64%)`** exact optima (`+27` bins, `0.2499%` gap) vs `GGA (No MBS'/HI_BP)` `43/188` (`+254` bins), `BFD` `11/188` (`+1099` bins), and `FFD` `11/188` (`+1099` bins).
  - **Unanimous Zero-Loss (`0L`) 3-for-3 Wilcoxon Sweep:** vs `FFD` **`157W-31T-0L`** (`+1072` bins saved, `p = 1.23e-27`); vs `BFD` **`157W-31T-0L`** (`+1072` bins saved, `p = 1.23e-27`); vs `GGA (No MBS'/HI_BP)` **`118W-70T-0L`** (`+227` bins saved, `p = 1.92e-22`).

## 2. Controlled Equal-Time 4-Arm 1T Ablation (`752` Verified Runs)

| Solver Arm | All 188 OPT | Excess Bins | Mean Gap % | Falkenauer U (80) | Falkenauer T (80) | Hard28 (28) | W-T-L vs PRISM | Wilcoxon `p` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ffd` | 11/188 (5.8%) | +1099 | 7.0115% | 6/80 (+195) | 0/80 (+881) | 5/28 (+23) | 157W-31T-0L | 1.23e-27 |
| `bfd` | 11/188 (5.8%) | +1099 | 7.0115% | 6/80 (+195) | 0/80 (+881) | 5/28 (+23) | 157W-31T-0L | 1.23e-27 |
| `gga_nobp` | 43/188 (22.9%) | +254 | 1.6766% | 38/80 (+54) | 0/80 (+177) | 5/28 (+23) | 118W-70T-0L | 1.92e-22 |
| **`prism` (1T)** | **161/188 (85.6%)** | **+27** | **0.2499%** | **80/80 (+0)** | **73/80 (+7)** | **8/28 (+20)** | Reference | - |

## 3. Per-Family Deep 8-Thread Breakdown (`188/188` Verified Certificates)

| Official Family | `N` | Exact OPT | Direct `OPT*` Proved | Total Bins / OPT | Excess Bins | Mean Gap % | Mean Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `FALKENAUER_U120` | 20 | **20/20 (100.0%)** | 20/20 | 981 / 981 | +0 | 0.0000% | 0.0099 |
| `FALKENAUER_U250` | 20 | **20/20 (100.0%)** | 19/20 | 2,032 / 2,032 | +0 | 0.0000% | 0.3172 |
| `FALKENAUER_U500` | 20 | **20/20 (100.0%)** | 20/20 | 4,024 / 4,024 | +0 | 0.0000% | 0.0192 |
| `FALKENAUER_U1000` | 20 | **20/20 (100.0%)** | 20/20 | 8,011 / 8,011 | +0 | 0.0000% | 0.0229 |
| `FALKENAUER_T60` | 20 | **20/20 (100.0%)** | 20/20 | 400 / 400 | +0 | 0.0000% | 0.0527 |
| `FALKENAUER_T120` | 20 | **20/20 (100.0%)** | 20/20 | 800 / 800 | +0 | 0.0000% | 0.1623 |
| `FALKENAUER_T249` | 20 | **20/20 (100.0%)** | 20/20 | 1,660 / 1,660 | +0 | 0.0000% | 0.1349 |
| `FALKENAUER_T501` | 20 | **20/20 (100.0%)** | 20/20 | 3,340 / 3,340 | +0 | 0.0000% | 0.3256 |
| `HARD28` | 28 | **22/28 (78.6%)** | 17/28 | 1,978 / 1,972 | +6 | 0.3304% | 3.2696 |
| **ALL 188 OFFICIAL** | **188** | **182/188 (96.81%)** | **176/188** | **23,226 / 23,220** | **+6** | **0.0492%** | **0.5981** |

## 4. Complete Hard28 Instance Table (`28` Canonical Hardest 1D-BPP Instances)

| Instance | `n` | `L_1` | Exact OPT | FFD | BFD | GGA (No HI_BP) | PRISM (1T) | **PRISM Deep (8T)** | `LB_cert` | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Hard28_BPP14` | 160 | 61 | 62 | 62 | 62 | 62 | 62 | **62** | 61 | **OPT** |
| `Hard28_BPP360` | 160 | 62 | 62 | 63 | 63 | 63 | 63 | **62** | 62 | **OPT*** |
| `Hard28_BPP40` | 160 | 59 | 59 | 60 | 60 | 60 | 60 | **60** | 59 | +1 |
| `Hard28_BPP60` | 160 | 63 | 63 | 64 | 64 | 64 | 64 | **64** | 63 | +1 |
| `Hard28_BPP645` | 160 | 58 | 58 | 59 | 59 | 59 | 59 | **58** | 58 | **OPT*** |
| `Hard28_BPP742` | 160 | 64 | 64 | 65 | 65 | 65 | 64 | **64** | 64 | **OPT*** |
| `Hard28_BPP766` | 160 | 62 | 62 | 63 | 63 | 63 | 63 | **63** | 62 | +1 |
| `Hard28_BPP832` | 160 | 60 | 60 | 61 | 61 | 61 | 61 | **60** | 60 | **OPT*** |
| `Hard28_BPP13` | 180 | 67 | 67 | 68 | 68 | 68 | 68 | **68** | 67 | +1 |
| `Hard28_BPP181` | 180 | 72 | 72 | 73 | 73 | 73 | 73 | **72** | 72 | **OPT*** |
| `Hard28_BPP195` | 180 | 64 | 64 | 65 | 65 | 65 | 65 | **64** | 64 | **OPT*** |
| `Hard28_BPP359` | 180 | 75 | 76 | 76 | 76 | 76 | 76 | **76** | 75 | **OPT** |
| `Hard28_BPP47` | 180 | 71 | 71 | 72 | 72 | 72 | 72 | **71** | 71 | **OPT*** |
| `Hard28_BPP485` | 180 | 71 | 71 | 72 | 72 | 72 | 72 | **71** | 71 | **OPT*** |
| `Hard28_BPP640` | 180 | 74 | 74 | 75 | 75 | 75 | 75 | **74** | 74 | **OPT*** |
| `Hard28_BPP709` | 180 | 67 | 67 | 68 | 68 | 68 | 68 | **68** | 67 | +1 |
| `Hard28_BPP716` | 180 | 75 | 76 | 76 | 76 | 76 | 76 | **76** | 75 | **OPT** |
| `Hard28_BPP785` | 180 | 68 | 68 | 69 | 69 | 69 | 69 | **68** | 68 | **OPT*** |
| `Hard28_BPP119` | 200 | 76 | 77 | 77 | 77 | 77 | 77 | **77** | 76 | **OPT** |
| `Hard28_BPP144` | 200 | 73 | 73 | 74 | 74 | 74 | 74 | **74** | 73 | +1 |
| `Hard28_BPP175` | 200 | 83 | 84 | 84 | 84 | 84 | 84 | **84** | 83 | **OPT** |
| `Hard28_BPP178` | 200 | 80 | 80 | 81 | 81 | 81 | 81 | **80** | 80 | **OPT*** |
| `Hard28_BPP419` | 200 | 80 | 80 | 81 | 81 | 81 | 81 | **80** | 80 | **OPT*** |
| `Hard28_BPP531` | 200 | 83 | 83 | 84 | 84 | 84 | 83 | **83** | 83 | **OPT*** |
| `Hard28_BPP561` | 200 | 72 | 72 | 73 | 73 | 73 | 73 | **72** | 72 | **OPT*** |
| `Hard28_BPP781` | 200 | 71 | 71 | 72 | 72 | 72 | 72 | **71** | 71 | **OPT*** |
| `Hard28_BPP814` | 200 | 81 | 81 | 82 | 82 | 82 | 81 | **81** | 81 | **OPT*** |
| `Hard28_BPP900` | 200 | 75 | 75 | 76 | 76 | 76 | 76 | **75** | 75 | **OPT*** |

## 5. Verification, Clean-Room Provenance & Reproducibility

- Official OR-Library `binpack1..8.txt`, Delorme-Iori-Martello `5_Hard28.rar` + `28` extracted `.txt` files, and `Solutions.xlsx` (`Best LB == Best UB` for all `188/188` instances) are SHA-256 pinned in `data/manifest_sha256.json`. Decimal weights in `binpack5..8.txt` (`Falkenauer_T`) are losslessly scaled by exact `10` via Python `Decimal` (`C = 1000`).
- Independent zero-trust verifier `verify_bpp1d.py` and `pytest -v test_bpp1d_op16.py` independently verify ALL `940/940` persisted `.bpp1d.json` certificates (`188` deep + `752` ablation) directly against raw `.bpp` files (`0` missing/duplicate items, `0` capacity violations, `0` bin-count drift, `188/188` valid integer `L_1/L_2/DFF` lower bounds `<= OPT`) alongside `6/6` hostile negative controls and built-in brute-force `--self-test` exact parity.
- Dashboard figure: `results/bw_bpp1d_prism_dashboard.png` (300 DPI).
