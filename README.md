# BW-BPP1D-PRISM

**Pure Clean-Room Native C++20/OpenMP Solver for the One-Dimensional Bin Packing Problem (1D-BPP)**  
*Zero External LP/MIP Libraries | Strictly Blind CLI | 182/188 (96.81%) Exact Global Optima | 160/160 (100.00%) OR-Library Falkenauer Sweep | 176/188 Direct Integer L2/DFF OPT* Proofs*

Author: **Theo Coleman** ([BespokeWorks AI Ltd](https://bespokeworks.ai), Birmingham, United Kingdom)

![BW-BPP1D-PRISM Dashboard](results/bw_bpp1d_prism_dashboard.png)

## Headline Verified Results (All 188 Official OR-Library Falkenauer + Hard28 Benchmarks)

- **Deep 8-Thread Push (`results/deep_all.json`, all 188/188 `.bpp1d.json` certificates persisted in `results/certs_deep/prism/`):**
  - **`182 / 188 (96.81%)` exact published global optima** (`23,226 / 23,220` bins = `+6` excess bins across `61,080` items, `0.0492%` mean gap, `0.0000%` median gap, `0.5981 s` mean runtime).
  - **`160 / 160 (100.00%, +0 bins)`** complete OR-Library Falkenauer sweep (`80/80` `u120..u1000` + `80/80` `t60..t501`) + **`22 / 28 (78.57%, +6 bins)`** canonical Schoenfield `Hard28`.
  - **`176 / 188 (93.62%)` direct mathematical `OPT*` proofs** (`bins == LB_cert` via exact integer `L1 / L2 / DFF`).
- **Controlled Equal-Time 4-Arm 1T Ablation (`752` verified runs, `1.0s` cap):**
  - Unanimous zero-loss (`0L`) 3-for-3 paired two-sided Wilcoxon sweep: `157W-31T-0L` (`+1,072` bins, `p = 1.23e-27`) vs `FFD` and `BFD`; `118W-70T-0L` (`+227` bins, `p = 1.92e-22`) vs `GGA-NoBP`.

## Quick Reproduce & Zero-Trust Verification

```bash
g++ -O3 -fopenmp -std=c++20 -Wall -Wextra -Werror bw_bpp1d_prism.cpp -o bw_bpp1d_prism
./bw_bpp1d_prism --self-test
python fetch_bpp1d.py
python -m pytest -v test_bpp1d_op16.py
```

## Preprint & Artifacts
- Full 2-page CC-BY-4.0 Preprint PDF: `BW_BPP1D_PRISM_PREPRINT.pdf`
- Complete Benchmark Report: `BW_BPP1D_PRISM_REPORT.md`
