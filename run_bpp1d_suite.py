#!/usr/bin/env python3
"""
Parallel benchmark runner + immediate independent zero-trust certificate verification
for BW-BPP1D-PRISM across ALL 188 Official 1D-BPP benchmarks (160 OR-Library Falkenauer
+ 28 Canonical Hard28).
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List

from verify_bpp1d import parse_bpp1d, verify_bpp1d_solution

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


def _exe() -> Path:
    return ROOT / ("bw_bpp1d_prism.exe" if platform.system().lower().startswith("win") else "bw_bpp1d_prism")


def run_one(meta: Dict, mode: str, time_limit: float, threads: int, seed: int, cert_dir: Path) -> Dict:
    exe = _exe()
    inst_path = DATA_DIR / meta["file"]
    cert_path = cert_dir / mode / f"{meta['name']}.bpp1d.json"
    cert_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(exe),
        "--file", str(inst_path),
        "--mode", mode,
        "--time", f"{time_limit:.3f}",
        "--threads", str(threads),
        "--seed", str(seed),
        "--out-cert", str(cert_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Solver failed on {meta['name']}/{mode}: {proc.stderr}\n{proc.stdout}")

    json_lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
    out = json.loads(json_lines[-1])

    inst = parse_bpp1d(inst_path, opt=int(meta["opt"]))
    cdata = json.loads(cert_path.read_text(encoding="utf-8"))
    ver = verify_bpp1d_solution(
        inst,
        cdata["bins"],
        claimed_bins=int(out["bins_used"]),
        claimed_lb=int(out["lb_cert"]),
    )
    if not ver["valid"]:
        raise AssertionError(f"VERIFICATION FAILED on {meta['name']}/{mode}: {ver['errors']}")

    opt = int(meta["opt"])
    bins_used = int(ver["verified_bins"])
    assert bins_used >= opt, f"Impossible sub-OPT bins {bins_used} < {opt} on {meta['name']}!"
    gap_pct = 100.0 * (bins_used - opt) / opt

    return {
        "name": meta["name"],
        "family": meta["family"],
        "tier": meta["tier"],
        "n": int(meta["n"]),
        "capacity": int(meta["capacity"]),
        "opt": opt,
        "mode": mode,
        "time_limit": time_limit,
        "threads": threads,
        "seed": seed,
        "bins_used": bins_used,
        "extra_bins": bins_used - opt,
        "gap_opt_pct": round(gap_pct, 5),
        "exact_opt": (bins_used == opt),
        "lb_cert": int(out["lb_cert"]),
        "lb_l1": int(out["lb_l1"]),
        "lb_l2": int(out["lb_l2"]),
        "lb_dff": int(out["lb_dff"]),
        "fixed_bins": int(out["fixed_bins"]),
        "proved_opt": bool(out["proved_opt"]),
        "moves": int(out["moves"]),
        "subset_sums": int(out["subset_sums"]),
        "elapsed": float(out["elapsed"]),
        "verified": True,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiers", default="all", help="Comma list: FALKENAUER_U,FALKENAUER_T,HARD28 or all")
    ap.add_argument("--modes", default="ffd,bfd,gga_nobp,prism")
    ap.add_argument("--time", type=float, default=1.0)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cert-dir", default="certs_ablation")
    ap.add_argument("--out", default="results/ablation_all.json")
    args = ap.parse_args()

    reg = json.loads((DATA_DIR / "bpp1d_registry.json").read_text(encoding="utf-8"))
    tier_set = None if args.tiers == "all" else set(args.tiers.split(","))
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    insts = [v for v in reg.values() if tier_set is None or v["tier"] in tier_set]
    insts.sort(key=lambda r: (r["tier"], r["n"], r["name"]))

    jobs = [(m, mode) for m in insts for mode in modes]
    print(f"[bpp1d] tiers={args.tiers} n_inst={len(insts)} modes={modes} time={args.time}s threads={args.threads} workers={args.workers} total_jobs={len(jobs)}", flush=True)

    cert_dir = RESULTS_DIR / args.cert_dir
    rows: List[Dict] = []
    t0 = time.time()
    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_one, meta, mode, args.time, args.threads, args.seed, cert_dir) for meta, mode in jobs]
        for fut in as_completed(futs):
            rows.append(fut.result())
            done += 1
            if done % 40 == 0 or done == len(jobs):
                print(f"  [bpp1d] {done}/{len(jobs)} verified ({time.time() - t0:.1f}s)", flush=True)

    rows.sort(key=lambda r: (r["tier"], r["n"], r["name"], r["mode"]))
    out_p = ROOT / args.out
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"[bpp1d] Saved {len(rows)} rows to {out_p} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
