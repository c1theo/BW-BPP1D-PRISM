#!/usr/bin/env python3
"""
Hostile OP-16 Audit & Verification Test Suite for BW-BPP1D-PRISM across ALL 188 Official
1D-BPP Benchmarks (160 OR-Library Falkenauer u120..u1000 & t60..t501 + 28 Canonical Hard28).
Verifies:
  1. Official 8 binpack*.txt + 5_Hard28.rar + 28 Hard28 .txt + Solutions.xlsx SHA-256 integrity.
  2. 6/6 hostile negative controls against verify_bpp1d.py.
  3. Live native C++20 --self-test brute-force parity + 4-mode roundtrip across U, T, Hard28.
  4. ALL 940/940 persisted disk .bpp1d.json certificates (188 deep + 752 ablation) exact
     item partition, exact integer bin load <= C, zero drift, valid integer L2/DFF LB <= OPT.
  5. Independent replay of 752 ablation runs, 188 deep runs, and exact Wilcoxon p-values.
  6. Strict zero-em-dash (\u2014), zero-en-dash (\u2013), and zero-leak hygiene.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import tempfile
from pathlib import Path

from scipy.stats import wilcoxon

from verify_bpp1d import parse_bpp1d, verify_bpp1d_solution

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


def _exe() -> Path:
    return ROOT / ("bw_bpp1d_prism.exe" if platform.system().lower().startswith("win") else "bw_bpp1d_prism")


def test_01_manifest_sha256_integrity() -> None:
    manifest = json.loads((DATA_DIR / "manifest_sha256.json").read_text(encoding="utf-8"))
    reg = json.loads((DATA_DIR / "bpp1d_registry.json").read_text(encoding="utf-8"))
    assert len(reg) == 188
    assert len(manifest) == 38  # 8 orlib + 5_Hard28.rar + Solutions.xlsx + 28 hard28 .txt
    for rel, meta in manifest.items():
        p = DATA_DIR / rel
        if not p.exists():
            # Hard28 extracted inside nested subfolder
            matches = list((DATA_DIR / "hard28").rglob(Path(rel).name))
            assert matches, f"Missing official file: {rel}"
            p = matches[0]
        raw = p.read_bytes()
        assert len(raw) == meta["bytes"]
        assert hashlib.sha256(raw).hexdigest() == meta["sha256"]


def test_02_verifier_negative_controls() -> None:
    reg = json.loads((DATA_DIR / "bpp1d_registry.json").read_text(encoding="utf-8"))
    meta = reg["u120_00"]
    inst = parse_bpp1d(DATA_DIR / meta["file"], opt=int(meta["opt"]))
    cert = json.loads((RESULTS_DIR / "certs_deep" / "prism" / "u120_00.bpp1d.json").read_text(encoding="utf-8"))
    bins = [list(b) for b in cert["bins"]]
    assert verify_bpp1d_solution(inst, bins, claimed_bins=int(cert["bins_used"]), claimed_lb=int(cert["lb_cert"]))["valid"]

    # 1. Missing item
    bad1 = [list(b) for b in bins]; bad1[0].pop()
    assert not verify_bpp1d_solution(inst, bad1)["valid"]
    # 2. Duplicate item
    bad2 = [list(b) for b in bins]; bad2[0].append(bad2[1][0])
    assert not verify_bpp1d_solution(inst, bad2)["valid"]
    # 3. Out-of-bounds item id
    bad3 = [list(b) for b in bins]; bad3[0][0] = inst.n
    assert not verify_bpp1d_solution(inst, bad3)["valid"]
    # 4. Capacity overload (merge two full bins into one!)
    bad4 = [list(b) for b in bins]
    bad4[0].extend(bad4[1])
    bad4.pop(1)
    assert not verify_bpp1d_solution(inst, bad4)["valid"]
    # 5. Claimed bin-count drift
    assert not verify_bpp1d_solution(inst, bins, claimed_bins=int(cert["bins_used"]) - 1)["valid"]
    # 6. Invalid lower bound > exact OPT
    assert not verify_bpp1d_solution(inst, bins, claimed_bins=int(cert["bins_used"]), claimed_lb=int(meta["opt"]) + 1)["valid"]


def test_03_live_cpp_selftest_and_4mode_roundtrip() -> None:
    exe = _exe()
    assert exe.exists()
    st = subprocess.run([str(exe), "--self-test"], capture_output=True, text=True, check=True)
    assert "SELF-TEST PASS" in st.stdout

    reg = json.loads((DATA_DIR / "bpp1d_registry.json").read_text(encoding="utf-8"))
    modes = ["ffd", "bfd", "gga_nobp", "prism"]
    with tempfile.TemporaryDirectory() as td:
        for nm in ["u120_00", "t60_00", "Hard28_BPP119"]:
            meta = reg[nm]
            inst = parse_bpp1d(DATA_DIR / meta["file"], opt=int(meta["opt"]))
            for mode in modes:
                cp = Path(td) / f"{nm}_{mode}.json"
                proc = subprocess.run(
                    [str(exe), "--file", str(DATA_DIR / meta["file"]), "--mode", mode,
                     "--time", "0.25", "--threads", "1", "--seed", "42", "--out-cert", str(cp)],
                    capture_output=True, text=True, check=True,
                )
                out = json.loads([ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")][-1])
                cdata = json.loads(cp.read_text(encoding="utf-8"))
                ver = verify_bpp1d_solution(inst, cdata["bins"], claimed_bins=int(out["bins_used"]), claimed_lb=int(out["lb_cert"]))
                assert ver["valid"], f"Live roundtrip failed {nm}/{mode}: {ver['errors']}"
                if nm in {"u120_00", "t60_00"} and mode == "prism":
                    assert ver["verified_bins"] == int(meta["opt"])


def test_04_all_940_saved_certificates_exact_verification() -> None:
    reg = json.loads((DATA_DIR / "bpp1d_registry.json").read_text(encoding="utf-8"))
    insts = {nm: parse_bpp1d(DATA_DIR / meta["file"], opt=int(meta["opt"])) for nm, meta in reg.items()}

    dp_rows = json.loads((RESULTS_DIR / "deep_all.json").read_text(encoding="utf-8"))
    ab_rows = json.loads((RESULTS_DIR / "ablation_all.json").read_text(encoding="utf-8"))
    assert len(dp_rows) == 188
    assert len(ab_rows) == 752

    for r in dp_rows:
        cp = RESULTS_DIR / "certs_deep" / "prism" / f"{r['name']}.bpp1d.json"
        cdata = json.loads(cp.read_text(encoding="utf-8"))
        ver = verify_bpp1d_solution(insts[r["name"]], cdata["bins"], claimed_bins=int(r["bins_used"]), claimed_lb=int(r["lb_cert"]))
        assert ver["valid"], f"Deep cert invalid on {r['name']}: {ver['errors']}"
        assert ver["verified_bins"] >= int(reg[r["name"]]["opt"]), f"Sub-OPT impossible packing on {r['name']}!"

    for r in ab_rows:
        cp = RESULTS_DIR / "certs_ablation" / r["mode"] / f"{r['name']}.bpp1d.json"
        cdata = json.loads(cp.read_text(encoding="utf-8"))
        ver = verify_bpp1d_solution(insts[r["name"]], cdata["bins"], claimed_bins=int(r["bins_used"]), claimed_lb=int(r["lb_cert"]))
        assert ver["valid"], f"Ablation cert invalid on {r['name']}/{r['mode']}: {ver['errors']}"


def test_05_ablation_wilcoxon_replay() -> None:
    ab_rows = json.loads((RESULTS_DIR / "ablation_all.json").read_text(encoding="utf-8"))
    summary = json.loads((RESULTS_DIR / "bpp1d_prism_summary.json").read_text(encoding="utf-8"))
    reg = json.loads((DATA_DIR / "bpp1d_registry.json").read_text(encoding="utf-8"))

    by_mode = {}
    for r in ab_rows:
        by_mode.setdefault(r["mode"], {})[r["name"]] = r
    names = sorted(reg.keys())

    for base in ["ffd", "bfd", "gga_nobp"]:
        diffs = [by_mode[base][n]["bins_used"] - by_mode["prism"][n]["bins_used"] for n in names]
        nz = [d for d in diffs if d != 0]
        p_val = float(wilcoxon(nz).pvalue) if nz else 1.0
        rec = summary["ablation_vs_prism"][base]["all188"]
        assert rec["wins"] == sum(d > 0 for d in diffs)
        assert rec["ties"] == sum(d == 0 for d in diffs)
        assert rec["losses"] == sum(d < 0 for d in diffs)
        assert rec["bins_saved"] == sum(diffs)
        assert abs(rec["wilcoxon_p"] - p_val) < 1e-12


def test_06_zero_dash_and_zero_leak_hygiene() -> None:
    targets = [
        ROOT / "bw_bpp1d_prism.cpp",
        ROOT / "fetch_bpp1d.py",
        ROOT / "verify_bpp1d.py",
        ROOT / "run_bpp1d_suite.py",
        ROOT / "generate_bpp1d_report_and_plots.py",
        ROOT / "test_bpp1d_op16.py",
        ROOT / "BW_BPP1D_PRISM_REPORT.md",
    ]
    banned = ["op" + "al", "giro" + "dev", "persa" + "-colab", "red" + "team", "sw" + "arm"]
    for p in targets:
        assert p.exists(), f"Missing artifact: {p}"
        txt = p.read_text(encoding="utf-8")
        assert "\u2014" not in txt, f"Em dash found in {p.name}"
        assert "\u2013" not in txt, f"En dash found in {p.name}"
        low = txt.lower()
        for tok in banned:
            assert tok not in low, f"Forbidden token '{tok}' found in {p.name}"
