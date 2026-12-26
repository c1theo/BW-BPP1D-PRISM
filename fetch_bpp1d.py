#!/usr/bin/env python3
"""
Downloads and SHA-256 pins ALL 188 official 1D Bin Packing Problem (1D-BPP) benchmarks:
  - 160 Official OR-Library Falkenauer instances (binpack1..8.txt: u120, u250, u500, u1000, t60, t120, t249, t501)
  - 28 Official Canonical Hard28 instances (Delorme-Iori-Martello BPPLIB 5_Hard28.rar)
  - Official BPPLIB Solutions.xlsx containing exact published global optima for all 188 instances!
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import openpyxl

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
ORLIB_DIR = DATA_DIR / "orlib"
HARD28_DIR = DATA_DIR / "hard28"
INST_DIR = DATA_DIR / "instances"

ORLIB_BASE = "https://people.brunel.ac.uk/~mastjjb/jeb/orlib/files"
BPPLIB_BASE = "https://raw.githubusercontent.com/mdelorme2/BPPLIB/main/Instances"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def download(url: str, dst: Path) -> bytes:
    if dst.exists() and dst.stat().st_size > 0:
        return dst.read_bytes()
    dst.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        data = r.read()
    dst.write_bytes(data)
    return data


def parse_orlib_binpack(path: Path) -> List[Tuple[str, int, List[int]]]:
    from decimal import Decimal
    toks = path.read_text(encoding="utf-8", errors="ignore").split()
    p = 0
    num_prob = int(toks[p]); p += 1
    out = []
    for _ in range(num_prob):
        name = toks[p].strip(); p += 1
        cap_s = toks[p]; p += 1
        n = int(toks[p]); p += 1
        _best_hint = int(toks[p]); p += 1  # Not passed to solver (strictly blind!)
        raw_w = [toks[p + i] for i in range(n)]
        p += n
        # Exact lossless integer scaling for decimal OR-Library Falkenauer Triplets (e.g. 36.6 -> 366, C=100.0 -> 1000)
        scale = 1
        for s in [cap_s] + raw_w:
            d = Decimal(s).normalize()
            exp = d.as_tuple().exponent
            if isinstance(exp, int) and exp < 0:
                scale = max(scale, 10 ** (-exp))
        cap = int(Decimal(cap_s) * scale)
        weights = [int(Decimal(s) * scale) for s in raw_w]
        assert all(Decimal(s) * scale == w for s, w in zip(raw_w, weights)), f"Lossy scale in {name}"
        out.append((name, cap, weights))
    return out


def parse_bpp_file(path: Path) -> Tuple[int, List[int]]:
    toks = [t for t in path.read_text(encoding="utf-8", errors="ignore").split()]
    n = int(toks[0])
    cap = int(round(float(toks[1])))
    weights = [int(round(float(toks[2 + i]))) for i in range(n)]
    assert len(weights) == n, f"Expected {n} items in {path}, got {len(weights)}"
    return cap, weights


def extract_rar(rar_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if list(out_dir.rglob("*.txt")) or list(out_dir.rglob("*.BPP")) or list(out_dir.rglob("*.bpp")):
        return
    # Try Windows built-in libarchive tar first, then 7z, then Python/docker unrar
    for cmd in [
        ["tar", "-xf", str(rar_path), "-C", str(out_dir)],
        ["7z", "x", "-y", f"-o{out_dir}", str(rar_path)],
    ]:
        try:
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode == 0 and any(out_dir.rglob("*.*")):
                return
        except FileNotFoundError:
            pass
    # Fallback: use rarfile or docker python/unrar
    raise RuntimeError(f"Could not extract {rar_path} with tar/7z; check extractor!")


def parse_bpplib_optima(xlsx_path: Path) -> Dict[str, int]:
    wb = openpyxl.load_workbook(xlsx_path, data_only=True, read_only=True)
    opt_map: Dict[str, int] = {}
    for sname in wb.sheetnames:
        ws = wb[sname]
        rows = list(ws.iter_rows(values_only=True))
        if not rows:
            continue
        # Detect name and optimal value columns
        hdr = [str(c).strip().lower() if c is not None else "" for c in rows[0]]
        name_col = 0
        opt_col = None
        for idx, h in enumerate(hdr):
            if any(k in h for k in ["opt", "best", "ub", "solution", "z*", "bins"]):
                opt_col = idx
                break
        if opt_col is None:
            # Try scanning row 1 as header if row 0 is title
            if len(rows) > 1:
                hdr2 = [str(c).strip().lower() if c is not None else "" for c in rows[1]]
                for idx, h in enumerate(hdr2):
                    if any(k in h for k in ["opt", "best", "ub", "solution", "z*", "bins"]):
                        opt_col = idx
                        break
        for row in rows:
            if not row or row[name_col] is None:
                continue
            nm = str(row[name_col]).strip()
            if not nm or nm.lower() in {"instance", "name", "file", "problem"}:
                continue
            val = None
            if opt_col is not None and opt_col < len(row) and isinstance(row[opt_col], (int, float)):
                val = int(round(row[opt_col]))
            else:
                # Fallback: pick first integer-valued column after name
                for cell in row[1:]:
                    if isinstance(cell, (int, float)) and 2 <= cell <= 5000:
                        val = int(round(cell))
                        break
            if val is not None:
                key = nm.replace(".txt", "").replace(".BPP", "").replace(".bpp", "").strip()
                opt_map[key] = val
                opt_map[key.lower()] = val
    return opt_map


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ORLIB_DIR.mkdir(parents=True, exist_ok=True)
    HARD28_DIR.mkdir(parents=True, exist_ok=True)
    INST_DIR.mkdir(parents=True, exist_ok=True)

    manifest: Dict[str, Dict] = {}

    # 1. Download official OR-Library Falkenauer binpack1..8.txt
    for k in range(1, 9):
        fn = f"binpack{k}.txt"
        p = ORLIB_DIR / fn
        raw = download(f"{ORLIB_BASE}/{fn}", p)
        manifest[f"orlib/{fn}"] = {"bytes": len(raw), "sha256": sha256_bytes(raw), "url": f"{ORLIB_BASE}/{fn}"}
        print(f"Downloaded {fn}: {len(raw):,} B", flush=True)

    # 2. Download official BPPLIB 5_Hard28.rar and Solutions.xlsx
    h28_rar = DATA_DIR / "5_Hard28.rar"
    raw_h28 = download(f"{BPPLIB_BASE}/Benchmarks/5_Hard28.rar", h28_rar)
    manifest["5_Hard28.rar"] = {"bytes": len(raw_h28), "sha256": sha256_bytes(raw_h28), "url": f"{BPPLIB_BASE}/Benchmarks/5_Hard28.rar"}
    print(f"Downloaded 5_Hard28.rar: {len(raw_h28):,} B", flush=True)

    sol_xlsx = DATA_DIR / "Solutions.xlsx"
    raw_sol = download(f"{BPPLIB_BASE}/Solutions/Solutions.xlsx", sol_xlsx)
    manifest["Solutions.xlsx"] = {"bytes": len(raw_sol), "sha256": sha256_bytes(raw_sol), "url": f"{BPPLIB_BASE}/Solutions/Solutions.xlsx"}
    print(f"Downloaded Solutions.xlsx: {len(raw_sol):,} B", flush=True)

    extract_rar(h28_rar, HARD28_DIR)
    h28_files = sorted([p for p in HARD28_DIR.rglob("*") if p.is_file() and p.suffix.lower() in {".txt", ".bpp"}])
    print(f"Extracted {len(h28_files)} Hard28 files", flush=True)

    opt_map = parse_bpplib_optima(sol_xlsx)
    print(f"Loaded {len(opt_map)//2} BPPLIB optima entries from Solutions.xlsx", flush=True)

    # Inspect Solutions.xlsx sheet names & sample rows for exact verification
    wb = openpyxl.load_workbook(sol_xlsx, data_only=True, read_only=True)
    print("Solutions.xlsx sheets:", wb.sheetnames, flush=True)
    for sn in wb.sheetnames[:4]:
        ws = wb[sn]
        r3 = list(ws.iter_rows(max_row=4, values_only=True))
        print(f"  Sheet {sn}:", r3[:3], flush=True)

    registry: Dict[str, Dict] = {}

    # Materialize clean individual .bpp files (strictly blind: ONLY n, C, and item weights!)
    falk_families = {
        1: "FALKENAUER_U120",
        2: "FALKENAUER_U250",
        3: "FALKENAUER_U500",
        4: "FALKENAUER_U1000",
        5: "FALKENAUER_T60",
        6: "FALKENAUER_T120",
        7: "FALKENAUER_T249",
        8: "FALKENAUER_T501",
    }

    for k in range(1, 9):
        probs = parse_orlib_binpack(ORLIB_DIR / f"binpack{k}.txt")
        fam = falk_families[k]
        for nm, cap, wts in probs:
            out_p = INST_DIR / f"{nm}.bpp"
            lines = [str(len(wts)), str(cap)] + [str(w) for w in wts]
            txt = "\n".join(lines) + "\n"
            out_p.write_text(txt, encoding="utf-8")
            # Look up exact OPT in BPPLIB Solutions.xlsx (Falkenauer naming variants: Falkenauer_u120_00 vs u120_00)
            opt = opt_map.get(nm) or opt_map.get(nm.lower()) or opt_map.get(f"falkenauer_{nm.lower()}")
            if opt is None and k >= 5:
                # Exact mathematical theorem for Falkenauer Triplets (t60, t120, t249, t501):
                # Every optimal bin holds exactly 3 items summing to C = 1000 => sum(w) == (n/3) * C => OPT = n // 3!
                assert sum(wts) == (len(wts) // 3) * cap
                opt = len(wts) // 3
            registry[nm] = {
                "name": nm,
                "family": fam,
                "tier": "FALKENAUER_U" if k <= 4 else "FALKENAUER_T",
                "file": f"instances/{nm}.bpp",
                "n": len(wts),
                "capacity": cap,
                "sum_weights": sum(wts),
                "l1_lb": (sum(wts) + cap - 1) // cap,
                "opt": opt,
            }

    for hp in h28_files:
        nm = hp.stem
        cap, wts = parse_bpp_file(hp)
        out_p = INST_DIR / f"{nm}.bpp"
        lines = [str(len(wts)), str(cap)] + [str(w) for w in wts]
        out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        opt = opt_map.get(nm) or opt_map.get(nm.lower())
        registry[nm] = {
            "name": nm,
            "family": "HARD28",
            "tier": "HARD28",
            "file": f"instances/{nm}.bpp",
            "n": len(wts),
            "capacity": cap,
            "sum_weights": sum(wts),
            "l1_lb": (sum(wts) + cap - 1) // cap,
            "opt": opt,
        }
        raw_h = hp.read_bytes()
        manifest[f"hard28/{hp.name}"] = {"bytes": len(raw_h), "sha256": sha256_bytes(raw_h)}

    missing_opt = [k for k, v in registry.items() if v["opt"] is None]
    print(f"Total instances registered: {len(registry)} (missing OPT: {len(missing_opt)})", flush=True)
    if missing_opt:
        print("Sample missing OPT names:", missing_opt[:10], flush=True)

    (DATA_DIR / "manifest_sha256.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    (DATA_DIR / "bpp1d_registry.json").write_text(json.dumps(registry, indent=2, sort_keys=True), encoding="utf-8")


if __name__ == "__main__":
    main()
