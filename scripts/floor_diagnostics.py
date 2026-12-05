#!/usr/bin/env python3
"""Why is the floor above 2 cm? Floor error on validation scans (never scored).

Part 1, three scans, three leave-out windows: the floor (each real return's own beam, per-firing pose) split
by the incidence angle on the hit surfel, as range error |dr| and as offset along the surfel normal
|dr cos i|, and the share of hit surfels that are not flat. A small normal offset with a large range error
means grazing incidence; a large normal offset means the scene is not where the returns are.

Part 2, 31 scans (every 100th, offset 10), the protocol's 10 s window: the same floor split by how many
returns built the voxel that was hit.

Runs scripts/run_ladder.py for the scans and windows it needs (results are cached under out/). Writes
results/floor_diagnostics.txt.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCANS = "510,1010,2010"
SCANS_31 = ",".join(str(k) for k in range(10, 3011, 100))
COUNTS = [(2, 5), (5, 20), (20, 100), (100, 500), (500, 1e9)]
WINDOWS = ["0.3", "5", "10"]
INC = [(0, 60), (60, 80), (80, 85), (85, 90.01)]


def main():
    lines = [f"HEAP-1 validation scans {SCANS} (k % 20 == 10, not held out); real ranges 1-40 m; floor step only",
             "window = scans within this many seconds of the scan are left out of its scene (the protocol uses 10 s)",
             ""]
    for w in WINDOWS:
        out = ROOT / "out" / "HEAP-1" / f"diag-w{w}"
        subprocess.run([sys.executable, str(ROOT / "scripts" / "run_ladder.py"), "--scans", SCANS, "--window", w,
                        "--out", str(out)], check=True, stdout=subprocess.DEVNULL)
        R, S, I, P, C = [], [], [], [], []
        for f in sorted(out.glob("scan_*.npz")):
            z = np.load(f)
            r, s = z["real_range"], z["floor_range"]
            near = np.isfinite(r) & (r >= 1) & (r < 40)
            ok = near & np.isfinite(s)
            R.append(r[ok]); S.append(s[ok]); I.append(z["floor_incidence"][ok].astype(float))
            P.append(z["floor_planarity"][ok].astype(float))
            C.append((z["coverage"][near].sum(), near.sum(), ok.sum()))
        R, S, I, P = map(np.concatenate, (R, S, I, P))
        cov, n, hit = np.sum(C, 0)
        dr = S - R
        dn = dr * np.cos(np.radians(I))
        lines.append(f"window {w} s: coverage {cov / n:.3f}, missed {1 - hit / n:.3f}, median |dr| "
                     f"{np.median(np.abs(dr)) * 100:.2f} cm, p90 {np.percentile(np.abs(dr), 90) * 100:.1f} cm, "
                     f"median dr {np.median(dr) * 100:+.2f} cm")
        for lo, hi in INC:
            m = (I >= lo) & (I < hi)
            lines.append(f"  incidence {lo:g}-{hi:g} deg ({m.mean():.0%} of hits): median |dr| "
                         f"{np.median(np.abs(dr[m])) * 100:5.2f} cm, median |dr cos i| {np.median(np.abs(dn[m])) * 100:5.2f} cm, "
                         f"p90 |dr cos i| {np.percentile(np.abs(dn[m]), 90) * 100:5.1f} cm")
        lines.append(f"  hit surfels with planarity below 0.9 (1 - smallest / middle eigenvalue): {np.mean(P < 0.9):.0%}")
        lines.append("")

    out = ROOT / "out" / "HEAP-1" / "val31-dlio"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "run_ladder.py"), "--scans", SCANS_31,
                    "--out", str(out)], check=True, stdout=subprocess.DEVNULL)
    dr, dn, cnt = [], [], []
    for f in sorted(out.glob("scan_*.npz")):
        z = np.load(f)
        r, s = z["real_range"], z["floor_range"]
        ok = np.isfinite(r) & np.isfinite(s) & (r >= 1) & (r < 40)
        d = (s - r)[ok]
        dr.append(d)
        dn.append(d * np.cos(np.radians(z["floor_incidence"][ok].astype(float))))
        cnt.append(z["floor_count"][ok])
    dr, dn, cnt = map(np.concatenate, (dr, dn, cnt))
    lines += [f"HEAP-1 validation scans {SCANS_31.split(',')[0]}..{SCANS_31.split(',')[-1]} every 100 (31 scans), "
              f"10 s window, real ranges 1-40 m, floor step, {len(dr)} hits",
              "split by the number of returns in the hit voxel (from the scans its scene was built from)"]
    for lo, hi in COUNTS:
        m = (cnt >= lo) & (cnt < hi)
        name = f"{lo:g}-{hi:g}" if hi < 1e8 else f"{lo:g}+"
        lines.append(f"  {name:>8s} returns ({m.mean():5.1%} of hits): median |dr| {np.median(np.abs(dr[m])) * 100:5.2f} cm, "
                     f"median |dr cos i| {np.median(np.abs(dn[m])) * 100:5.2f} cm, median dr {np.median(dr[m]) * 100:+6.2f} cm")
    text = "\n".join(lines)
    print(text)
    (ROOT / "results" / "floor_diagnostics.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
