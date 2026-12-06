#!/usr/bin/env python3
"""Floor on the same validation scans in two runs (pose sources, scene settings), paired bootstrap over scans.

  compare_floor.py out/HEAP-1/val31-dlio out/HEAP-1/val31-refined [--write results/...]

Reports, for real returns at 1-40 m: floor median |dr| and 90th percentile, median dr, missed returns,
coverage, and the median offset along the hit surfel's normal |dr cos i| by incidence. The change between
the two folders gets a 95% interval from resampling scans (the same resample for both).
"""
import argparse
from pathlib import Path

import numpy as np

B = 2000
INC = [(0, 60), (60, 80), (80, 90.01)]


def load(folder):
    out = {}
    for f in sorted(Path(folder).glob("scan_*.npz")):
        z = np.load(f)
        r, s = z["real_range"], z["floor_range"]
        near = np.isfinite(r) & (r >= 1) & (r < 40)
        ok = near & np.isfinite(s)
        inc = z["floor_incidence"][ok].astype(float)
        dr = (s - r)[ok]
        out[f.stem] = dict(dr=dr, dn=dr * np.cos(np.radians(inc)), inc=inc, n=near.sum(), hit=ok.sum(),
                           cov=z["coverage"][near].sum())
    return out


def stats(d, keys):
    dr = np.concatenate([d[k]["dr"] for k in keys])
    dn = np.concatenate([d[k]["dn"] for k in keys])
    inc = np.concatenate([d[k]["inc"] for k in keys])
    n = sum(d[k]["n"] for k in keys)
    res = dict(median=np.median(np.abs(dr)) * 100, p90=np.percentile(np.abs(dr), 90) * 100,
               bias=np.median(dr) * 100, missed=100 * (1 - sum(d[k]["hit"] for k in keys) / n),
               coverage=100 * sum(d[k]["cov"] for k in keys) / n)
    for lo, hi in INC:
        m = (inc >= lo) & (inc < hi)
        res[f"normal {lo:g}-{hi:g}"] = np.median(np.abs(dn[m])) * 100
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--write")
    args = ap.parse_args()
    A, Bd = load(args.a), load(args.b)
    keys = sorted(set(A) & set(Bd))
    sa, sb = stats(A, keys), stats(Bd, keys)
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(B):
        ks = [keys[i] for i in rng.integers(0, len(keys), len(keys))]
        x, y = stats(A, ks), stats(Bd, ks)
        boot.append({k: y[k] - x[k] for k in x})
    unit = {"missed": "pt", "coverage": "pt"}
    lines = [f"floor, real returns at 1-40 m, {len(keys)} scans in both folders; paired bootstrap over scans ({B})",
             f"  a = {args.a}", f"  b = {args.b}", "",
             f"  {'':30s} {'a':>8s} {'b':>8s}   change b - a [95%]"]
    for k in sa:
        lo, hi = np.percentile([d[k] for d in boot], [2.5, 97.5])
        star = "*" if lo > 0 or hi < 0 else " "
        u = unit.get(k, "cm")
        name = {"median": "median |dr| (cm)", "p90": "p90 |dr| (cm)", "bias": "median dr (cm)",
                "missed": "missed (%)", "coverage": "coverage (%)"}.get(k, f"|dr cos i|, inc {k[7:]} (cm)")
        lines.append(f"  {name:30s} {sa[k]:8.2f} {sb[k]:8.2f}   {sb[k] - sa[k]:+.2f} {u} [{lo:+.2f}, {hi:+.2f}]{star}")
    text = "\n".join(lines)
    print(text)
    if args.write:
        Path(args.write).write_text(text + "\n")


if __name__ == "__main__":
    main()
