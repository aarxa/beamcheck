#!/usr/bin/env python3
"""Why is the floor above 2 cm? Floor error on validation scans (never scored).

Parts 1 and 2 use the first scene (v1), before surfels were snapped onto their neighbourhood plane
(run_ladder --no-snap): they are the measurements that led to the snap (results/scene_snap_check.txt).
Part 3 is the same breakdown as part 2 for the current scene. Part 4 recomputes the first scene for five
validation scans and compares hits that land more than 5 cm in front of the real return with hits within
3 cm of it: how many returns built the hit voxel, its share of its neighbourhood's returns, and how far its
centre sits off the plane fitted to that neighbourhood.

Part 5 splits the current scene's floor on the same 31 scans by surface class (scripts/label_surfaces.py).

Part 1, three scans, three leave-out windows: the floor (each real return's own beam, per-firing pose) split
by the incidence angle on the hit surfel, as range error |dr| and as offset along the surfel normal
|dr cos i|, and the share of hit surfels that are not flat. A small normal offset with a large range error
means grazing incidence; a large normal offset means the scene is not where the returns are.

Part 2, 31 scans (every 100th, offset 10), the protocol's 10 s window: the floor split by how many returns
built the voxel that was hit, and by incidence.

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


def breakdown(out, title):
    dr, dn, cnt, inc = [], [], [], []
    for f in sorted(out.glob("scan_*.npz")):
        z = np.load(f)
        r, s = z["real_range"], z["floor_range"]
        ok = np.isfinite(r) & np.isfinite(s) & (r >= 1) & (r < 40)
        d = (s - r)[ok]
        i = z["floor_incidence"][ok].astype(float)
        dr.append(d)
        dn.append(d * np.cos(np.radians(i)))
        cnt.append(z["floor_count"][ok])
        inc.append(i)
    dr, dn, cnt, inc = map(np.concatenate, (dr, dn, cnt, inc))
    first, last = SCANS_31.split(",")[0], SCANS_31.split(",")[-1]
    lines = [f"{title}: HEAP-1 validation scans {first}..{last} every 100 (31 scans), 10 s window, real ranges "
             f"1-40 m, floor step, {len(dr)} hits; median |dr| {np.median(np.abs(dr)) * 100:.2f} cm, "
             f"{np.mean(np.abs(dr) > 0.2):.1%} of hits more than 20 cm off, "
             f"median 1 / cos(incidence) {np.median(1 / np.cos(np.radians(np.minimum(inc, 89.5)))):.2f}",
             "  by the number of returns in the hit voxel (from the scans its scene was built from):"]
    for lo, hi in COUNTS:
        m = (cnt >= lo) & (cnt < hi)
        name = f"{lo:g}-{hi - 1:g}" if hi < 1e8 else f"{lo:g}+"
        lines.append(f"  {name:>8s} returns ({m.mean():5.1%} of hits): median |dr| {np.median(np.abs(dr[m])) * 100:5.2f} cm, "
                     f"median |dr cos i| {np.median(np.abs(dn[m])) * 100:5.2f} cm, median dr {np.median(dr[m]) * 100:+6.2f} cm")
    lines.append("  by incidence on the hit surfel:")
    for lo, hi in [(0, 60), (60, 80), (80, 90.01)]:
        m = (inc >= lo) & (inc < hi)
        lines.append(f"  {lo:g}-{hi:g} deg ({m.mean():5.1%} of hits): median |dr| {np.median(np.abs(dr[m])) * 100:5.2f} cm, "
                     f"median |dr cos i| {np.median(np.abs(dn[m])) * 100:5.2f} cm, median dr {np.median(dr[m]) * 100:+6.2f} cm")
    return lines


def fringe(scans=(510, 1010, 1510, 2010, 2510)):
    sys.path.insert(0, str(ROOT))
    from beamcheck import grandtour as gt, poses, scene, simulate, xt32
    M = gt.HEAP_1
    S, traj, cal, mis = xt32.Scans(M), poses.dlio(M), xt32.calibrated(), scene.Mission(M)
    rows = []
    for k in scans:
        sc = S[k]
        grid = xt32.real_grid(sc, cal)
        _, p0 = traj.at([sc.stamp])
        sf = scene.surfels(scene.crop(mis.voxels_without(sc.stamp), p0[0], xt32.RANGE_MAX), snap=False)
        o, d, rot, pos = simulate.beams("floor", sc, grid, cal, traj)
        ok = np.isfinite(d[..., 0]).ravel()
        o, d = o.reshape(-1, 3)[ok], d.reshape(-1, 3)[ok]
        idx = np.where(ok)[0]
        rays = np.c_[rot[idx].apply(o) + pos[idx] - p0[0], rot[idx].apply(d)]
        t, tid = simulate.cast(scene.triangles(sf.centre - p0[0], sf.normal), rays)
        r = grid.range.ravel()[ok]
        hit = np.isfinite(t) & (r >= 1) & (r < 40)
        sim = np.linalg.norm(o[hit] + t[hit, None] * d[hit], axis=1)
        i = tid[hit] // 2
        rows.append(np.c_[sim - r[hit], sf.count[i], sf.count[i] / sf.neighbourhood[i], sf.offset[i]])
    dr, n, share, off = np.concatenate(rows).T
    bad, good = dr < -0.05, np.abs(dr) < 0.03
    lines = [f"scene v1 (no snap), HEAP-1 validation scans {', '.join(map(str, scans))}, 10 s window, 1-40 m, floor: "
             f"{len(dr)} hits, {bad.mean():.1%} more than 5 cm in front of the real return, {good.mean():.1%} within 3 cm",
             f"  {'':48s} {'within 3 cm':>12s} {'> 5 cm in front':>16s}"]
    for name, v in [("returns in the hit voxel (median)", n), ("its share of the neighbourhood's returns (median)", share),
                    ("its centre off the neighbourhood plane (median, cm)", off * 100)]:
        lines.append(f"  {name:48s} {np.median(v[good]):12.3f} {np.median(v[bad]):16.3f}")
    sp = n < 5
    lines.append("  hits on voxels with 2-4 returns, by how far the voxel's centre is off its neighbourhood plane:")
    for lo, hi in [(0, 0.01), (0.01, 0.02), (0.02, 0.04), (0.04, 1.0)]:
        m = sp & (off >= lo) & (off < hi)
        lines.append(f"    {lo * 100:g}-{hi * 100:g} cm ({m.sum() / sp.sum():5.1%} of them): {bad[m].mean():5.1%} more than "
                     f"5 cm in front, {good[m].mean():5.1%} within 3 cm")
    return lines


def by_surface(out, labels_dir):
    """The floor on validation scans by protocol surface class (labels from scripts/label_surfaces.py)."""
    sys.path.insert(0, str(ROOT))
    from beamcheck.labels import CLASSES
    rows = {c: [] for c in CLASSES + ("unlabelled",)}
    for f in sorted(out.glob("scan_*.npz")):
        z = np.load(f)
        lf = labels_dir / f.name
        cls = np.load(lf)["cls"] if lf.exists() else np.full(z["real_range"].shape, -1)
        r, s = z["real_range"], z["floor_range"]
        ok = np.isfinite(r) & np.isfinite(s) & (r >= 1) & (r < 40)
        i = z["floor_incidence"].astype(float)
        for k, c in enumerate(CLASSES + ("unlabelled",)):
            m = ok & ((cls == k) if c != "unlabelled" else (cls < 0))
            rows[c].append(np.c_[(s - r)[m], i[m], z["floor_count"][m]])
    total = sum(sum(len(x) for x in v) for v in rows.values())
    lines = [f"current scene, the same 31 validation scans, floor by surface class (hard: pavement, gravel/dirt, "
             f"building wall); {total} hits", f"  {'class':18s} {'hits':>6s} {'|dr|':>7s} {'|dr cos i|':>10s} "
             f"{'1/cos i':>8s} {'> 20 cm':>8s} {'2-4 ret.':>8s}"]
    for c, v in rows.items():
        if not sum(len(x) for x in v):
            continue
        dr, inc, cnt = np.concatenate(v).T
        sec = 1 / np.cos(np.radians(np.minimum(inc, 89.5)))
        lines.append(f"  {c:18s} {len(dr) / total:6.1%} {np.median(np.abs(dr)) * 100:5.2f}cm "
                     f"{np.median(np.abs(dr) / sec) * 100:8.2f}cm {np.median(sec):8.2f} {np.mean(np.abs(dr) > 0.2):8.1%} "
                     f"{np.mean(cnt < 5):8.1%}")
    return lines


def main():
    lines = ["scene v1 (surfels not snapped onto their neighbourhood plane)",
             f"HEAP-1 validation scans {SCANS} (k % 20 == 10, not held out); real ranges 1-40 m; floor step only",
             "window = scans within this many seconds of the scan are left out of its scene (the protocol uses 10 s)",
             ""]
    for w in WINDOWS:
        out = ROOT / "out" / "HEAP-1" / f"diag-w{w}"
        subprocess.run([sys.executable, str(ROOT / "scripts" / "run_ladder.py"), "--scans", SCANS, "--window", w,
                        "--no-snap", "--out", str(out)], check=True, stdout=subprocess.DEVNULL)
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

    for title, folder, flag in [("scene v1 (no snap)", "val31-dlio", "--no-snap"),
                                 ("current scene (snapped)", "val31-snap", "--snap")]:
        out = ROOT / "out" / "HEAP-1" / folder
        subprocess.run([sys.executable, str(ROOT / "scripts" / "run_ladder.py"), "--scans", SCANS_31, flag,
                        "--out", str(out)], check=True, stdout=subprocess.DEVNULL)
        lines += breakdown(out, title) + [""]
    lines += fringe() + [""]
    lines += by_surface(ROOT / "out" / "HEAP-1" / "val31-snap", ROOT / "out" / "HEAP-1" / "labels")
    text = "\n".join(lines)
    print(text)
    (ROOT / "results" / "floor_diagnostics.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
