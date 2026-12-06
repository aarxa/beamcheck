#!/usr/bin/env python3
"""Simulate scans of a mission through the floor and steps A to C, each against its own leave-out scene.

  --scans held-out     every 20th scan (k % 20 == 0): the scored set
  --scans validation   k % 20 == 10: used to choose scene settings, never scored

Writes one file per scan to out/<mission>/<set>-<window>s/scan_<k>.npz (real grid, simulated grids, coverage),
skipping scans already done. scripts/score.py turns them into numbers.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from beamcheck import grandtour as gt, poses, scene, simulate, xt32

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--mission", default="HEAP-1")
ap.add_argument("--scans", default="held-out", help="held-out, validation, or a comma list of scan indices")
ap.add_argument("--poses", default="dlio", choices=poses.SOURCES, help="trajectory (and scene cache) to use")
ap.add_argument("--window", type=float, default=scene.EXCLUDE_S, help="leave out scans within this many seconds")
ap.add_argument("--radius", type=float, default=xt32.RANGE_MAX, help="scene crop radius around the sensor (m)")
ap.add_argument("--max-pass-ratio", type=float, default=scene.MAX_PASS_RATIO)
ap.add_argument("--snap", action=argparse.BooleanOptionalAction, default=scene.SNAP,
                help="move surfels onto their neighbourhood's plane")
ap.add_argument("--fringe", type=float, nargs=2, default=scene.FRINGE, metavar=("SHARE", "OFFSET"),
                help="drop voxels with less than SHARE of their neighbourhood's returns, OFFSET m off its plane")
ap.add_argument("--side", type=float, default=scene.SURFEL_SIDE, help="surfel square side (m)")
ap.add_argument("--limit", type=int, default=0, help="only the first N scans of the set")
ap.add_argument("--out", default=None)
args = ap.parse_args()

M = gt.MISSIONS.get(args.mission, args.mission)
S = xt32.Scans(M)
if args.scans == "held-out":
    todo = [k for k in range(len(S)) if k % 20 == 0]
elif args.scans == "validation":
    todo = [k for k in range(len(S)) if k % 20 == 10]
else:
    todo = [int(k) for k in args.scans.split(",") if k.strip()]
if args.limit:
    todo = todo[:args.limit]
name = args.scans if args.scans in ("held-out", "validation") else "custom"
tag = f"{name}-{args.window:g}s" + ("" if args.poses == "dlio" else f"-{args.poses}")
out = Path(args.out) if args.out else ROOT / "out" / args.mission / tag
out.mkdir(parents=True, exist_ok=True)

todo = [k for k in todo if not (out / f"scan_{k:04d}.npz").exists()]
if not todo:
    sys.exit(0)
traj = poses.load(M, args.poses)
cal = xt32.calibrated()
mis = scene.Mission(M, args.poses)
if not mis.has_passes:
    sys.exit(f"no pass counts: run scripts/build_scene_cache.py --poses {args.poses} first")
odo_t = gt.array(M, "dlio_map_odometry", "timestamp").all()
turn = np.degrees(np.linalg.norm(gt.array(M, "dlio_map_odometry", "twist_ang").all(), axis=1))
speed = np.linalg.norm(gt.array(M, "dlio_map_odometry", "twist_lin").all(), axis=1)

for k in todo:
    f = out / f"scan_{k:04d}.npz"
    if f.exists():
        continue
    t0 = time.time()
    sc = S[k]
    grid = xt32.real_grid(sc, cal)
    _, p0 = traj.at([sc.stamp])
    v = scene.crop(mis.voxels_without(sc.stamp, args.window), p0[0], args.radius)
    surf = scene.surfels(v, max_pass_ratio=args.max_pass_ratio, snap=args.snap, fringe=args.fringe)
    sim = simulate.simulate(sc, grid, surf, p0[0], traj, cal, side=args.side)
    cov = simulate.coverage(sc, grid, surf, traj, cal)
    j = min(np.searchsorted(odo_t, sc.stamp), len(odo_t) - 1)
    arrays = dict(stamp=sc.stamp, position=p0[0], turn_dps=turn[j], speed=speed[j], real_range=grid.range.astype(np.float32),
                  real_intensity=grid.intensity, coverage=cov)
    for step, g in sim.items():
        s = g.pop("surfel")
        g["planarity"] = np.where(s >= 0, surf.planarity[np.maximum(s, 0)], np.nan).astype(np.float16)
        g["count"] = np.where(s >= 0, surf.count[np.maximum(s, 0)], 0).astype(np.int32)
        for key, a in g.items():
            arrays[f"{step}_{key}"] = a
    np.savez_compressed(f, **arrays)
    hit = np.isfinite(grid.range)
    print(f"scan {k}: {len(surf.keys)} surfels, coverage {cov[hit].mean():.3f}, {time.time() - t0:.0f} s", flush=True)
