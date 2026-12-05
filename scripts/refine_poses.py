#!/usr/bin/env python3
"""Refine DLIO's trajectory into one that is consistent between passes (beamcheck/refine.py).

Writes data/<mission>/derived/poses_refined.npz (use with --poses refined) and results/refine_poses_<mission>.txt.
Slice clouds and ICP edges are cached in data/<mission>/derived/refine/.
"""
import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from beamcheck import grandtour as gt, poses, refine

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--mission", default="HEAP-1")
args = ap.parse_args()
M = gt.MISSIONS.get(args.mission, args.mission)
cache = gt.mission_dir(M) / "derived" / "refine"
cache.mkdir(parents=True, exist_ok=True)
traj = poses.dlio(M)

t0 = time.time()
f = cache / "clouds.pkl"
if f.exists():
    clouds = pickle.loads(f.read_bytes())
else:
    clouds = refine.slice_clouds(M, traj=traj)
    f.write_bytes(pickle.dumps(clouds))
print(f"{len(clouds)} slice clouds ({time.time() - t0:.0f} s)", flush=True)

t0 = time.time()
f = cache / "edges.pkl"
if f.exists():
    edges, tried = pickle.loads(f.read_bytes())
else:
    edges, tried = refine.loop_edges(clouds)
    f.write_bytes(pickle.dumps((edges, tried)))
print(f"{len(edges)} loop edges kept of {tried} tried ({time.time() - t0:.0f} s)", flush=True)

x, maha, w = refine.solve(clouds, edges)
new = refine.corrected(traj, clouds, x)
np.savez(gt.mission_dir(M) / "derived" / "poses_refined.npz", t=new.t, quat=new.rot.as_quat(), pos=new.pos)

rot = np.degrees(np.linalg.norm(x[:, :3], axis=1))
_, p_old = traj.at([cl.time for cl in clouds])
_, p_new = new.at([cl.time for cl in clouds])
shift = np.linalg.norm(p_new - p_old, axis=1)
gap = np.array([abs(e.j - e.i) for e in edges])
lines = [f"{args.mission}: {len(clouds)} slices of 2 s; held-out and validation scans left out of every cloud",
         f"loop edges: {len(edges)} kept of {tried} tried (ICP between slices >= {2 * refine.MIN_GAP} s apart, "
         f"centres within {refine.MAX_DIST:g} m); slice gap median {np.median(gap) * 2:.0f} s, max {gap.max() * 2} s",
         f"ICP median point-to-plane residual of kept edges: median {np.median([e.residual for e in edges]) * 100:.2f} cm",
         f"edge Mahalanobis residual after solving: median {np.median(maha):.2f}, 90th pct {np.percentile(maha, 90):.2f}; "
         f"edges down-weighted below 0.5: {int(np.sum(w < 0.5))}",
         f"slice corrections: rotation median {np.median(rot):.3f} deg, max {rot.max():.3f} deg; "
         f"sensor moved median {np.median(shift) * 100:.1f} cm, max {shift.max() * 100:.1f} cm"]
text = "\n".join(lines)
print(text)
(ROOT / "results" / f"refine_poses_{args.mission}.txt").write_text(text + "\n")
