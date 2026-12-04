#!/usr/bin/env python3
"""Which motion correction makes raw XT32 scans line up best?

For the fastest turns in the first 480 scans of HEAP-1 (where the dataset's own corrected scans are downloaded),
each scan is placed in the map and compared with a scan 2.5 s later by point-to-plane distance on planar patches.
The later scan is always corrected the same way (interpolated odometry), so only the scan under test changes:

  one pose per scan           the whole sweep at the scan-start pose
  100 Hz dlio_tf              per-firing pose from DLIO's 100 Hz stream
  interpolated odometry       per-firing pose interpolated between DLIO's per-scan poses (beamcheck's choice)
  dataset undistorted         `hesai_points_undistorted`, placed at whichever reference time in the sweep fits best

Held-out scans (every 20th) are skipped. Writes results/check_motion.txt.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from beamcheck import grandtour as gt, poses, xt32

M = gt.HEAP_1


def point_to_plane(ref, pts):
    """Median and 90th percentile (cm) distance of pts to planes fitted to 12-neighbourhoods of ref."""
    tree = cKDTree(ref)
    _, nn = tree.query(ref, k=12)
    nb = ref[nn]
    c = nb.mean(1)
    x = nb - c[:, None]
    ev, evec = np.linalg.eigh(np.einsum("nki,nkj->nij", x, x) / 12)
    planar = ev[:, 0] < 0.05 * ev[:, 1]
    d, j = tree.query(pts, distance_upper_bound=0.3)
    ok = np.isfinite(d)
    j = j[ok]
    keep = planar[j]
    r = np.abs(np.einsum("ni,ni->n", pts[ok][keep] - c[j][keep], evec[j][keep][:, :, 0]))
    return np.median(r) * 100, np.percentile(r, 90) * 100


def main():
    S, U = xt32.Scans(M), xt32.Scans(M, "hesai_points_undistorted")
    odo, tf100 = poses.dlio(M, "odometry"), poses.dlio(M, "tf")
    turn = np.degrees(np.linalg.norm(gt.array(M, "dlio_map_odometry", "twist_ang").all(), axis=1))
    cand = [k for k in np.argsort(-turn[:470]) if k > 20 and k % 20 and (k + 25) % 20]
    picks = cand[:40:5]

    def placed(k, traj, single=False):
        sc = S[k]
        t = np.full(len(sc.xyz), sc.stamp) if single else xt32.point_fire_times(sc)
        r, p = traj.at(t)
        return r.apply(sc.xyz) + p

    lines = ["scan  turn deg/s   one pose per scan   100 Hz dlio_tf   interpolated odometry   dataset undistorted",
             "                   (median / p90 cm, point-to-plane against a scan 2.5 s later)"]
    rows = []
    for k in picks:
        ref = placed(k + 25, odo)
        res = [point_to_plane(ref, placed(k, odo, single=True)), point_to_plane(ref, placed(k, tf100)),
               point_to_plane(ref, placed(k, odo))]
        tf = xt32.point_fire_times(S[k])
        und = U[k].xyz
        best = min(point_to_plane(ref, odo.at([t])[0].apply(und) + odo.at([t])[1]) for t in np.linspace(tf.min(), tf.max(), 9))
        res.append(best)
        rows.append(res)
        lines.append(f"{k:4d}  {turn[k]:10.1f}   " + "   ".join(f"{m:5.2f} / {p:5.2f}      " for m, p in res))
    mean = np.mean(rows, 0)
    lines.append("mean              " + "   ".join(f"{m:5.2f} / {p:5.2f}      " for m, p in mean))
    text = "\n".join(lines)
    print(text)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "check_motion.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
