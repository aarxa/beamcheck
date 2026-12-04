"""Simulate one Hesai scan through the ladder of sensor models, against a leave-out surfel scene.

Every model fills the same 32 x 2000 firing grid as the real scan (xt32.real_grid with the full beam model):
the same blocks at the same encoder azimuths and, from step C on, the same firing times.

  floor   each real return's own beam (lens point and direction), pose interpolated to its firing time:
          only scene and pose error, no sensor model
  A       generic table (+15 to -16 deg in 1 deg steps, no azimuth offsets), beams from the sensor origin,
          the whole sweep at the pose of the scan's timestamp
  B1      A with the unit's calibration file (per-channel elevation and azimuth offsets)
  B2      B1 with beams starting at the lens in the spinning head (found from the data, xt32.LENS)
  C       B2 with every firing at its own time, pose interpolated per firing

A simulated return is the closest surfel hit within the sensor's range limits, reported in the sensor frame
the way the driver reports it (lens point + range x direction), then put through the dataset's self filter.
"""
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from . import scene, xt32

RAYCAST = Path(__file__).resolve().parents[1] / "build" / "raycast_cpu"
STEPS = ["floor", "A", "B1", "B2", "C"]
COVERAGE_M = 0.10


def cast(tris, rays, tmax=xt32.RANGE_MAX):
    """Closest hit per ray: (range, triangle index); inf and -1 on a miss."""
    with tempfile.TemporaryDirectory() as d:
        np.save(f"{d}/tris.npy", np.asarray(tris, np.float32))
        np.save(f"{d}/rays.npy", np.asarray(rays, np.float32))
        subprocess.run([str(RAYCAST), "--tris", f"{d}/tris.npy", "--rays", f"{d}/rays.npy", "--out", f"{d}/h",
                        "--tmax", str(tmax)], check=True, capture_output=True)
        return np.load(f"{d}/h_t.npy"), np.load(f"{d}/h_id.npy")


def grid_beams(model, grid):
    """Lens points and unit directions (sensor frame) of all 32 x 2000 firings under a beam model."""
    az = grid.block_azimuth[None, :] + model.azimuth_offset[:, None]
    ring = np.broadcast_to(np.arange(xt32.RINGS)[:, None], az.shape)
    return model.origins(az), model.directions(ring, az)


def beams(step, scan, grid, cal, traj):
    """Per firing cell: sensor-frame origin and direction, and the pose (rotation, position) it is cast from."""
    if step == "floor":
        _, _, o_pt, r = xt32.unproject(scan.xyz, scan.ring, cal)
        cell = scan.ring * xt32.STEPS + xt32.block_steps(scan, cal)[0]
        o = np.full((xt32.RINGS * xt32.STEPS, 3), np.nan)
        d = np.full_like(o, np.nan)
        o[cell], d[cell] = o_pt, (scan.xyz - o_pt) / r[:, None]
        o, d = o.reshape(xt32.RINGS, xt32.STEPS, 3), d.reshape(xt32.RINGS, xt32.STEPS, 3)
    else:
        model = {"A": xt32.nominal(), "B1": xt32.calibration_file(), "B2": cal, "C": cal}[step]
        o, d = grid_beams(model, grid)
    times = grid.fire_time if step in ("floor", "C") else np.full(grid.fire_time.shape, scan.stamp)
    rot, pos = traj.at(times.ravel())
    return o, d, rot, pos


def simulate(scan, grid, surf, tris_origin, traj, cal=None, steps=STEPS, side=scene.SURFEL_SIDE):
    """Simulated grids for each step: range (NaN = no return), incidence (deg) and hit surfel index."""
    cal = cal or xt32.calibrated()
    out, rays, parts = {}, [], []
    for step in steps:
        o, d, rot, pos = beams(step, scan, grid, cal, traj)
        ok = np.isfinite(d[..., 0]).ravel()
        om = rot.apply(np.nan_to_num(o.reshape(-1, 3))) + pos - tris_origin
        dm = rot.apply(np.nan_to_num(d.reshape(-1, 3)))
        rays.append(np.c_[om, dm][ok])
        parts.append((step, o, d, ok, dm))
    tris = scene.triangles(surf.centre - tris_origin, surf.normal, side)
    t, tid = cast(tris, np.concatenate(rays))
    start = 0
    for step, o, d, ok, dm in parts:
        n = ok.sum()
        tt = np.full(ok.size, np.inf)
        ii = np.full(ok.size, -1)
        tt[ok], ii[ok] = t[start:start + n], tid[start:start + n]
        start += n
        hit = np.isfinite(tt) & (tt >= xt32.RANGE_MIN)
        p = o.reshape(-1, 3) + np.where(hit, tt, 0)[:, None] * d.reshape(-1, 3)
        hit &= ~xt32.self_filtered(np.nan_to_num(p))
        rng = np.where(hit, np.linalg.norm(p, axis=1), np.nan)
        s = np.where(hit, ii // 2, -1)
        cosi = np.abs(np.einsum("ni,ni->n", surf.normal[np.maximum(s, 0)], dm))
        inc = np.where(hit, np.degrees(np.arccos(np.clip(cosi, 0, 1))), np.nan)
        out[step] = dict(range=rng.reshape(grid.range.shape).astype(np.float32),
                         incidence=inc.reshape(grid.range.shape).astype(np.float16),
                         surfel=s.reshape(grid.range.shape).astype(np.int32))
    return out


def coverage(scan, grid, surf, traj, cal=None):
    """Per real return: is a surfel centre within COVERAGE_M of where it lands in the map?"""
    cal = cal or xt32.calibrated()
    o, d, rot, pos = beams("floor", scan, grid, cal, traj)
    r = grid.range.ravel()
    have = np.isfinite(r)
    # the real point in the map: the reported point placed with its firing's pose
    p = rot.apply(np.nan_to_num(grid.xyz.reshape(-1, 3))) + pos
    tree = cKDTree(surf.centre)
    dist, _ = tree.query(p[have], distance_upper_bound=COVERAGE_M)
    cov = np.zeros(r.size, bool)
    cov[np.where(have)[0]] = np.isfinite(dist)
    return cov.reshape(grid.range.shape)
