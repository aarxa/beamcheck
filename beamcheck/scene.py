"""Scenes made of surfels (small oriented squares) from real scans, leaving out the scans near a held-out one.

Every motion-corrected return of a mission goes into a 5 cm voxel. Each voxel keeps its point count and first
and second moments, separately for each 2 s slice of the mission. The scene for a held-out scan at time t is
the whole mission minus the slices that overlap [t - 10 s, t + 10 s], so it is built only from scans more than
10 s away (scans 10 to 12 s away can be left out too, never kept in).

Free space. A voxel hit by a few returns can still be empty most of the time: a person walking past, the
robot's own legs, grass. So every real beam of the mission is also cast through a surfel scene made from all
the voxels, and each voxel counts the beams that went clean through it (crossed it well before their own
return, with their return off its plane; native/src/carve_cpu.cpp). Pass counts are kept per slice too, so a
held-out scene only uses passes from the slices it is allowed to use.

A voxel becomes a surfel when it holds at least MIN_POINTS returns and no more passes than MAX_PASS_RATIO
times its returns: facing the normal of the plane fitted to the returns in the 3 x 3 x 3 voxels around it,
centred on its own returns' mean moved onto that plane (SNAP), SURFEL_SIDE wide. Without the snap, voxels
holding a few stray returns sit a few centimetres in front of well-seen surfaces and beams stop on them early.
"""
import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import grandtour as gt, poses, xt32

VOXEL = 0.05
SLICE_S = 2.0
EXCLUDE_S = 10.0
MIN_POINTS = 2
MIN_NEIGHBOURHOOD = 6
MAX_PASS_RATIO = 1.0
SURFEL_SIDE = 1.5 * VOXEL
SNAP = True                        # see surfels(); chosen on validation scans (results/scene_snap_check.txt)
FRINGE = None
SNAP_BELOW = None                  # tested, not kept: results/ground_geometry_check.txt
OWN_PLANE_FROM = None              # tested, not kept: results/ground_geometry_check.txt
PASS_GAP, PASS_OFF_PLANE = 0.15, 0.10     # carve_cpu --gap, --off-plane (m)

_OFF = 1 << 20
CARVE = Path(__file__).resolve().parents[1] / "build" / "carve_cpu"


def keys(ijk):
    """Pack integer voxel coordinates (each within +-2^20) into one int64."""
    ijk = np.asarray(ijk, np.int64) + _OFF
    return (ijk[:, 0] << 42) | (ijk[:, 1] << 21) | ijk[:, 2]


def unkey(k):
    k = np.asarray(k, np.int64)
    return np.stack([(k >> 42) & 0x1FFFFF, (k >> 21) & 0x1FFFFF, k & 0x1FFFFF], 1) - _OFF


# moments per voxel: n, sum(d) (3), sum(d d^T) (xx yy zz xy xz yz), sum(intensity); d = point - voxel centre
NM = 11


def _sum_by_key(k, cols):
    u, inv = np.unique(k, return_inverse=True)
    cols = cols.reshape(len(k), -1)
    out = np.zeros((len(u), cols.shape[1]))
    for c in range(cols.shape[1]):
        out[:, c] = np.bincount(inv, cols[:, c].astype(np.float64), minlength=len(u))
    return u, out


def _moments(points, intensity):
    ijk = np.floor(points / VOXEL).astype(np.int64)
    d = points - (ijk + 0.5) * VOXEL
    cols = np.c_[np.ones(len(d)), d, d * d, d[:, 0] * d[:, 1], d[:, 0] * d[:, 2], d[:, 1] * d[:, 2], intensity]
    return _sum_by_key(keys(ijk), cols)


def cache_dir(mission, pose_source="dlio"):
    """Voxel cache for one pose source (poses.SOURCES): DLIO's in derived/voxels, others beside it."""
    return gt.mission_dir(mission) / "derived" / ("voxels" if pose_source == "dlio" else f"voxels-{pose_source}")


def _slices(scans):
    slice_of = np.floor((scans.stamps - scans.stamps[0]) / SLICE_S).astype(int)
    return [np.where(slice_of == s)[0] for s in range(slice_of.max() + 1)]


def placed_beams(sc, model, traj):
    """A real scan's beams in the map: lens point, unit direction and range from the lens, per return."""
    _, _, o, r = xt32.unproject(sc.xyz, sc.ring, model)
    d = (sc.xyz - o) / r[:, None]
    rot, pos = traj.at(xt32.point_fire_times(sc, model))
    return rot.apply(o) + pos, rot.apply(d), r


def build_slices(mission, pose_source="dlio", model=None, progress=True):
    """Voxel moments of every 2 s slice of a mission, cached under data/<mission>/derived/voxels*."""
    model, traj = model or xt32.calibrated(), poses.load(mission, pose_source)
    out = cache_dir(mission, pose_source)
    out.mkdir(parents=True, exist_ok=True)
    scans = xt32.Scans(mission)
    table = []
    for s, idx in enumerate(_slices(scans)):
        f = out / f"slice_{s:04d}.npz"
        table.append(dict(slice=s, first=int(idx[0]), last=int(idx[-1]),
                          t0=float(scans.stamps[idx[0]]), t1=float(scans.stamps[idx[-1]] + 0.1)))
        if f.exists():
            continue
        pts, inten = [], []
        for k in idx:
            sc = scans[k]
            o, d, r = placed_beams(sc, model, traj)
            pts.append(o + d * r[:, None])
            inten.append(sc.intensity)
        u, m = _moments(np.concatenate(pts), np.concatenate(inten))
        np.savez(f, keys=u, moments=m.astype(np.float32))
        if progress:
            print(f"slice {s}: scans {idx[0]}-{idx[-1]}, {len(u)} voxels", flush=True)
    (out / "slices.json").write_text(json.dumps(table))
    return table


def build_passes(mission, pose_source="dlio", model=None, batch=40, progress=True):
    """Per slice, how many of its beams went clean through each voxel of the all-scans surfel scene."""
    model, traj = model or xt32.calibrated(), poses.load(mission, pose_source)
    out = cache_dir(mission, pose_source)
    tmp = out / "tmp"
    tmp.mkdir(exist_ok=True)
    n_slices = len(json.loads((out / "slices.json").read_text()))
    sf = surfels(_merge([_load_slice(out, s) for s in range(n_slices)]), carve=False)
    origin = np.round(sf.centre.mean(0))
    np.save(tmp / "tris.npy", triangles(sf.centre - origin, sf.normal))
    scans = xt32.Scans(mission)
    groups = _slices(scans)
    for b0 in range(0, len(groups), batch):
        todo = [s for s in range(b0, min(b0 + batch, len(groups))) if not (out / f"pass_{s:04d}.npz").exists()]
        if not todo:
            continue
        files = []
        for s in todo:
            beams = [placed_beams(scans[k], model, traj) for k in groups[s]]
            rays = np.concatenate([np.c_[o - origin, d, r] for o, d, r in beams]).astype(np.float32)
            np.save(tmp / f"rays_{s}.npy", rays)
            files.append(str(tmp / f"rays_{s}.npy"))
        subprocess.run([str(CARVE), "--tris", str(tmp / "tris.npy"), "--rays", ",".join(files),
                        "--out", str(tmp / "pass"), "--gap", str(PASS_GAP), "--off-plane", str(PASS_OFF_PLANE)],
                       check=True)
        for i, s in enumerate(todo):
            tid, n = np.load(tmp / f"pass_{i}_id.npy"), np.load(tmp / f"pass_{i}_n.npy")
            u, p = _sum_by_key(sf.keys[tid // 2], n.astype(np.float64))
            np.savez(out / f"pass_{s:04d}.npz", keys=u, passes=p[:, 0].astype(np.float32))
            (tmp / f"rays_{s}.npy").unlink()
        if progress:
            print(f"passes: slices {todo[0]}-{todo[-1]} done", flush=True)
    shutil.rmtree(tmp)


def _load_slice(d, s, passes=False):
    z = np.load(d / f"{'pass' if passes else 'slice'}_{s:04d}.npz")
    return z["keys"], (z["passes"] if passes else z["moments"])


@dataclass
class Voxels:
    keys: np.ndarray     # (V,) sorted
    m: np.ndarray        # (V, NM) float64 moments relative to each voxel's centre
    p: np.ndarray        # (V,) beams that went clean through the voxel


def _merge(parts, pass_parts=()):
    """Sum slices. Passes are only kept for voxels that also have returns in these slices."""
    u, m = _sum_by_key(np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]))
    v = Voxels(u, m, np.zeros(len(u)))
    if pass_parts:
        pk, pp = _sum_by_key(np.concatenate([p[0] for p in pass_parts]), np.concatenate([p[1] for p in pass_parts]))
        j = np.searchsorted(u, pk)
        j[j >= len(u)] = 0
        ok = u[j] == pk
        v.p[j[ok]] = pp[ok, 0]
    return v


class Mission:
    """A mission's voxel totals (and pass counts, if built), ready to build leave-out scenes.

    Only the totals stay in memory; the few slices a scene leaves out are read from the cache when needed."""

    def __init__(self, mission, pose_source="dlio"):
        self.dir = d = cache_dir(mission, pose_source)
        self.table = json.loads((d / "slices.json").read_text())
        n = len(self.table)
        self.has_passes = all((d / f"pass_{s:04d}.npz").exists() for s in range(n))
        self.all = _merge([_load_slice(d, s) for s in range(n)],
                          [_load_slice(d, s, passes=True) for s in range(n)] if self.has_passes else ())

    def excluded(self, t, window=EXCLUDE_S):
        return [s["slice"] for s in self.table if s["t1"] > t - window and s["t0"] < t + window]

    def voxels_without(self, t, window=EXCLUDE_S, centre=None, radius=None):
        """Moments and passes of the whole mission minus every slice overlapping [t - window, t + window].

        With centre and radius, only voxels within `radius` (horizontally) of `centre`, cropped before anything
        is copied (the same voxels as crop() afterwards, with less memory)."""
        ex = self.excluded(t, window)
        if centre is None:
            v = Voxels(self.all.keys, self.all.m.copy(), self.all.p.copy())
        else:
            v = crop(self.all, centre, radius)
        if ex:
            parts = [_load_slice(self.dir, s) for s in ex]
            mk, mm = _sum_by_key(np.concatenate([q[0] for q in parts]), np.concatenate([q[1] for q in parts]))
            j = np.minimum(np.searchsorted(v.keys, mk), len(v.keys) - 1)
            ok = v.keys[j] == mk
            v.m[j[ok]] -= mm[ok]
            if self.has_passes:
                parts = [_load_slice(self.dir, s, passes=True) for s in ex]
                pk, pp = _sum_by_key(np.concatenate([q[0] for q in parts]), np.concatenate([q[1] for q in parts]))
                j = np.searchsorted(v.keys, pk)
                j[j >= len(v.keys)] = 0
                ok = v.keys[j] == pk
                v.p[j[ok]] -= pp[ok, 0]
        keep = v.m[:, 0] > 0.5
        return Voxels(v.keys[keep], v.m[keep], np.maximum(v.p[keep], 0))


def crop(v, centre, radius):
    """Voxels whose centre is within `radius` of `centre` (horizontally)."""
    c = (unkey(v.keys)[:, :2] + 0.5) * VOXEL
    keep = np.sum((c - np.asarray(centre)[:2]) ** 2, 1) <= radius ** 2
    return Voxels(v.keys[keep], v.m[keep], v.p[keep])


def _absolute(v):
    """Per voxel: n, sum(x) and sum(x x^T) about a global origin, float64."""
    c = (unkey(v.keys) + 0.5) * VOXEL
    n, s1 = v.m[:, 0], v.m[:, 1:4]
    xx, yy, zz, xy, xz, yz = v.m[:, 4:10].T
    S2 = np.empty((len(n), 3, 3))
    S2[:, 0, 0], S2[:, 1, 1], S2[:, 2, 2] = xx, yy, zz
    S2[:, 0, 1] = S2[:, 1, 0] = xy
    S2[:, 0, 2] = S2[:, 2, 0] = xz
    S2[:, 1, 2] = S2[:, 2, 1] = yz
    # sum (c + d)(c + d)^T = S2 + c s1^T + s1 c^T + n c c^T
    S2 = S2 + np.einsum("ni,nj->nij", c, s1) + np.einsum("ni,nj->nij", s1, c) + n[:, None, None] * np.einsum("ni,nj->nij", c, c)
    return n, s1 + n[:, None] * c, S2


@dataclass
class Surfels:
    keys: np.ndarray
    centre: np.ndarray       # (S, 3)
    normal: np.ndarray       # (S, 3) unit
    count: np.ndarray        # returns in the voxel
    passes: np.ndarray       # beams that went clean through it
    intensity: np.ndarray    # mean reflectivity (0..255)
    planarity: np.ndarray    # 1 - smallest / middle eigenvalue of the neighbourhood
    neighbourhood: np.ndarray  # returns in the 3 x 3 x 3 voxels around it (itself included)
    offset: np.ndarray       # distance of its centre from the neighbourhood's plane, m


def surfels(v, carve=True, max_pass_ratio=MAX_PASS_RATIO, min_points=MIN_POINTS, snap=SNAP, fringe=FRINGE,
            snap_below=SNAP_BELOW, own_plane_from=OWN_PLANE_FROM):
    """Surfels for the voxels in v that hold enough returns (and, with carve, are not mostly free space).

    snap: move each surfel's centre onto the plane fitted to its 3 x 3 x 3 neighbourhood.
    snap_below: only snap voxels holding fewer returns than this (None: all).
    own_plane_from: voxels holding at least this many returns face the plane fitted to their own returns and
    sit on their own mean, instead of the neighbourhood's (None: never).
    fringe: (share, offset) or None. Drop a voxel holding less than `share` of its neighbourhood's returns
    whose centre sits more than `offset` metres off the neighbourhood's plane: the thin layer of stray
    returns in front of and behind a well-seen surface.
    """
    keep = v.m[:, 0] >= min_points
    if carve:
        keep &= v.p <= max_pass_ratio * v.m[:, 0]
    v = Voxels(v.keys[keep], v.m[keep], v.p[keep])
    n, s1, s2 = _absolute(v)
    ijk = unkey(v.keys)
    N, S1, S2 = n.copy(), s1.copy(), s2.copy()
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx == dy == dz == 0:
                    continue
                nk = keys(ijk + np.array([dx, dy, dz]))
                j = np.searchsorted(v.keys, nk)
                j[j >= len(v.keys)] = 0
                hit = v.keys[j] == nk
                N[hit] += n[j[hit]]
                S1[hit] += s1[j[hit]]
                S2[hit] += s2[j[hit]]
    mu = S1 / N[:, None]
    cov = S2 / N[:, None, None] - np.einsum("ni,nj->nij", mu, mu)
    ev, evec = np.linalg.eigh(cov)
    ok = N >= MIN_NEIGHBOURHOOD
    planarity = 1 - ev[:, 0] / np.maximum(ev[:, 1], 1e-12)
    centre = s1 / n[:, None]
    normal = evec[:, :, 0]
    signed = np.einsum("ni,ni->n", centre - mu, normal)
    offset = np.abs(signed)
    if fringe is not None:
        ok &= ~((n < fringe[0] * N) & (offset > fringe[1]))
    if snap:
        move = np.ones(len(n), bool) if snap_below is None else n < snap_below
        centre = centre - (signed * move)[:, None] * normal
    if own_plane_from is not None:
        own = n >= own_plane_from
        c_own = s1[own] / n[own, None]
        _, ev_own = np.linalg.eigh(s2[own] / n[own, None, None] - np.einsum("ni,nj->nij", c_own, c_own))
        centre[own], normal[own] = c_own, ev_own[:, :, 0]
    return Surfels(v.keys[ok], centre[ok], normal[ok], n[ok], v.p[ok], (v.m[:, 10] / n)[ok],
                   planarity[ok], N[ok], offset[ok])


def triangles(centre, normal, side=SURFEL_SIDE):
    """Two triangles per surfel (surfel i is triangles 2i and 2i + 1): a square of the given side in its plane."""
    a = np.where(np.abs(normal[:, 2:3]) < 0.9, np.array([[0, 0, 1.0]]), np.array([[1.0, 0, 0]]))
    u = np.cross(normal, a)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    w = np.cross(normal, u)
    h = side / 2
    p00, p10 = centre - h * u - h * w, centre + h * u - h * w
    p11, p01 = centre + h * u + h * w, centre - h * u + h * w
    tris = np.stack([np.stack([p00, p10, p11], 1), np.stack([p00, p11, p01], 1)], 1)
    return tris.reshape(-1, 3, 3).astype(np.float32)
