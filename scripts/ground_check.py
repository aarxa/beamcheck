#!/usr/bin/env python3
"""Can a different ground model bring the floor on hard surfaces under 2 cm? Validation scans only.

Eight validation scans (k % 20 == 10, never scored), the protocol's 10 s window, floor step only, real returns
at 1-40 m with a surface label (scripts/label_surfaces.py).

Part 1, where the error comes from: for each labelled hit, which voxel the floor's beam stopped in, relative
to the voxel that holds the real return; and what the error would be if the beam stopped on its own voxel's
geometry (the oracle), with three plane models: the 3 x 3 x 3 neighbourhood plane (the current snap), the
voxel's own mean with the neighbourhood normal (no snap), and the plane fitted to the voxel's own returns.

Part 2, the floor under other scene models, each cast like the real scene:
  snap<N           only voxels with fewer than N returns are snapped onto the neighbourhood plane
  own>=N           voxels with N or more returns face their own plane, on their own mean
  side S           surfel squares S cm wide instead of 7.5
  ground mesh      near-horizontal surfels (normal within 35 deg of vertical) become one triangle mesh: the
                   lowest per 5 cm column, heights from its plane at the column centre, neighbours joined where
                   their heights differ by at most 8 cm; near-horizontal surfels within 10 cm of a meshed
                   column's vertex are dropped, the rest stay surfels
  ground mesh, own heights   the same with unsnapped surfels (each voxel's own mean)

Per-scan results are kept in out/HEAP-1/ground_check/. Writes results/ground_geometry_check.txt.
"""
import gc
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from beamcheck import grandtour as gt, labels, poses, scene, simulate, xt32  # noqa: E402

SCANS = [210, 510, 810, 1110, 1410, 1710, 2010, 2310]
V = scene.VOXEL
CLASSES = ["gravel/dirt", "pavement", "building wall", "grass"]
VARIANTS = {          # name: (surfels kwargs, surfel side, ground mesh: None, "snapped" or "own")
    "current scene": (dict(), scene.SURFEL_SIDE, None),
    "snap<5": (dict(snap_below=5), scene.SURFEL_SIDE, None),
    "snap<10": (dict(snap_below=10), scene.SURFEL_SIDE, None),
    "snap<20": (dict(snap_below=20), scene.SURFEL_SIDE, None),
    "snap<10, own>=10": (dict(snap_below=10, own_plane_from=10), scene.SURFEL_SIDE, None),
    "snap<20, own>=20": (dict(snap_below=20, own_plane_from=20), scene.SURFEL_SIDE, None),
    "side 5": (dict(), 0.05, None),
    "side 6": (dict(), 0.06, None),
    "ground mesh": (dict(), scene.SURFEL_SIDE, "snapped"),
    "ground mesh, own heights": (dict(), scene.SURFEL_SIDE, "own"),
}


def column(ij):
    return (ij[:, 0] + (1 << 20)) * (1 << 21) + (ij[:, 1] + (1 << 20))


def ground_mesh(sf, max_tilt_deg=35.0, max_step=0.08, fold=0.10):
    """(triangles (T, 3, 3), mask of surfels the mesh replaces)."""
    idx = np.where(np.abs(sf.normal[:, 2]) >= np.cos(np.radians(max_tilt_deg)))[0]
    ijk = scene.unkey(sf.keys[idx])
    cxy = (ijk[:, :2] + 0.5) * V
    nrm = sf.normal[idx] * np.sign(sf.normal[idx, 2:3])
    c = sf.centre[idx]
    z = c[:, 2] - (nrm[:, 0] * (cxy[:, 0] - c[:, 0]) + nrm[:, 1] * (cxy[:, 1] - c[:, 1])) / nrm[:, 2]
    col = column(ijk)
    order = np.lexsort((z, col))
    low = order[np.r_[True, col[order][1:] != col[order][:-1]]]         # lowest per column, sorted by column
    vcol, vz, vert, vij = col[low], z[low], np.c_[cxy[low], z[low]], ijk[low, :2]

    def find(di, dj):
        k = column(vij + np.array([di, dj]))
        j = np.minimum(np.searchsorted(vcol, k), len(vcol) - 1)
        return np.where(vcol[j] == k, j, -1)

    a, b, cc, d = np.arange(len(vcol)), find(1, 0), find(1, 1), find(0, 1)
    tris, meshed = [], np.zeros(len(vcol), bool)
    for p, q, r in [(a, b, cc), (a, cc, d)]:
        ok = (q >= 0) & (r >= 0)
        p, q, r = p[ok], q[ok], r[ok]
        zz = np.c_[vz[p], vz[q], vz[r]]
        ok = zz.max(1) - zz.min(1) <= max_step
        p, q, r = p[ok], q[ok], r[ok]
        tris.append(np.stack([vert[p], vert[q], vert[r]], 1))
        meshed[p] = meshed[q] = meshed[r] = True
    j = np.minimum(np.searchsorted(vcol, col), len(vcol) - 1)
    fold_in = meshed[j] & (vcol[j] == col) & (np.abs(c[:, 2] - vz[j]) <= fold)
    replaced = np.zeros(len(sf.keys), bool)
    replaced[idx[fold_in]] = True
    return np.concatenate(tris), replaced


def floor_ranges(tris, rays, ok, o2, d2):
    """Simulated floor range per cell (NaN = no return), and the raw hit distance and triangle per ray."""
    t, tid = simulate.cast(tris, rays)
    tt = np.full(ok.size, np.inf)
    tt[ok] = t
    hit = np.isfinite(tt) & (tt >= xt32.RANGE_MIN)
    p = o2 + np.where(hit, tt, 0)[:, None] * d2
    hit &= ~xt32.self_filtered(p)
    return np.where(hit, np.linalg.norm(p, axis=1), np.nan), t, tid


def neighbourhood(vk):
    n, s1, s2 = scene._absolute(vk)
    ijk = scene.unkey(vk.keys)
    N, S1, S2 = n.copy(), s1.copy(), s2.copy()
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx == dy == dz == 0:
                    continue
                nk = scene.keys(ijk + np.array([dx, dy, dz]))
                j = np.minimum(np.searchsorted(vk.keys, nk), len(vk.keys) - 1)
                h = vk.keys[j] == nk
                N[h] += n[j[h]]
                S1[h] += s1[j[h]]
                S2[h] += s2[j[h]]
    mu = S1 / N[:, None]
    nb_normal = np.linalg.eigh(S2 / N[:, None, None] - np.einsum("ni,nj->nij", mu, mu))[1][:, :, 0]
    c_own = s1 / n[:, None]
    ev, evec = np.linalg.eigh(s2 / n[:, None, None] - np.einsum("ni,nj->nij", c_own, c_own))
    return n, mu, nb_normal, c_own, evec[:, :, 0], np.sqrt(np.maximum(ev[:, 0], 0))


def one_scan(k, S, traj, cal, mis):
    """Part 1 rows and part 2 (dr, class) per variant for one scan."""
    sc = S[k]
    grid = xt32.real_grid(sc, cal)
    _, p0 = traj.at([sc.stamp])
    org = p0[0]
    v = mis.voxels_without(sc.stamp, centre=org, radius=xt32.RANGE_MAX)
    cls = np.load(ROOT / "out" / "HEAP-1" / "labels" / f"scan_{k:04d}.npz")["cls"].ravel()
    real = grid.range.ravel()
    near = np.isfinite(real) & (real >= 1) & (real < 40) & (cls >= 0)
    o, d, rot, pos = simulate.beams("floor", sc, grid, cal, traj)
    ok = np.isfinite(d[..., 0]).ravel()
    o2, d2 = np.nan_to_num(o.reshape(-1, 3)), np.nan_to_num(d.reshape(-1, 3))
    om, dm = rot.apply(o2) + pos, rot.apply(d2)
    rays = np.c_[om - org, dm][ok]

    # part 1 (current scene)
    sf = scene.surfels(v)
    fr, t, tid = floor_ranges(scene.triangles(sf.centre - org, sf.normal), rays, ok, o2, d2)
    hit_s = np.full(ok.size, -1)
    hit_s[ok] = np.where(np.isfinite(t), tid // 2, -1)
    m = near & np.isfinite(fr)
    p_real = rot.apply(np.nan_to_num(grid.xyz.reshape(-1, 3))) + pos
    r_lens = np.einsum("ni,ni->n", p_real - om, dm)
    rv = np.floor(p_real[m] / V).astype(np.int64)
    cheb = np.abs(scene.unkey(sf.keys[hit_s[m]]) - rv).max(1)
    keep = (v.m[:, 0] >= scene.MIN_POINTS) & (v.p <= scene.MAX_PASS_RATIO * v.m[:, 0])
    vk = scene.Voxels(v.keys[keep], v.m[keep], v.p[keep])
    n, mu, nbn, c_own, own_n, own_sig = neighbourhood(vk)
    rk = scene.keys(rv)
    j = np.minimum(np.searchsorted(vk.keys, rk), len(vk.keys) - 1)
    found = vk.keys[j] == rk
    n, mu, nbn, c_own, own_n, own_sig = n[j], mu[j], nbn[j], c_own[j], own_n[j], own_sig[j]
    del vk

    def along(c, nrm):
        den = np.einsum("ni,ni->n", nrm, dm[m])
        return np.einsum("ni,ni->n", nrm, c - om[m]) / np.where(np.abs(den) > 1e-6, den, np.nan) - r_lens[m]
    part1 = np.c_[cls[m], fr[m] - real[m], found, cheb, along(mu, nbn), along(c_own, nbn),
                  np.where(n >= 5, along(c_own, own_n), np.nan), n, own_sig, np.abs(np.einsum("ni,ni->n", nbn, dm[m]))]

    # part 2
    part2 = {}
    for i, (name, (kw, side, mesh)) in enumerate(VARIANTS.items()):
        s = scene.surfels(v, **kw) if kw else sf
        st = scene.triangles(s.centre - org, s.normal, side)
        del s
        if mesh:      # the mesh replaces near-horizontal surfels; the rest stay the current scene's
            mt, replaced = ground_mesh(scene.surfels(v, snap=False) if mesh == "own" else sf)
            st = np.concatenate([st[np.repeat(~replaced, 2)], (mt - org).astype(np.float32)])
            del mt, replaced
        part2[f"v{i}"] = np.c_[(floor_ranges(st, rays, ok, o2, d2)[0] - real)[near], cls[near]]
        del st
        gc.collect()
    return part1, part2


def main():
    M = gt.HEAP_1
    S, traj, cal, mis = xt32.Scans(M), poses.dlio(M), xt32.calibrated(), scene.Mission(M)
    cache = ROOT / "out" / "HEAP-1" / "ground_check"
    cache.mkdir(parents=True, exist_ok=True)
    part1, part2 = [], {name: [] for name in VARIANTS}
    for k in SCANS:
        f = cache / f"scan_{k:04d}.npz"
        if not f.exists():
            p1, p2 = one_scan(k, S, traj, cal, mis)
            np.savez(f, part1=p1, **p2)
            gc.collect()
        z = np.load(f)
        part1.append(z["part1"])
        for i, name in enumerate(VARIANTS):
            part2[name].append(z[f"v{i}"])
        print(f"scan {k} done", flush=True)

    names = labels.CLASSES
    A = np.concatenate(part1)
    lines = [f"HEAP-1 validation scans {', '.join(map(str, SCANS))} (k % 20 == 10, never scored), 10 s window, "
             "floor step, labelled real returns at 1-40 m", "",
             "part 1: where the floor's beam stops, and the error if it stopped on its own voxel's geometry"]
    med = lambda x: np.nanmedian(np.abs(x)) * 100
    for cname in CLASSES:
        a = A[A[:, 0] == names.index(cname)]
        _, dr, found, cheb, d_nb, d_mean, d_own, cnt, sig, cosi = a.T
        f = found > 0
        g = f & (cnt >= 5)
        lines += [f"{cname}: {len(a)} hits, floor median |dr| {med(dr):.2f} cm, median dr {np.median(dr) * 100:+.2f} cm; "
                  f"the real return's voxel is in the scene for {f.mean():.1%}"]
        for lab, mm in [("stopped in the real return's voxel", cheb == 0), ("stopped in a neighbouring voxel", cheb == 1),
                        ("stopped 2 or more voxels away", cheb >= 2)]:
            lines.append(f"  {lab:36s} {mm.mean():6.1%} of hits, median |dr| {med(dr[mm]):6.2f} cm, "
                         f"median dr {np.median(dr[mm]) * 100:+6.2f} cm")
        lines += [f"  oracle, stopped on its own voxel (voxel in the scene): neighbourhood plane {med(d_nb[f]):.2f} cm, "
                  f"own mean with neighbourhood normal {med(d_mean[f]):.2f} cm",
                  f"  oracle, voxels with 5+ returns ({g.mean():.0%} of hits): own plane {med(d_own[g]):.2f} cm, "
                  f"neighbourhood plane {med(d_nb[g]):.2f} cm",
                  f"  returns' scatter about their own voxel's plane (sqrt of the smallest eigenvalue): median "
                  f"{np.median(sig[g]) * 100:.2f} cm; median 1 / cos(incidence) {np.median(1 / np.maximum(cosi[f], 0.01)):.2f}"]
    hard = [names.index(c) for c in labels.HARD]
    lines += ["", "part 2: floor median |dr| (cm) under other scene models, the same returns",
              f"  {'scene':26s} {'all':>6s} {'p90':>6s} {'missed':>7s} {'hard':>6s} {'gravel':>7s} {'wall':>6s} "
              f"{'pavement':>8s} {'grass':>6s} {'median dr hard':>15s}"]
    for name, parts in part2.items():
        a = np.concatenate(parts)
        dr, c = a[:, 0], a[:, 1]
        hit = np.isfinite(dr)
        mm = lambda sel: np.median(np.abs(dr[hit & sel])) * 100
        h = np.isin(c, hard)
        lines.append(f"  {name:26s} {mm(np.ones(len(dr), bool)):6.2f} {np.percentile(np.abs(dr[hit]), 90) * 100:6.1f} "
                     f"{1 - hit.mean():7.1%} {mm(h):6.2f} {mm(c == names.index('gravel/dirt')):7.2f} "
                     f"{mm(c == names.index('building wall')):6.2f} {mm(c == names.index('pavement')):8.2f} "
                     f"{mm(c == names.index('grass')):6.2f} {np.median(dr[hit & h]) * 100:+15.2f}")
    text = "\n".join(lines)
    print(text)
    (ROOT / "results" / "ground_geometry_check.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
