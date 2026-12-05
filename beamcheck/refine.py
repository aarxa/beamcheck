"""Make DLIO's trajectory consistent between passes: a pose graph over 2 s slices.

DLIO is accurate over a few seconds but drifts between passes over the same ground, so a scene built from
scans more than 10 s away sits a few centimetres off the surfaces a held-out scan sees. Here every 2 s slice
gets a small rigid correction, applied in the map frame. The corrections are found from:

- loop edges: point-to-plane ICP between the clouds of two slices at least 4 s apart that see the same
  place (robust weights, outliers and degenerate pairs rejected);
- motion edges: DLIO's own slice-to-slice motion, trusted to MOTION_SIGMA per step;
- a weak prior that keeps the mean correction near zero (the gauge).

Clouds are built only from scans that are neither held out (k % 20 == 0) nor validation scans
(k % 20 == 10), so the refined pose of a scored scan owes nothing to its own returns beyond what DLIO
already used. Each correction acts as p -> p + w x (p - c) + t about its slice's centre c (linearised in the
graph, applied exactly afterwards), and is interpolated in time between slice centres.
"""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

from . import poses, xt32
from .scene import _slices, placed_beams

CLOUD_VOXEL = 0.10                 # m, downsampling of each slice's cloud
CLOUD_RANGE = (1.0, 40.0)          # m, returns used
MIN_GAP = 2                        # slices (4 s) between the two slices of a loop edge
MAX_DIST = 10.0                    # m between slice centres for a loop edge
PARTNERS = 8                       # loop edges tried per slice
ICP_SIGMA = 0.02                   # m, residual scale of the robust ICP weights
ICP_EFFECTIVE_POINTS = 100         # an edge counts as this many independent points (residuals are correlated)
MOTION_SIGMA = (np.radians(0.05), 0.01)   # rad, m per 2 s step
PRIOR_SIGMA = (np.radians(1.0), 1.0)


def skew(a):
    return np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])


@dataclass
class Cloud:
    centre: np.ndarray       # sensor position at the slice's middle, map frame
    time: float              # slice middle
    points: np.ndarray       # (n, 3) downsampled returns, map frame (DLIO)
    normals: np.ndarray      # (n, 3)
    planar: np.ndarray       # (n,) bool: flat neighbourhood


def slice_clouds(mission, model=None, traj=None, progress=True):
    model, traj = model or xt32.calibrated(), traj or poses.dlio(mission)
    scans = xt32.Scans(mission)
    out = []
    for s, idx in enumerate(_slices(scans)):
        use = [k for k in idx if k % 10]
        pts = []
        for k in use:
            o, d, r = placed_beams(scans[k], model, traj)
            ok = (r >= CLOUD_RANGE[0]) & (r <= CLOUD_RANGE[1])
            pts.append(o[ok] + d[ok] * r[ok, None])
        p = np.concatenate(pts)
        v = np.floor(p / CLOUD_VOXEL).astype(np.int64)
        _, inv, cnt = np.unique(v, axis=0, return_inverse=True, return_counts=True)
        inv = inv.ravel()
        q = np.stack([np.bincount(inv, p[:, i]) for i in range(3)], 1) / cnt[:, None]
        q = q[cnt >= 2]
        _, nn = cKDTree(q).query(q, k=16)
        x = q[nn] - q[nn].mean(1, keepdims=True)
        ev, evec = np.linalg.eigh(np.einsum("nki,nkj->nij", x, x) / 16)
        t_mid = 0.5 * (scans.stamps[idx[0]] + scans.stamps[idx[-1]] + 0.1)
        _, c = traj.at([t_mid])
        out.append(Cloud(c[0], t_mid, q, evec[:, :, 0], ev[:, 0] < 0.05 * ev[:, 1]))
        if progress and s % 25 == 0:
            print(f"cloud {s}: {len(q)} points", flush=True)
    return out


@dataclass
class Edge:
    i: int
    j: int
    omega: np.ndarray        # measured correction of j relative to i (rotation vector), pivot c_j
    tau: np.ndarray
    info: np.ndarray         # (6, 6) information of (omega, tau)
    inliers: int
    residual: float          # median |point-to-plane| after alignment, m


def icp(src, tgt, pivot, iters=30):
    """Rigid alignment of src points onto tgt's planar points (point-to-plane, Cauchy weights).

    Returns (R, t, H, inliers, median residual) for p -> R (p - pivot) + pivot + t, with H the 6 x 6
    information of a small (omega, tau) about the result, or None when it does not converge."""
    sel = tgt.planar
    tp, tn = tgt.points[sel], tgt.normals[sel]
    tree = cKDTree(tp)
    R, t = np.eye(3), np.zeros(3)
    for it in range(iters):
        maxd = 0.5 if it < 8 else (0.25 if it < 16 else 0.12)
        q = (src - pivot) @ R.T + pivot + t
        d, j = tree.query(q, distance_upper_bound=maxd)
        ok = np.isfinite(d)
        if ok.sum() < 500:
            return None
        qo, n = q[ok], tn[j[ok]]
        r = np.einsum("ni,ni->n", qo - tp[j[ok]], n)
        A = np.c_[np.cross(qo - pivot, n), n]
        w = 1.0 / (1.0 + (r / ICP_SIGMA) ** 2)
        H = (A * w[:, None]).T @ A
        g = (A * w[:, None]).T @ r
        dx = -np.linalg.solve(H + 1e-9 * np.eye(6), g)
        Rd = Rotation.from_rotvec(dx[:3]).as_matrix()
        R, t = Rd @ R, Rd @ t + dx[3:]
        if it >= 16 and np.linalg.norm(dx[:3]) < 1e-6 and np.linalg.norm(dx[3:]) < 1e-5:
            break
    inl = np.abs(r) < 0.05
    return R, t, H / ICP_SIGMA ** 2, int(inl.sum()), float(np.median(np.abs(r)))


def loop_edges(clouds, progress=True):
    c = np.array([cl.centre for cl in clouds])
    pairs = []
    for i in range(len(clouds)):
        cand = [j for j in range(i + MIN_GAP, len(clouds)) if np.linalg.norm(c[j] - c[i]) < MAX_DIST]
        if len(cand) > PARTNERS:
            cand = [cand[k] for k in np.linspace(0, len(cand) - 1, PARTNERS).round().astype(int)]
        pairs += [(i, j) for j in cand]
    edges, rejected = [], 0
    rng = np.random.default_rng(0)
    for n_done, (i, j) in enumerate(pairs):
        src = clouds[j].points
        if len(src) > 40000:
            src = src[rng.choice(len(src), 40000, replace=False)]
        res = icp(src, clouds[i], clouds[j].centre)
        if res is None:
            rejected += 1
            continue
        R, t, H, inl, med = res
        ev = np.linalg.eigvalsh(H)
        omega = Rotation.from_matrix(R).as_rotvec()
        # keep converged, plausible, well-constrained alignments
        if inl < 3000 or med > 0.03 or np.degrees(np.linalg.norm(omega)) > 1.0 or np.linalg.norm(t) > 0.5 \
                or ev[0] < 1e-3 * ev[-1]:
            rejected += 1
            continue
        info = H * ICP_EFFECTIVE_POINTS / max(inl, 1)
        edges.append(Edge(i, j, omega, t, info, inl, med))
        if progress and n_done % 200 == 0:
            print(f"pair {n_done} of {len(pairs)}: {len(edges)} kept, {rejected} rejected", flush=True)
    return edges, len(pairs)


def _blocks(i, j, ci, cj):
    """Jacobian blocks of the linearised relative correction (pivot c_j) w.r.t. x_i and x_j."""
    Ji, Jj = np.zeros((6, 6)), np.zeros((6, 6))
    Ji[:3, :3] = -np.eye(3)
    Ji[3:, :3] = -skew(ci - cj)
    Ji[3:, 3:] = -np.eye(3)
    Jj[:3, :3] = np.eye(3)
    Jj[3:, 3:] = np.eye(3)
    return Ji, Jj


def solve(clouds, edges, irls=6):
    """Per-slice corrections x_s = (omega_s, tau_s), least squares over loop, motion and prior terms."""
    n = len(clouds)
    c = np.array([cl.centre for cl in clouds])
    motion = np.diag([MOTION_SIGMA[0] ** -2] * 3 + [MOTION_SIGMA[1] ** -2] * 3)
    prior = np.diag([PRIOR_SIGMA[0] ** -2] * 3 + [PRIOR_SIGMA[1] ** -2] * 3)
    weights = np.ones(len(edges))
    for _ in range(irls):
        H = np.zeros((6 * n, 6 * n))
        b = np.zeros(6 * n)

        def add(i, j, m, info):
            Ji, Jj = _blocks(i, j, c[i], c[j])
            si, sj = slice(6 * i, 6 * i + 6), slice(6 * j, 6 * j + 6)
            H[si, si] += Ji.T @ info @ Ji
            H[sj, sj] += Jj.T @ info @ Jj
            H[si, sj] += Ji.T @ info @ Jj
            H[sj, si] += Jj.T @ info @ Ji
            b[si] += Ji.T @ info @ m
            b[sj] += Jj.T @ info @ m

        for s in range(n - 1):
            add(s, s + 1, np.zeros(6), motion)
        for e, w in zip(edges, weights):
            add(e.i, e.j, np.r_[e.omega, e.tau], e.info * w)
        for s in range(n):
            H[6 * s:6 * s + 6, 6 * s:6 * s + 6] += prior
        x = np.linalg.solve(H, b).reshape(n, 6)
        # Cauchy reweighting of loop edges on their Mahalanobis residual
        maha = []
        for e in edges:
            Ji, Jj = _blocks(e.i, e.j, c[e.i], c[e.j])
            r = Ji @ x[e.i] + Jj @ x[e.j] - np.r_[e.omega, e.tau]
            maha.append(np.sqrt(r @ e.info @ r))
        maha = np.array(maha)
        weights = 1.0 / (1.0 + (maha / 3.0) ** 2)
    return x, maha, weights


def corrected(traj, clouds, x):
    """DLIO's trajectory with each slice's correction applied, interpolated in time between slice centres."""
    tc = np.array([cl.time for cl in clouds])
    c = np.array([cl.centre for cl in clouds])
    Rc = Rotation.from_rotvec(x[:, :3])
    tr = c + x[:, 3:] - Rc.apply(c)                     # p -> R (p - c) + c + tau  ==  R p + tr
    tq = np.clip(traj.t, tc[0], tc[-1])
    Rq = Slerp(tc, Rc)(tq)
    tt = np.stack([np.interp(tq, tc, tr[:, i]) for i in range(3)], 1)
    return poses.Trajectory(traj.t.copy(), Rq * traj.rot, Rq.apply(traj.pos) + tt)
