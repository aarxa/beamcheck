"""Conventions of the pose-graph refinement: linearisation, ICP and applying corrections agree."""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from beamcheck import poses, refine  # noqa: E402


def apply(x, c, p):
    """Exact correction about pivot c: p -> R (p - c) + c + tau."""
    return Rotation.from_rotvec(x[:3]).apply(p - c) + c + x[3:]


def test_linearised_relative_correction_matches_exact_composition():
    rng = np.random.default_rng(0)
    ci, cj = rng.uniform(-30, 30, 3), rng.uniform(-30, 30, 3)
    xi = np.r_[rng.normal(0, 2e-4, 3), rng.normal(0, 2e-3, 3)]
    xj = np.r_[rng.normal(0, 2e-4, 3), rng.normal(0, 2e-3, 3)]
    # exact delta_i^-1 o delta_j, written about pivot c_j
    Ri, Rj = Rotation.from_rotvec(xi[:3]), Rotation.from_rotvec(xj[:3])
    omega = (Ri.inv() * Rj).as_rotvec()
    tau = Ri.inv().apply(cj + xj[3:] - ci - xi[3:]) + ci - cj
    Ji, Jj = refine._blocks(0, 1, ci, cj)
    lin = Ji @ xi + Jj @ xj
    assert np.abs(lin[:3] - omega).max() < 1e-6
    assert np.abs(lin[3:] - tau).max() < 1e-5          # second-order terms only (< 0.01 mm)


def test_solve_recovers_corrections_from_consistent_loop_edges():
    rng = np.random.default_rng(1)
    n = 8
    clouds = [refine.Cloud(np.r_[3.0 * s, rng.uniform(-2, 2), 0.0], float(s), np.zeros((0, 3)),
                           np.zeros((0, 3)), np.zeros(0, bool)) for s in range(n)]
    x_true = np.c_[rng.normal(0, 3e-4, (n, 3)), rng.normal(0, 3e-3, (n, 3))]
    x_true[0] = 0
    edges = []
    for i in range(n):
        for j in range(i + 2, n):
            Ji, Jj = refine._blocks(i, j, clouds[i].centre, clouds[j].centre)
            m = Ji @ x_true[i] + Jj @ x_true[j]
            edges.append(refine.Edge(i, j, m[:3], m[3:], np.eye(6) * 1e8, 10000, 0.01))
    x, maha, w = refine.solve(clouds, edges)
    # the gauge (a common rigid motion) is free up to the weak prior; compare relative corrections
    for i, j in [(0, 5), (2, 7), (1, 3)]:
        Ji, Jj = refine._blocks(i, j, clouds[i].centre, clouds[j].centre)
        assert np.allclose(Ji @ x[i] + Jj @ x[j], Ji @ x_true[i] + Jj @ x_true[j], atol=2e-4)


def box_corner(rng, n=6000):
    """Points on three orthogonal planes, with normals."""
    k = n // 3
    a = rng.uniform(0, 4, (k, 2))
    pts = np.r_[np.c_[a, np.zeros(k)], np.c_[a[:, 0], np.zeros(k), a[:, 1]], np.c_[np.zeros(k), a]]
    nrm = np.r_[np.tile([0, 0, 1.0], (k, 1)), np.tile([0, 1.0, 0], (k, 1)), np.tile([1.0, 0, 0], (k, 1))]
    return pts, nrm


def test_icp_recovers_a_known_motion():
    rng = np.random.default_rng(2)
    pts, nrm = box_corner(rng)
    tgt = refine.Cloud(np.zeros(3), 0.0, pts, nrm, np.ones(len(pts), bool))
    pivot = np.array([1.0, 1.0, 0.5])
    x = np.r_[np.radians([0.3, -0.2, 0.4]), 0.05, -0.03, 0.02]
    # the source is the target moved by the inverse of x, so ICP must find x
    R = Rotation.from_rotvec(x[:3])
    src = R.inv().apply(pts[::2] - pivot - x[3:]) + pivot
    res = refine.icp(src + rng.normal(0, 0.003, src.shape), tgt, pivot)
    assert res is not None
    Rf, tf, H, inl, med = res
    assert np.degrees(np.linalg.norm((Rotation.from_matrix(Rf) * R.inv()).as_rotvec())) < 0.02
    assert np.abs(tf - x[3:]).max() < 0.002


def test_corrected_applies_the_correction_at_slice_centres():
    t = np.linspace(0, 10, 101)
    traj = poses.Trajectory(t, Rotation.from_rotvec(np.c_[np.zeros(101), np.zeros(101), 0.05 * t]),
                            np.c_[t, np.zeros(101), np.ones(101)])
    clouds = [refine.Cloud(traj.at([tc])[1][0], tc, np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0, bool))
              for tc in (2.0, 5.0, 8.0)]
    x = np.array([[0, 0, 0.01, 0.1, 0, 0], [0.002, 0, 0, 0, 0.2, 0], [0, 0, 0, 0, 0, 0.3]])
    out = refine.corrected(traj, clouds, x)
    assert isinstance(out, poses.Trajectory)
    for s, cl in enumerate(clouds):
        r0, p0 = traj.at([cl.time])
        r1, p1 = out.at([cl.time])
        q = np.array([[3.0, -2.0, 1.5]])                  # a point in the sensor frame
        assert np.allclose(r1.apply(q) + p1, apply(x[s], cl.centre, r0.apply(q) + p0), atol=1e-9)
