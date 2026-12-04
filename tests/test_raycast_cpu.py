"""The CPU raycaster against analytic answers: a wall of triangles at a known distance, and a miss."""
import subprocess
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "build" / "raycast_cpu"


def cast(tris, rays, tmax=200.0):
    with tempfile.TemporaryDirectory() as d:
        np.save(f"{d}/tris.npy", tris.astype(np.float32))
        np.save(f"{d}/rays.npy", rays.astype(np.float32))
        subprocess.run([str(EXE), "--tris", f"{d}/tris.npy", "--rays", f"{d}/rays.npy", "--out", f"{d}/hits",
                        "--tmax", str(tmax)], check=True, capture_output=True)
        return np.load(f"{d}/hits_t.npy"), np.load(f"{d}/hits_id.npy")


def grid_wall(x, n=50, size=10.0):
    """A wall in the plane X = x made of 2 n^2 triangles, centred on the X axis."""
    s = np.linspace(-size / 2, size / 2, n + 1)
    tris = []
    for i in range(n):
        for j in range(n):
            a, b = [x, s[i], s[j]], [x, s[i + 1], s[j]]
            c, d = [x, s[i + 1], s[j + 1]], [x, s[i], s[j + 1]]
            tris += [[a, b, c], [a, c, d]]
    return np.array(tris)


def test_wall_distance_and_miss():
    rng = np.random.default_rng(0)
    tris = np.concatenate([grid_wall(5.0), grid_wall(8.0)])       # the nearer wall must win
    d = np.c_[np.ones(1000), rng.uniform(-0.4, 0.4, (1000, 2))]
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    rays = np.c_[np.zeros((1000, 3)), d]
    rays = np.r_[rays, [[0, 0, 0, -1, 0, 0]]]                       # pointing away: a miss
    t, idx = cast(tris, rays)
    expected = 5.0 / d[:, 0]
    assert np.abs(t[:-1] - expected).max() < 1e-4
    assert (idx[:-1] < 2 * 50 * 50).all()
    assert np.isinf(t[-1]) and idx[-1] == -1


def test_tmax():
    t, idx = cast(grid_wall(5.0), np.array([[0, 0, 0, 1, 0, 0]]), tmax=4.0)
    assert np.isinf(t[0]) and idx[0] == -1
