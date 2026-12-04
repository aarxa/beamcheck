"""carve_cpu counts a beam against a triangle it went clean through, and not against the surface it ended on."""
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from test_raycast_cpu import grid_wall

EXE = Path(__file__).resolve().parents[1] / "build" / "carve_cpu"


def passes(tris, rays, gap=0.15, off_plane=0.1):
    with tempfile.TemporaryDirectory() as d:
        np.save(f"{d}/tris.npy", np.asarray(tris, np.float32))
        np.save(f"{d}/rays.npy", np.asarray(rays, np.float32))
        subprocess.run([str(EXE), "--tris", f"{d}/tris.npy", "--rays", f"{d}/rays.npy", "--out", f"{d}/p",
                        "--gap", str(gap), "--off-plane", str(off_plane)], check=True, capture_output=True)
        count = np.zeros(len(tris), int)
        count[np.load(f"{d}/p_0_id.npy")] = np.load(f"{d}/p_0_n.npy")
        return count


def test_pass_through_stray_triangle_only():
    wall = grid_wall(5.0)
    stray = np.array([[[3.0, -0.5, -0.5], [3.0, 0.5, -0.5], [3.0, 0.0, 0.5]]])
    tris = np.concatenate([wall, stray])
    rng = np.random.default_rng(1)
    d = np.c_[np.ones(500), rng.uniform(-0.05, 0.05, (500, 2))]
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    r = 5.0 / d[:, 0]                                  # each beam ends on the wall
    c = passes(tris, np.c_[np.zeros((500, 3)), d, r])
    assert c[-1] == 500                                # all went through the stray triangle
    assert c[:-1].sum() == 0                           # none counted against the wall they ended on


def test_grazing_beam_is_not_counted_against_its_own_surface():
    # ground at z = -1 and a sliver 2 cm above it near the end point; the beam ends on the ground at 10 m
    x = np.linspace(0, 20, 41)
    ground = np.array([[[a, -1, -1], [b, -1, -1], [b, 1, -1]] for a, b in zip(x[:-1], x[1:])] +
                      [[[a, -1, -1], [b, 1, -1], [a, 1, -1]] for a, b in zip(x[:-1], x[1:])])
    sliver = np.array([[[9.0, -1, -0.98], [10.0, -1, -0.98], [10.0, 1, -0.98]],
                       [[9.0, -1, -0.98], [10.0, 1, -0.98], [9.0, 1, -0.98]]])
    end = np.array([10.0, 0.0, -1.0])
    d = end / np.linalg.norm(end)
    c = passes(np.concatenate([ground, sliver]), [[0, 0, 0, *d, np.linalg.norm(end)]])
    assert c.sum() == 0
