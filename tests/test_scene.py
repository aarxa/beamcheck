"""Surfels from voxel moments: centres, normals, and the snap and fringe options."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from beamcheck import scene  # noqa: E402


def voxels(points):
    k, m = scene._moments(points, np.zeros(len(points)))
    return scene.Voxels(k, m, np.zeros(len(k)))


def ground(rng, n=40000, size=1.0, z=0.012):
    """A flat patch at height z with 3 mm noise."""
    return np.c_[rng.uniform(0, size, (n, 2)), z + rng.normal(0, 0.003, n)]


def test_flat_patch_gives_flat_surfels():
    sf = scene.surfels(voxels(ground(np.random.default_rng(0))))
    assert len(sf.keys) > 300
    assert np.abs(np.abs(sf.normal[:, 2]) - 1).max() < 1e-2
    assert np.abs(sf.centre[:, 2] - 0.012).max() < 0.003


def test_fringe_voxel_is_dropped_and_snap_moves_onto_the_plane():
    rng = np.random.default_rng(1)
    stray = np.array([[0.512, 0.512, 0.062], [0.514, 0.511, 0.063]])     # two returns 5 cm above the patch
    v = voxels(np.r_[ground(rng), stray])
    key = scene.keys(np.floor(stray[:1] / scene.VOXEL).astype(int))[0]
    plain = scene.surfels(v, snap=False)
    assert key in plain.keys                                            # kept without the options
    i = np.searchsorted(plain.keys, key)
    assert plain.offset[i] > 0.03
    snapped = scene.surfels(v, snap=True)
    assert abs(snapped.centre[np.searchsorted(snapped.keys, key), 2] - 0.012) < 0.01
    dropped = scene.surfels(v, fringe=(0.05, 0.02))
    assert key not in dropped.keys
    assert len(dropped.keys) == len(plain.keys) - 1                     # nothing else on the flat patch goes
