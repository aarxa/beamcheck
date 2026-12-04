"""The beam model and its inverse agree, and the self filter matches the dataset's rule."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from beamcheck import xt32  # noqa: E402


def model():
    rng = np.random.default_rng(0)
    return xt32.BeamModel("test", 15.0 - np.arange(32) + rng.normal(0, 0.1, 32), rng.normal(0, 0.5, 32),
                          xt32.LENS.copy())


def test_unproject_inverts_the_beam_model():
    m = model()
    rng = np.random.default_rng(1)
    ring = rng.integers(0, 32, 5000)
    az = rng.uniform(0, 360, 5000)
    r = rng.uniform(0.5, 100, 5000)
    xyz = m.origins(az) + r[:, None] * m.directions(ring, az)
    az2, el2, _, r2 = xt32.unproject(xyz, ring, m)
    assert np.abs((az2 - az + 180) % 360 - 180).max() < 1e-4      # 0.2 mm at 100 m
    assert np.abs(el2 - m.elevation[ring]).max() < 1e-4
    assert np.abs(r2 - r).max() < 1e-6


def test_azimuth_is_clockwise_from_plus_y():
    d = xt32.nominal().directions(np.array([15, 15]), np.array([0.0, 90.0]))
    assert np.allclose(d, [[0, 1, 0], [1, 0, 0]], atol=1e-12)


def test_self_filter():
    pts = np.array([[0.0, 0.5, 0.0],          # inside the crop box
                    [5.0, 0.0, 0.0],          # far away
                    [0.0, 2.0, 0.0],          # 90 deg (atan2(y, x)), within 3 m: in the 70-110 sector
                    [0.0, 4.0, 0.0],          # same direction beyond 3 m
                    [2.0, 0.0, 0.0]])         # 0 deg, within 3 m, in no sector
    assert xt32.self_filtered(pts).tolist() == [True, False, True, False, False]
