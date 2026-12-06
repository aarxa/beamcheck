"""Surface labels: fisheye projection, occlusion and class-boundary rules on a synthetic camera."""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from beamcheck import labels  # noqa: E402


def camera(k=(-0.06, 0.003, -0.001, 0.0)):
    return labels.Camera("test", np.array([984.0, 984.0]), np.array([960.0, 640.0]), np.array(k),
                         (1920, 1280), Rotation.identity(), np.zeros(3))


def test_equidistant_projection_matches_the_model():
    cam = camera(k=(0, 0, 0, 0))
    th = np.radians([0.0, 10.0, 30.0, 50.0])
    p = np.c_[np.sin(th), np.zeros(4), np.cos(th)] * 7.0
    u, v, t, ok = cam.project(p)
    assert np.allclose(t, th)
    assert np.allclose(u - 960.0, 984.0 * th)          # pure equidistant: radius = f * theta
    assert np.allclose(v, 640.0) and ok.all()
    # a point behind the camera is never in the image
    assert not cam.project(np.array([[0.0, 0.0, -5.0]]))[3][0]


def test_occluded_and_edge_points_stay_unlabelled():
    cam = camera()
    pose = (Rotation.identity(), np.zeros(3))
    pts = np.array([[0.0, 0.0, 10.0],                  # clear view of earth
                    [0.0, 0.0, 5.0],                   # in front of it on the same pixel: hides the first
                    [2.0, 0.0, 8.0],                   # far from both, on earth
                    [4.0, 0.0, 10.0],                  # on the wall, away from the class edge
                    [3.0, 0.0, 10.0]])                 # on the earth / wall edge
    u = cam.project(pts)[0]
    edge = int(round(u[4]))
    seg = np.full((1280, 1920), 13, np.uint8)          # ADE20K "earth" left of the edge ...
    seg[:, edge:] = 0                                  # ... and "wall" from it on
    assert u[3] > edge + labels.EDGE_PX + 1 and u[2] < edge - labels.EDGE_PX - 1
    ade, cam_of = labels.label_points(pts, [cam], [pose], [seg])
    assert ade.tolist() == [255, 13, 13, 0, 255]
    assert cam_of.tolist() == [-1, 0, 0, 0, -1]


def test_ade_map_covers_the_hard_classes():
    names = {0: "wall", 1: "building", 6: "road", 13: "earth", 34: "rock", 61: "bridge", 12: "person"}
    for a in sorted({a for ade in labels.ADE.values() for a in ade} - set(names.values())):
        names[150 + len(names)] = a
    lut = labels.protocol_lut(names)
    hard = {labels.CLASSES.index(c) for c in labels.HARD}
    assert {lut[0], lut[1], lut[6], lut[13]} <= hard
    assert lut[34] == lut[61] == lut[12] == labels.CLASSES.index("other")
