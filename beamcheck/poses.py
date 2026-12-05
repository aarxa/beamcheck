"""Sensor trajectories: pose of the Hesai frame in the DLIO map at any time, by interpolation.

GrandTour ships DLIO twice: `dlio_map_odometry` once per scan (stamped at the scan start) and `dlio_tf` at
100 Hz. At the scan stamps `dlio_tf` is the exact inverse of the odometry (same rotation to 1e-5 deg, same
position to 5 um), so it is T_hesai_map. Point-to-plane alignment of scans taken seconds apart confirms the
odometry is the pose of the `hesai_lidar` frame itself (1.7 cm median, against 6 to 16 cm for the box frame).

Inside a sweep, use the odometry, interpolated. The 100 Hz samples between scans are propagated and jump back at
every scan stamp (median 0.6 deg and 9 cm in 1 ms on HEAP-1), and during fast turns they show about half the
rotation that both the odometry and the robot's leg state estimator agree on. During 21-47 deg/s turns, raw
scans corrected with the interpolated odometry line up with a scan 2.5 s later to 1.48 cm median (6.4 cm 90th
percentile) point-to-plane, against 2.63 (10.3) cm with one pose per scan, 4.13 (13.6) cm with the 100 Hz stream,
and 1.45 (6.6) cm for the dataset's own `hesai_points_undistorted` (results/check_motion.txt).
"""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from . import grandtour as gt


@dataclass
class Trajectory:
    t: np.ndarray            # (N,) seconds, increasing
    rot: Rotation            # N rotations, sensor -> map
    pos: np.ndarray          # (N, 3) sensor origin in the map

    def __post_init__(self):
        self._slerp = Slerp(self.t, self.rot)

    def at(self, times):
        """(Rotation, positions) at the given times, interpolated (slerp + linear); clamped to the ends."""
        times = np.clip(np.asarray(times, float), self.t[0], self.t[-1])
        return self._slerp(times), np.stack([np.interp(times, self.t, self.pos[:, i]) for i in range(3)], 1)

    def single(self, time):
        """A trajectory that stays at the pose of one instant (the 'whole sweep at one pose' sensor model)."""
        r, p = self.at([time])
        return Static(r, p[0])


@dataclass
class Static:
    rot: Rotation
    pos: np.ndarray

    def at(self, times):
        n = np.size(times)
        return Rotation.from_quat(np.tile(self.rot.as_quat().reshape(1, 4), (n, 1))), np.tile(self.pos, (n, 1))


SOURCES = ("dlio", "refined")


def load(mission, source="dlio"):
    """'dlio': DLIO's per-scan odometry. 'refined': the same after scripts/refine_poses.py."""
    if source == "dlio":
        return dlio(mission)
    if source == "refined":
        z = np.load(gt.mission_dir(mission) / "derived" / "poses_refined.npz")
        return Trajectory(z["t"], Rotation.from_quat(z["quat"]), z["pos"])
    raise ValueError(f"unknown pose source {source!r}; one of {SOURCES}")


def dlio(mission, rate="odometry"):
    """DLIO trajectory of the Hesai frame: the per-scan odometry (default) or the 100 Hz dlio_tf (rate='tf')."""
    if rate == "odometry":
        t = gt.array(mission, "dlio_map_odometry", "timestamp").all()
        q = gt.array(mission, "dlio_map_odometry", "pose_orien").all()
        p = gt.array(mission, "dlio_map_odometry", "pose_pos").all()
        return Trajectory(t, Rotation.from_quat(q), p)
    t = gt.array(mission, "dlio_tf", "timestamp").all()
    q = gt.array(mission, "dlio_tf", "rotation").all()
    p = gt.array(mission, "dlio_tf", "translation").all()
    inv = Rotation.from_quat(q).inv()                 # dlio_tf is T_hesai_map; invert to T_map_hesai
    order = np.argsort(t, kind="stable")
    t, keep = np.unique(t[order], return_index=True)
    idx = order[keep]
    return Trajectory(t, inv[idx], -inv[idx].apply(p[idx]))
