"""Hesai XT32 beam model and the 32 x 2000 firing grid.

Facts used here, each checked against the GrandTour data (scripts/fit_beam_model.py) or the PandarXT manual
(X01-en-261110):

- Azimuth is measured clockwise from +Y, seen from above (manual 3.1). The driver splits scans at encoder
  azimuth 200 deg (`frame_start_azimuth: 200`), and the first points of every scan sit there.
- One block = one firing of all 32 channels. Blocks are 0.18 deg (50 us) apart at 10 Hz, so a turn has 2000.
  A UDP packet holds 8 blocks; GrandTour's per-point time is the packet time t0, which is the start time of the
  packet's last block. Block m (1..8) starts at t0 - 50 (8 - m) us; channel n (1..32) fires
  5.632 + 1.512 (n - 1) + 0.368 us after its block starts (manual B.3, B.4).
- Each point is placed from a lens position in the spinning head, not from the sensor origin: 31.8 mm out from
  the spin axis and 13.4 mm against the spin direction. Undoing that offset makes every channel's elevation
  constant (0.005 deg rms, against 0.087 deg without it) and puts all channels of a block on one encoder
  azimuth (0.0001 deg rms, against 0.031 deg). Without it the bottom channel looks 0.17 deg higher than its
  calibration at the ranges it usually sees. results/beam_model.txt has the fit.
- Per-channel elevation and azimuth offsets come from the unit's angle-correction file, shipped in RSL's
  grand_tour_box repository (box_bringup/bringup_hesai/config/PandarXT-32.csv).
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import grandtour as gt

RINGS, STEPS = 32, 2000
AZ_STEP = 360.0 / STEPS            # deg per block at 10 Hz
SPLIT_AZ = 200.0                   # deg, where the driver starts a scan
BLOCK_US = 50.0
PACKET_BLOCKS = 8
RANGE_MIN, RANGE_MAX = 0.05, 120.0

# Lens position in the spinning head (tangential along the spin direction, radial, up), metres.
# Fitted by scripts/fit_beam_model.py on HEAP-1 scans that are not held out.
LENS = np.array([-0.01338, 0.03180, -0.00002])

CALIBRATION_CSV = gt.DATA / "calibration" / "PandarXT-32.csv"


def firetime_us(ring):
    """Firing time of 0-based channel `ring` after the start of its block (manual B.4)."""
    return 5.632 + 1.512 * np.asarray(ring) + 0.368


@dataclass
class BeamModel:
    name: str
    elevation: np.ndarray          # (32,) deg, ring 0 on top
    azimuth_offset: np.ndarray     # (32,) deg, added to the block azimuth
    lens: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def directions(self, ring, az):
        """Unit beam directions in the sensor frame for channels `ring` at beam azimuths `az` (deg)."""
        el, a = np.radians(self.elevation[ring]), np.radians(az)
        return np.stack([np.cos(el) * np.sin(a), np.cos(el) * np.cos(a), np.sin(el)], -1)

    def origins(self, az):
        """Beam start points (the lens) in the sensor frame at beam azimuths `az` (deg)."""
        return head_to_sensor(self.lens, az)


def head_to_sensor(offset, az):
    a = np.radians(np.asarray(az, float))
    s, c = np.sin(a), np.cos(a)
    t, r, u = offset
    return np.stack([t * c + r * s, -t * s + r * c, np.full_like(a, u)], -1)


def nominal():
    """What a generic XT32 model assumes: 1 deg spacing from +15 deg, no offsets, beams from the origin."""
    return BeamModel("nominal", 15.0 - np.arange(RINGS, dtype=float), np.zeros(RINGS))


def calibration_file(path=CALIBRATION_CSV, lens=False):
    c = np.genfromtxt(path, delimiter=",", skip_header=1)
    return BeamModel("calibrated + lens" if lens else "calibrated", c[:, 1].copy(), c[:, 2].copy(),
                     LENS.copy() if lens else np.zeros(3))


def calibrated():
    return calibration_file(lens=True)


def unproject(xyz, ring, model, iterations=4):
    """Beam azimuth (deg), elevation (deg), lens point and range from the lens, for points in the sensor frame."""
    xyz = np.asarray(xyz, float)
    az = np.degrees(np.arctan2(xyz[:, 0], xyz[:, 1]))
    for _ in range(iterations):
        o = model.origins(az)
        q = xyz - o
        az = np.degrees(np.arctan2(q[:, 0], q[:, 1]))
    el = np.degrees(np.arctan2(q[:, 2], np.hypot(q[:, 0], q[:, 1])))
    return az % 360.0, el, o, np.linalg.norm(q, axis=1)


# ---------------------------------------------------------------- scans

@dataclass
class Scan:
    index: int
    stamp: float                   # scan start (the first packet's time), epoch seconds
    xyz: np.ndarray                # (n, 3) sensor frame, as the driver placed them
    intensity: np.ndarray          # (n,) 0..255
    ring: np.ndarray               # (n,) 0..31
    time: np.ndarray               # (n,) packet time, epoch seconds


class Scans:
    """Random access to a mission's Hesai scans."""

    def __init__(self, mission, topic="hesai_points"):
        self.mission, self.topic = mission, topic
        a = lambda name: gt.array(mission, topic, name)
        self._p, self._i, self._r = a("points"), a("intensity"), a("ring")
        self._t = a("time") if topic == "hesai_points" else None
        self.valid = a("valid").all().ravel().astype(int)
        self.stamps = a("timestamp").all()

    def __len__(self):
        return len(self.stamps)

    def __getitem__(self, k):
        n = self.valid[k]
        xyz = self._p.rows(k)[:n].astype(np.float64)
        ok = np.isfinite(xyz).all(1) & (np.abs(xyz).sum(1) > 0)
        t = self._t.rows(k)[:n][ok] if self._t is not None else np.full(ok.sum(), self.stamps[k])
        return Scan(k, float(self.stamps[k]), xyz[ok], self._i.rows(k)[:n][ok].astype(np.float32),
                    self._r.rows(k)[:n][ok].astype(int), t)


# ---------------------------------------------------------------- the firing grid

@dataclass
class Grid:
    """One scan as 32 x 2000 firings. Cells without a return have NaN range."""
    stamp: float
    block_azimuth: np.ndarray      # (2000,) encoder azimuth of each block, deg
    fire_time: np.ndarray          # (32, 2000) firing time of every cell, epoch seconds
    range: np.ndarray              # (32, 2000) distance from the sensor origin to the reported point, m
    xyz: np.ndarray                # (32, 2000, 3) reported point in the sensor frame
    intensity: np.ndarray          # (32, 2000)
    duplicates: int = 0            # returns that fell into an already filled cell (should be 0)

    @property
    def hit(self):
        return np.isfinite(self.range)


def block_steps(scan, model):
    """Block index (0..1999) of every return, and the lattice phase (in blocks) of this scan's encoder azimuths."""
    az, _, _, _ = unproject(scan.xyz, scan.ring, model)
    enc = (az - model.azimuth_offset[scan.ring] - SPLIT_AZ) % 360.0 / AZ_STEP
    phase = np.angle(np.mean(np.exp(2j * np.pi * enc))) / (2 * np.pi)
    return np.round(enc - phase).astype(int) % STEPS, phase


def real_grid(scan, model=None):
    """Put a real scan's returns into the firing grid and work out every cell's firing time."""
    model = model or calibrated()
    step, phase = block_steps(scan, model)
    block_az = (SPLIT_AZ + (np.arange(STEPS) + phase) * AZ_STEP) % 360.0

    rng = np.full((RINGS, STEPS), np.nan)
    xyz = np.full((RINGS, STEPS, 3), np.nan)
    inten = np.full((RINGS, STEPS), np.nan, np.float32)
    flat = scan.ring * STEPS + step
    first = np.unique(flat, return_index=True)[1]
    dup = len(flat) - len(first)
    r, s = scan.ring[first], step[first]
    rng[r, s] = np.linalg.norm(scan.xyz[first], axis=1)
    xyz[r, s] = scan.xyz[first]
    inten[r, s] = scan.intensity[first]

    # Firing times. Blocks are grouped 8 to a packet; find the grouping (phase 0..7) under which every packet
    # holds one packet time, then block start = packet time - 50 us x (blocks after it in the packet).
    tb = np.full(STEPS, np.nan)
    tb[s] = scan.time[first]
    have = np.isfinite(tb)
    best = None
    for phi in range(PACKET_BLOCKS):
        g = (np.arange(STEPS) - phi) // PACKET_BLOCKS
        bad = sum(len(np.unique(tb[have & (g == j)])) > 1 for j in np.unique(g[have]))
        if best is None or bad < best[0]:
            best = (bad, phi)
    phi = best[1]
    pos = (np.arange(STEPS) - phi) % PACKET_BLOCKS
    start = tb - BLOCK_US * 1e-6 * (PACKET_BLOCKS - 1 - pos)
    k = np.arange(STEPS)
    a, b = np.polyfit(k[have], start[have], 1)[::-1]                # uniform spin: start = a + b k
    fire = a + b * k[None, :] + firetime_us(np.arange(RINGS))[:, None] * 1e-6
    return Grid(scan.stamp, block_az, fire, rng, xyz, inten, dup)


def point_fire_times(scan, model=None):
    """Firing time of every return of a scan (from its grid cell)."""
    model = model or calibrated()
    g = real_grid(scan, model)
    step, _ = block_steps(scan, model)
    return g.fire_time[scan.ring, step]


# ---------------------------------------------------------------- the dataset's self filter

# grand_tour_box/box_utils/box_auto/cfg/lidar_filtering.yaml, mode hesai: points inside the crop box, and points
# closer than 3 m inside the listed azimuth sectors, are removed before release (the robot and the payload).
CROP_MIN = np.array([-0.3, -0.15, -0.25])
CROP_MAX = np.array([0.3, 0.8, 0.3])
SECTORS = [(320.0, 345.0), (205.0, 230.0), (70.0, 110.0)]
SECTOR_RANGE = 3.0


def self_filtered(xyz):
    """True for sensor-frame points the dataset's filter removes. Sector angles: atan2(y, x), deg in [0, 360)."""
    xyz = np.asarray(xyz)
    box = np.all((xyz >= CROP_MIN) & (xyz <= CROP_MAX), axis=-1)
    ang = np.degrees(np.arctan2(xyz[..., 1], xyz[..., 0])) % 360.0
    near = np.linalg.norm(xyz, axis=-1) < SECTOR_RANGE
    sec = np.zeros(xyz.shape[:-1], bool)
    for lo, hi in SECTORS:
        sec |= (ang >= lo) & (ang <= hi)
    return box | (near & sec)
