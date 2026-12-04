#!/usr/bin/env python3
"""Fit the XT32's lens position from the decoded points, and check the per-channel angles against the unit's file.

The driver places each return at  lens(azimuth) + range * direction(elevation, azimuth).  Undoing that with the
right lens position must make (1) every channel's elevation constant, whatever the range, and (2) every channel
fired in one block share one encoder azimuth. (1) pins the radial offset, (2) the tangential one.

Uses scans that are not held out (held-out scans are every 20th), so the beam model owes nothing to them.
Writes results/beam_model.txt.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix, hstack
from scipy.sparse.linalg import lsqr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from beamcheck import grandtour as gt, xt32

SCANS = [501, 1501, 2501]


def blocks(az, ring, time):
    """Group returns into firing blocks: storage order is block by block, channel by channel."""
    d = (np.r_[0, np.diff(az)] + 180) % 360 - 180
    new = np.r_[True, (ring[1:] <= ring[:-1]) | (np.abs(d[1:]) > 0.1) | (time[1:] != time[:-1])]
    return np.cumsum(new) - 1


def residuals(scans, model):
    """Elevation residual (deg) against the file, and azimuth residual (deg) within blocks with free channel offsets."""
    el_res, az_res, offsets = [], [], []
    for sc in scans:
        az, el, _, _ = xt32.unproject(sc.xyz, sc.ring, model)
        el_res.append(el - model.elevation[sc.ring])
        a = np.degrees(np.unwrap(np.radians(az)))
        blk = blocks(az, sc.ring, sc.time)
        n, nb = len(a), blk.max() + 1
        X = hstack([csr_matrix((np.ones(n), (np.arange(n), blk)), shape=(n, nb)),
                    csr_matrix((np.ones(n), (np.arange(n), sc.ring)), shape=(n, xt32.RINGS))[:, 1:]]).tocsr()
        sol = lsqr(X, a, atol=1e-12, btol=1e-12, iter_lim=5000)[0]
        az_res.append(a - X @ sol)
        offsets.append(np.r_[0, sol[nb:]])
    return np.concatenate(el_res), np.concatenate(az_res), np.mean(offsets, 0)


def main():
    S = xt32.Scans(gt.HEAP_1)
    scans = [S[k] for k in SCANS]
    base = xt32.calibration_file()

    def cost(x):
        m = xt32.BeamModel("fit", base.elevation, base.azimuth_offset, np.asarray(x))
        e, a, _ = residuals(scans, m)
        return np.mean(e ** 2) + np.mean(np.clip(a, -0.2, 0.2) ** 2)

    fit = minimize(cost, [0.0, 0.03, 0.0], method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-14, maxiter=3000)).x
    lines = [f"HEAP-1 scans {SCANS} ({sum(len(s.xyz) for s in scans)} returns)", ""]
    for name, lens in [("beams from the sensor origin", np.zeros(3)), ("fitted lens position", fit),
                       ("lens position used (xt32.LENS)", xt32.LENS)]:
        m = xt32.BeamModel(name, base.elevation, base.azimuth_offset, lens)
        e, a, off = residuals(scans, m)
        lines += [f"{name}: lens (tangential, radial, up) = {np.round(lens * 1000, 2).tolist()} mm",
                  f"    elevation vs calibration file: rms {np.sqrt(np.mean(e ** 2)):.4f} deg, 99th pct |res| "
                  f"{np.percentile(np.abs(e), 99):.4f} deg",
                  f"    azimuth within a block:        rms {np.sqrt(np.mean(a ** 2)):.5f} deg"]
        if name.startswith("lens position used"):
            file_rel = base.azimuth_offset - base.azimuth_offset[0]
            lines += ["    channel azimuth offsets from the points, relative to channel 1 (deg):",
                      "      " + " ".join(f"{v:+.3f}" for v in off),
                      "    the same from the calibration file:",
                      "      " + " ".join(f"{v:+.3f}" for v in file_rel),
                      f"    largest difference {np.abs(off - file_rel).max():.4f} deg"]
        lines.append("")
    text = "\n".join(lines)
    print(text)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "beam_model.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
