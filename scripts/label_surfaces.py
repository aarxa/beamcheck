#!/usr/bin/env python3
"""Label the real returns of scans with the protocol's surface classes, from the HDR camera images.

  --scans held-out | validation | all | comma list     (held-out and validation: k % 20 == 0 and == 10)

Segments the images each scan needs (Mask2Former Swin-L, ADE20K; cached as PNGs under
data/<mission>/derived/seg/<camera>/) and writes out/<mission>/labels/scan_<k>.npz with, per firing cell:
`cls` (index into beamcheck.labels.CLASSES, -1 unlabelled or no return), `ade` (ADE20K class id, 255 none)
and `camera` (index into beamcheck.labels.CAMERAS, -1 none). Labels use the real scan and images only, never
a simulated range.

  --overlay K   also write, for scan K, each camera's image with the scan's returns drawn on it (by range)
                and its segmentation (by protocol class), to out/<mission>/labels/overlay/
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from beamcheck import grandtour as gt, labels, poses, xt32

# protocol class colours for the overlays (RGB)
COLOURS = np.array([[128, 128, 128], [170, 120, 60], [120, 200, 80], [20, 110, 30], [200, 60, 60],
                    [80, 200, 230], [230, 200, 40], [60, 60, 160]], np.uint8)


def overlay(k, S, traj, cal, cams, images, seg, out):
    from PIL import Image, ImageDraw
    sc = S[k]
    grid = xt32.real_grid(sc, cal)
    hit = np.isfinite(grid.range)
    r, p = traj.at(grid.fire_time[hit])
    p_map = r.apply(grid.xyz[hit]) + p
    rng = grid.range[hit]
    cls, _, _ = labels.label_grid(grid, traj, cams, images, seg)
    lab = cls[hit]
    lut = labels.protocol_lut(labels.ade_names())
    out.mkdir(parents=True, exist_ok=True)
    for c, (cam, im) in enumerate(zip(cams, images)):
        i, gap = im.nearest(sc.stamp + 0.05)
        rh, ph = traj.at([im.t[i]])
        rot, centre = rh * cam.rot, rh.apply(cam.pos)[0] + ph[0]
        q = rot.inv().apply(p_map - centre)
        u, v, th, ok = cam.project(q)
        img = im.image(i)
        d = ImageDraw.Draw(img)
        hue = np.clip(np.log(rng[ok]) / np.log(40), 0, 1)
        for uu, vv, h in zip(u[ok], v[ok], hue):
            d.point((uu, vv), fill=(int(255 * h), int(255 * (1 - abs(2 * h - 1))), int(255 * (1 - h))))
        img.resize((960, 640)).save(out / f"scan_{k:04d}_{cam.name}_range.jpg", quality=85)
        s = seg(c, i)
        col = Image.fromarray((0.6 * COLOURS[lut[s]] + 0.4 * np.asarray(im.image(i))).astype(np.uint8))
        d = ImageDraw.Draw(col)
        mine = ok & (lab >= 0)
        for uu, vv, l in zip(u[mine], v[mine], lab[mine]):
            d.ellipse((uu - 2, vv - 2, uu + 2, vv + 2), fill=tuple(int(x) for x in COLOURS[l]), outline=(0, 0, 0))
        col.resize((960, 640)).save(out / f"scan_{k:04d}_{cam.name}_classes.jpg", quality=85)
        print(f"  {cam.name}: image {i} ({gap * 1000:.0f} ms from the scan's middle), {ok.sum()} returns in view")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mission", default="HEAP-1")
    ap.add_argument("--scans", default="held-out")
    ap.add_argument("--overlay", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    M = gt.MISSIONS.get(args.mission, args.mission)
    S = xt32.Scans(M)
    if args.scans == "held-out":
        todo = [k for k in range(len(S)) if k % 20 == 0]
    elif args.scans == "validation":
        todo = [k for k in range(len(S)) if k % 20 == 10]
    elif args.scans == "all":
        todo = [k for k in range(len(S)) if k % 10 == 0]
    else:
        todo = [int(k) for k in args.scans.split(",") if k.strip()]
    out = Path(args.out) if args.out else ROOT / "out" / args.mission / "labels"
    out.mkdir(parents=True, exist_ok=True)

    traj = poses.dlio(M)
    cal = xt32.calibrated()
    cams = labels.cameras(M)
    images = [labels.Images(M, c.name) for c in cams]
    segmenter = []

    def seg(c, i):
        try:
            return labels.segmentation(M, cams[c].name, i)
        except FileNotFoundError:
            if not segmenter:
                segmenter.append(labels.Segmenter())
            return labels.segmentation(M, cams[c].name, i, segmenter[0], images[c])

    if args.overlay is not None:
        overlay(args.overlay, S, traj, cal, cams, images, seg, out / "overlay")
        return

    todo = [k for k in todo if not (out / f"scan_{k:04d}.npz").exists()]
    for n, k in enumerate(todo):
        t0 = time.time()
        grid = xt32.real_grid(S[k], cal)
        cls, ade, cam = labels.label_grid(grid, traj, cams, images, seg)
        np.savez_compressed(out / f"scan_{k:04d}.npz", cls=cls, ade=ade, camera=cam)
        hit = np.isfinite(grid.range)
        counts = np.bincount(cls[hit & (cls >= 0)], minlength=len(labels.CLASSES)) / max(hit.sum(), 1)
        print(f"scan {k} ({n + 1}/{len(todo)}): {(cls[hit] >= 0).mean():.0%} labelled; "
              + ", ".join(f"{c} {x:.0%}" for c, x in zip(labels.CLASSES, counts) if x >= 0.005)
              + f"; {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
