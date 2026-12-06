#!/usr/bin/env python3
"""Download what beamcheck needs from one GrandTour mission (about 1.9 GB for HEAP-1, not the 35 GB mission).

Whole topic tars:
  hesai_points                   raw (not motion-corrected) XT32 scans: xyz, intensity, ring, per-point time
  dlio_tf                        DLIO pose of the Hesai frame at about 110 Hz, used inside a sweep
  dlio_map_odometry              DLIO pose once per scan, with velocities
  anymal_state_state_estimator   the robot's leg-inertial state estimate (odom frame)
  prism_position                 Leica MS60 total-station prism positions (independent check of the poses)
  cpt7_ie_tc_odometry            NovAtel GNSS-INS 6-DoF poses
Partial (single zarr chunks, fetched by walking the tar headers):
  hesai_points_undistorted       the first --undistorted-chunks chunks (256 scans each), to check our motion model
Plus every metadata yaml (a few KB), and the XT32 angle-correction file from RSL's grand_tour_box repository.

With --images, also what scripts/label_surfaces.py needs (about 3.8 GB more for HEAP-1): the three HDR cameras'
JPEGs (images/hdr_{front,left,right}.tar, 2.9 GB) and timestamps, and the Mask2Former Swin-L ADE20K weights
(facebook/mask2former-swin-large-ade-semantic, 0.87 GB, safetensors) into data/models.

Source: https://huggingface.co/datasets/leggedrobotics/grand_tour_dataset (Robotic Systems Lab, ETH Zurich).
Data licence per the dataset website: CC BY-SA 4.0.
"""
import argparse
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from beamcheck import grandtour as gt

# The unit's angle-correction and firetime files, from RSL's grand_tour_box repository (MIT licence).
BOX = "https://raw.githubusercontent.com/leggedrobotics/grand_tour_box/main"
CALIBRATION = ["PandarXT-32.csv", "PandarXT-32_firetime_correction.csv"]

WHOLE = ["hesai_points", "dlio_tf", "dlio_map_odometry", "anymal_state_state_estimator", "prism_position",
         "cpt7_ie_tc_odometry"]


def metadata_files(mission):
    url = f"https://huggingface.co/api/datasets/leggedrobotics/grand_tour_dataset/tree/main/{mission}/metadata"
    with urllib.request.urlopen(url, timeout=60) as r:
        return [x["path"] for x in json.load(r) if x["type"] == "file"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mission", default="HEAP-1", help=f"one of {list(gt.MISSIONS)} or a folder name")
    ap.add_argument("--undistorted-chunks", type=int, default=2)
    ap.add_argument("--extra", nargs="*", default=[], help="more whole topic tars, e.g. velodyne_points")
    ap.add_argument("--images", action="store_true", help="HDR camera images and the segmentation model")
    args = ap.parse_args()
    mission = gt.MISSIONS.get(args.mission, args.mission)
    root = gt.mission_dir(mission)

    for path in metadata_files(mission):
        dest = gt.DATA / path
        if not dest.exists():
            gt.download(f"{gt.HF}/{path}", dest)
    print(f"metadata -> {root / 'metadata'}")

    cal = gt.DATA / "calibration"
    for name in CALIBRATION:
        dest = cal / name
        if not dest.exists():
            gt.download(f"{BOX}/box_bringup/bringup_hesai/config/{name}", dest)
    print(f"XT32 angle correction and firetime files -> {cal}")

    for topic in WHOLE + args.extra:
        dest = root / "data" / f"{topic}.tar"
        if dest.exists():
            print(f"{topic}: already there")
            continue
        print(f"{topic}: downloading ...", flush=True)
        n = gt.download(gt.topic_url(mission, topic), dest)
        print(f"   {n / 1e6:.0f} MB")

    if args.images:
        from beamcheck import labels
        for cam in labels.CAMERAS:
            for kind in ("data", "images"):
                dest = root / kind / f"{cam}.tar"
                if not dest.exists():
                    print(f"{kind}/{cam}: downloading ...", flush=True)
                    n = gt.download(f"{gt.HF}/{mission}/{kind}/{cam}.tar", dest)
                    print(f"   {n / 1e6:.0f} MB")
        from huggingface_hub import snapshot_download
        path = snapshot_download(labels.MODEL, cache_dir=labels.MODELS, allow_patterns=["*.json", "model.safetensors"])
        print(f"{labels.MODEL} -> {path}")

    topic = "hesai_points_undistorted"
    url, parts = gt.topic_url(mission, topic), root / "parts" / topic
    print(f"{topic}: indexing the tar headers ...", flush=True)
    members = gt.walk_remote_tar(url)
    rows = {}                                   # array path -> rows per chunk, from its .zarray
    for m, (off, size) in members.items():
        if m.endswith("/.zarray"):
            rows[m.rsplit("/", 1)[0]] = json.loads(gt.fetch(url, off, off + size - 1))["chunks"][0]

    def wanted(m):
        if m.endswith((".zarray", ".zattrs", ".zgroup")):
            return True
        arr, chunk = m.rsplit("/", 1)
        if arr.endswith(("/timestamp", "/valid", "/sequence_id")):
            return True
        return int(chunk.split(".")[0]) * rows[arr] < 256 * args.undistorted_chunks

    picked = [m for m in members if wanted(m)]
    for m in picked:
        dest = parts / m
        if not dest.exists():
            off, size = members[m]
            gt.download(url, dest, off, off + size - 1)
    print(f"   {len(picked)} members -> {parts}")


if __name__ == "__main__":
    main()
