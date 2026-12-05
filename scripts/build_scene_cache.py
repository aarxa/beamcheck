#!/usr/bin/env python3
"""Cache a mission's voxel moments and free-space pass counts per 2 s slice (data/<mission>/derived/voxels)."""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from beamcheck import grandtour as gt, poses, scene

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--mission", default="HEAP-1")
ap.add_argument("--poses", default="dlio", choices=poses.SOURCES)
args = ap.parse_args()
m = gt.MISSIONS.get(args.mission, args.mission)
t = time.time()
table = scene.build_slices(m, args.poses, progress=False)
print(f"{len(table)} slices of voxel moments ({time.time() - t:.0f} s)", flush=True)
t = time.time()
scene.build_passes(m, args.poses)
print(f"pass counts ({time.time() - t:.0f} s)")
