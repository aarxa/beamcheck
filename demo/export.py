#!/usr/bin/env python3
"""Export held-out scans for the browser demo in demo/site.

For each chosen scan it writes the range of every firing (32 x 2000) for the real scan and for each ladder step,
the surface class of each real return, the pose that levels the scan (sensor -> DLIO map rotation), per-scan
scores, and the front HDR camera frame nearest in time. Nothing here changes the simulation or the scoring;
it only repackages out/<mission>/<set> for the browser.

  .venv/bin/python demo/export.py out/HEAP-1/held-out-10s --scans 16

Ranges are stored as uint16 millimetres (0 = no return, so returns past 65.5 m are dropped), classes as uint8
(0 = unlabelled, else 1 + the index in beamcheck.labels.CLASSES), and each scan file is gzipped. The derived data
inherits the GrandTour dataset's licence (CC BY-SA 4.0).
"""
import argparse
import gzip
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from beamcheck import grandtour as gt          # noqa: E402
from beamcheck import poses, xt32              # noqa: E402
from beamcheck.labels import CLASSES, HARD, Images  # noqa: E402
from beamcheck.simulate import STEPS           # noqa: E402

LAYERS = ["real"] + STEPS                       # order of the uint16 planes in each scan file
HARD_IDX = [CLASSES.index(c) for c in HARD]
MAX_CAMERA_GAP = 0.25                          # s


def scan_stats(real, sim, step, cls):
    """The protocol's numbers for one scan and step, all surfaces and hard surfaces, 1-40 m."""
    near = np.nan_to_num(real, nan=-1)
    near = (near >= 1) & (near < 40)
    rh, sh = np.isfinite(real), np.isfinite(sim)
    both = rh & sh & near
    dr = np.abs(sim[both] - real[both]) * 100
    out = dict(median=float(np.median(dr)) if dr.size else None,
               p90=float(np.percentile(dr, 90)) if dr.size else None,
               missed=float((rh & ~sh & near).sum() / max((rh & near).sum(), 1)),
               cells=int(both.sum()))
    if step != "floor":                          # the floor casts only real returns' beams: no phantoms
        s = np.nan_to_num(sim, nan=-1)
        sn = (s >= 1) & (s < 40)
        out["phantom"] = float((sh & ~rh & sn).sum() / max((sh & sn).sum(), 1))
    if cls is not None:
        hb = both & np.isin(cls, HARD_IDX)
        out["hard_median"] = float(np.median(np.abs(sim[hb] - real[hb]) * 100)) if hb.any() else None
    return out


def mission_table(path):
    """Median |dr| (cm), missed and phantom rates per step from a results/ladder_*.txt report."""
    want = {"all surfaces, 1-40 m": "all", "hard surfaces": "hard"}
    out, section = {}, None
    for line in Path(path).read_text().splitlines():
        if line and not line.startswith(" "):
            section = next((v for k, v in want.items() if line.startswith(k)), None)
            continue
        m = re.match(r"\s+(floor|A|B1|B2|C)\s+([\d.]+) \[", line)
        if section and m:
            pct = re.findall(r"([\d.]+)% \[", line)
            out.setdefault(section, {})[m.group(1)] = dict(
                median=float(m.group(2)), missed=float(pct[0]) / 100 if pct else None,
                phantom=float(pct[1]) / 100 if len(pct) > 1 else None)
    return out


def check_geometry(mission, index, real, model):
    """How far range * beam direction lands from the driver's own point, for one scan (metres)."""
    scan = xt32.Scans(mission)[index]
    grid = xt32.real_grid(scan, model)
    d = directions(model)
    hit = np.isfinite(grid.range) & np.isfinite(real)
    err = np.linalg.norm(grid.range[hit, None] * d[hit] - grid.xyz[hit], axis=1)
    same = np.nanmax(np.abs(grid.range[hit] - real[hit]))
    return float(np.median(err)), float(np.percentile(err, 99)), float(same)


def directions(model):
    """Unit beam directions (32, 2000, 3) in the sensor frame, at the nominal block azimuths."""
    ring = np.broadcast_to(np.arange(xt32.RINGS)[:, None], (xt32.RINGS, xt32.STEPS))
    block = xt32.SPLIT_AZ + np.arange(xt32.STEPS)[None, :] * xt32.AZ_STEP
    return model.directions(ring, block + model.azimuth_offset[ring])


def mm(r):
    r = np.nan_to_num(r, nan=0.0)
    r = np.where((r > 0) & (r < 65.5), np.round(r * 1000), 0)
    return r.astype("<u2")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="out/<mission>/<set>, e.g. out/HEAP-1/held-out-10s")
    ap.add_argument("--scans", type=int, default=16, help="how many scans, evenly spaced over the set")
    ap.add_argument("--out", default=str(ROOT / "demo" / "site" / "data"))
    ap.add_argument("--report", default=str(ROOT / "results" / "ladder_heap1_heldout.txt"))
    ap.add_argument("--check", action="store_true", help="also check the beam geometry against the driver's points")
    args = ap.parse_args()

    folder = Path(args.folder)
    mission_name = folder.parent.name
    mission = gt.MISSIONS[mission_name]
    files = sorted(folder.glob("scan_*.npz"))
    labels = folder.parent / "labels"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    model = xt32.calibrated()
    traj = poses.load(mission, "dlio")
    cam = Images(mission, "hdr_front")

    # every held-out scan's position, for the map of the walk
    path = []
    for f in files:
        z = np.load(f)
        path.append(z["position"].tolist())
    path = np.array(path)
    origin = path[0].copy()

    picks = sorted(set(np.linspace(0, len(files) - 1, args.scans).round().astype(int)))
    scans = []
    for k in picks:
        f = files[k]
        index = int(f.stem.split("_")[1])
        z = np.load(f)
        real = z["real_range"]
        lf = labels / f.name
        cls = np.load(lf)["cls"] if lf.exists() else None
        mid = float(z["stamp"]) + 0.05
        rot, pos = traj.at([mid])

        planes = [mm(real)] + [mm(z[f"{s}_range"]) for s in STEPS]
        c8 = (np.zeros(real.shape, np.uint8) if cls is None else np.where(cls >= 0, cls + 1, 0).astype(np.uint8))
        blob = b"".join(p.tobytes() for p in planes) + c8.tobytes()
        name = f"scan_{index:04d}"
        (out / f"{name}.bin.gz").write_bytes(gzip.compress(blob, 9, mtime=0))

        j, gap = cam.nearest(mid)
        image = None
        if gap <= MAX_CAMERA_GAP:                # the front camera has gaps; never show a frame from another moment
            img = cam.image(j)
            img.thumbnail((960, 960))
            img.save(out / f"{name}.jpg", quality=80, optimize=True)
            image = f"{name}.jpg"

        entry = dict(file=f"{name}.bin.gz", image=image, index=index, stamp=float(z["stamp"]),
                     camera_gap_s=round(float(gap), 3), quat=rot.as_quat()[0].round(6).tolist(),
                     pos=(pos[0] - origin).round(3).tolist(), speed=round(float(z["speed"]), 3),
                     turn_dps=round(float(z["turn_dps"]), 2), labelled=cls is not None,
                     coverage=round(float(z["coverage"][np.isfinite(real)].mean()), 3),
                     stats={s: scan_stats(real, z[f"{s}_range"], s, cls) for s in STEPS})
        if args.check:
            entry["geometry_check_m"] = check_geometry(mission, index, real, model)
            print(name, "geometry: median, p99 point offset; max range diff (m):", entry["geometry_check_m"])
        scans.append(entry)
        st = entry["stats"]
        print(f"{name}  A {st['A']['median']:.1f}  C {st['C']['median']:.1f}  floor {st['floor']['median']:.1f} cm  "
              f"labels {'yes' if cls is not None else 'no'}  camera gap {gap * 1000:.0f} ms  "
              f"{(out / (name + '.bin.gz')).stat().st_size / 1024:.0f} KB")

    manifest = dict(
        mission=mission_name, mission_folder=mission, set=folder.name, held_out=len(files),
        layers=LAYERS, steps=STEPS, classes=list(CLASSES), hard=list(HARD),
        beam=dict(rings=xt32.RINGS, steps=xt32.STEPS, split_az=xt32.SPLIT_AZ, az_step=xt32.AZ_STEP,
                  elevation=model.elevation.round(4).tolist(), azimuth_offset=model.azimuth_offset.round(4).tolist()),
        mission_scores=mission_table(args.report), bar_cm=2.0,
        path=(path - origin).round(3).tolist(), scans=scans,
        credit="GrandTour dataset, Robotic Systems Lab, ETH Zurich (CC BY-SA 4.0). Derived data: CC BY-SA 4.0.")
    (out / "manifest.json").write_text(json.dumps(manifest, separators=(",", ":")))
    total = sum(p.stat().st_size for p in out.iterdir())
    print(f"wrote {len(scans)} scans to {out} ({total / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
