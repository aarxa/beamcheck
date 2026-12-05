# beamcheck

An open LiDAR simulator scored beam by beam against real scans. The real sensor is the Hesai XT32 on
ETH Zürich's ANYmal in the [GrandTour dataset](https://grand-tour.leggedrobotics.com/). One real scan is
held out, the scene is built from scans taken at other times, and the held-out scan is simulated with the
sensor's own beam table, firing times and the robot's motion during the sweep. Every laser firing is then
compared: range error, returns the simulator missed, and returns it invented.

The goal is an error budget: how much of the gap between simulation and the real sensor each modelled
effect closes, by surface, range and incidence angle.

**Status, 2026-12-04:** the pipeline runs end to end on one mission (HEAP-1, 152 held-out scans). The
scene is not good enough yet. The floor, which measures scene and pose error alone, has a median range
error of 9.4 cm, and the protocol's stop line is 2 cm. Until the floor is under that line, the numbers
below are a record, not claims about sensor effects. The scoring rules and the bar are in
[PROTOCOL.md](PROTOCOL.md), committed before any simulation was run.

## How it works

- **Firing grid.** Each real scan becomes 32 rings x 2000 blocks. Returns are placed in their cell from
  the unit's calibration file and a lens offset in the spinning head that the data shows: 31.8 mm out from
  the spin axis, 13.4 mm against the spin direction. Each cell's firing time comes from the packet times
  and the manual's firing table ([results/beam_model.txt](results/beam_model.txt)).
- **Poses.** DLIO's per-scan odometry, interpolated to every firing. Against a scan 2.5 s later, this
  lines up raw scans as well as the dataset's own motion-corrected ones
  ([results/check_motion.txt](results/check_motion.txt)).
- **Scene.** Every return of the mission goes into 5 cm voxels, in 2 s slices. A voxel that more beams
  went straight through than ended in is dropped, for example where a person walked past. Each remaining
  voxel becomes a 7.5 cm square surfel facing its local plane. For a held-out scan, every slice within
  10 s of it is left out of its scene.
- **Ladder.** Each step adds one effect. The floor casts each real return's own beam from its firing
  pose. A is a generic XT32: 1 deg table, beams from the origin, the whole sweep at one pose. B1 adds the
  unit's calibration file, B2 the lens offset, and C the per-firing pose. A C++ BVH raycaster
  (`native/`) casts the beams.
- **Scoring.** Range error on cells where both grids have a return, plus missed and phantom rates. 95%
  intervals come from a bootstrap over held-out scans ([scripts/score.py](scripts/score.py)).

## First numbers: HEAP-1, 152 held-out scans

All surfaces, 1 to 40 m. There are no surface labels yet, so this is not the gated number (the gate is
hard surfaces only). Range errors are in cm; brackets are 95% intervals.

| Step | Median \|dr\| | 90th pct \|dr\| | Median dr | Missed | Phantom |
|---|---|---|---|---|---|
| Floor | 9.4 [9.0, 9.9] | 59 [55, 63] | -5.1 | 7.3% | - |
| A | 17.2 [16.5, 17.9] | 134 [124, 143] | -8.8 | 8.2% | 13.9% |
| B1 | 13.1 [12.4, 13.8] | 100 [90, 110] | -6.6 | 7.8% | 13.7% |
| B2 | 11.9 [11.3, 12.6] | 98 [88, 108] | -5.5 | 7.7% | 13.7% |
| C | 9.5 [9.1, 9.9] | 59 [55, 63] | -5.2 | 7.3% | 13.4% |

Coverage (share of a scan's returns within 10 cm of a surfel centre): median 0.91, lowest 0.58. 13 of
the 152 scans are below 0.8. Breakdowns by range, incidence and ring, and step-to-step changes with
intervals, are in [results/ladder_heap1_heldout.txt](results/ladder_heap1_heldout.txt).

Step C lands within 0.1 cm of the floor, so with this scene nearly all of C's error is scene and pose
error. The phantom rate stays near 14%. Nothing yet models when a firing gets no return (that is step E),
and the scene may hold things that were not there at the held-out time.

## Why the floor is high

Measured on validation scans (every 20th scan offset by 10, never scored), in
[results/floor_diagnostics.txt](results/floor_diagnostics.txt):

- **The scene is off the surfaces.** For hits at 0 to 60 deg incidence, the scene sits 2.4 cm (median)
  from the returns along the surface normal when only the nearest scans are left out (0.3 s window). With
  the protocol's 10 s window that grows to 4.5 cm, because the scene then comes only from other passes
  and from farther away.
- **It is not pose drift.** A pose graph over DLIO's trajectory (ICP between 734 pairs of 2 s slices at
  least 4 s apart, with held-out and validation scans left out) moved the sensor by 1.3 cm median. On 31
  validation scans it changed the floor median by +0.04 cm [-0.36, +0.45]
  ([results/pose_refinement_check.txt](results/pose_refinement_check.txt),
  [results/refine_poses_HEAP-1.txt](results/refine_poses_HEAP-1.txt)). DLIO's passes already agree to
  about 1 cm, so the held-out numbers above keep DLIO's poses.
- **Sparse voxels.** On those 31 scans, a quarter of the hits land on voxels built from 2 to 5 returns.
  Those are off by 17 cm median and sit in front of the real surface (median dr -8.9 cm). Hits on voxels
  with 100 or more returns are off by 1.6 to 3.7 cm.
- **Grazing incidence.** 59% of the held-out returns hit their surfel at 60 to 90 deg. A 2 cm normal
  offset is 4 cm of range error at 60 deg and 23 cm at 85 deg.
- **Rough surfaces.** 74 to 85% of the hit surfels are not flat (planarity below 0.9), more with longer
  windows.

On the held-out scans, the floor's median on flat surfels (planarity at least 0.95, a post-hoc
diagnostic, not the gate) is 3.2 cm.

Next: make sparsely seen geometry earn its place in the scene (stronger free-space carving, or more
evidence before a voxel seen a few times becomes a surfel), chosen on validation scans. Then surface
labels, so the gate can be read on hard surfaces.

## Choices made after the protocol, disclosed

- Scene settings are chosen on validation scans only. Before that rule existed, held-out scans 1000 and
  2000 were looked at once with a scene without free-space carving (floor median 26 cm). That led to the
  carving step.
- Step B is reported as B1 (calibration file) and B2 (plus the lens offset). The lens offset was found
  while checking the data, before any simulation.
- Range is the distance from the sensor origin to the reported point.

## Reproduce

Needs Python 3.12, a C++17 compiler, about 5 GB of disk for HEAP-1 and about an hour of CPU on an M4 Pro.

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
```

```bash
make -C native
```

```bash
.venv/bin/python scripts/download_data.py
```

```bash
.venv/bin/python scripts/build_scene_cache.py
```

```bash
.venv/bin/python scripts/run_ladder.py --scans held-out
```

```bash
.venv/bin/python scripts/score.py out/HEAP-1/held-out-10s
```

## Data

GrandTour dataset by the Robotic Systems Lab, ETH Zürich. The dataset website states the data licence as
CC BY-SA 4.0. Anything derived from it that this repository publishes is under the same licence. This
project is not affiliated with ETH Zürich. If you use the data, cite GrandTour (arXiv:2602.18164) and
Boxi (Frey, Tuna et al., RSS 2025).

## Licence

Code: [MIT](LICENSE).
