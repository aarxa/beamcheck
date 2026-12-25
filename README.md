# beamcheck

An open LiDAR simulator scored beam by beam against real scans. The real sensor is the Hesai XT32 on
ETH Zürich's ANYmal in the [GrandTour dataset](https://grand-tour.leggedrobotics.com/). One real scan is
held out, the scene is built from scans taken at other times, and the held-out scan is simulated with the
sensor's own beam table, firing times and the robot's motion during the sweep. Every laser firing is then
compared: range error, returns the simulator missed, and returns it invented.

[![A held-out scan in the demo, every firing coloured by range error: the full model, then the generic sensor, then back through this unit's calibration](https://aarxa.github.io/beamcheck/hero.webp)](https://aarxa.github.io/beamcheck/)

*A held-out scan in the demo. Every return is drawn along its beam and coloured by its range error: pale is under the
2 cm bar, red is 15 cm or more off, and cyan marks returns the simulator invented. The cloud goes from the
full model to the generic sensor and back through this unit's calibration.*

**[Try the demo](https://aarxa.github.io/beamcheck/):** 16 held-out HEAP-1 scans in 3D in the browser. Step through the
sensor model and watch each firing's error change, or colour the scan by surface class. Its code is in [demo/](demo/).

The goal is an error budget: how much of the gap between simulation and the real sensor each modelled
effect closes, by surface, range and incidence angle.

**Status, 2026-12-05:** the pipeline runs end to end on one mission (HEAP-1, 152 held-out scans), and
returns carry surface classes from the HDR cameras. The scene is not good enough yet. The floor measures
scene and pose error alone. On hard surfaces, the set the protocol gates on, its median range error is
4.7 cm (5.3 cm on all surfaces), and the protocol's stop line is 2 cm. Until the floor is under that
line, the numbers below are a record, not claims about sensor effects. The scoring rules and the bar are
in [PROTOCOL.md](PROTOCOL.md), committed before any simulation was run.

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
  voxel becomes a 7.5 cm square surfel facing the plane fitted to the 3 x 3 x 3 voxels around it, with
  its centre moved onto that plane. For a held-out scan, every slice within 10 s of it is left out of
  its scene.
- **Surface labels.** Each return is projected into the front, left and right HDR camera images taken
  nearest in time. The images are segmented with Mask2Former (Swin-L, trained on ADE20K), and each
  ADE20K class is mapped onto the protocol's classes ([beamcheck/labels.py](beamcheck/labels.py)). A
  return stays unlabelled if another return hides it from the camera or it lies within 4 px of a class
  edge. The sector behind the robot, which no HDR camera sees, also stays unlabelled. Together that is
  22% of the floor's hits on held-out scans.
- **Ladder.** Each step adds one effect. The floor casts each real return's own beam from its firing
  pose. A is a generic XT32: 1 deg table, beams from the origin, the whole sweep at one pose. B1 adds the
  unit's calibration file, B2 the lens offset, and C the per-firing pose. A C++ BVH raycaster
  (`native/`) casts the beams.
- **Scoring.** Range error on cells where both grids have a return, plus missed and phantom rates. 95%
  intervals come from a bootstrap over held-out scans ([scripts/score.py](scripts/score.py)).

## Numbers: HEAP-1, 152 held-out scans

Range errors are in cm; brackets are 95% intervals.

Hard surfaces (pavement, gravel and dirt ground, building walls), 1 to 40 m. This is the set the
protocol gates on. The gate itself applies to the full model with step E, which does not exist yet.
Labels belong to real returns, so there is no phantom rate per surface.

| Step | Median \|dr\| | 90th pct \|dr\| | Median dr | Missed |
|---|---|---|---|---|
| Floor | 4.7 [4.4, 5.1] | 32 [28, 36] | -1.5 | 10.2% |
| A | 9.2 [8.7, 9.9] | 55 [49, 63] | -5.0 | 10.9% |
| B1 | 7.4 [6.8, 8.0] | 48 [42, 56] | -3.4 | 10.6% |
| B2 | 6.5 [5.9, 7.1] | 49 [42, 57] | -1.9 | 10.5% |
| C | 4.8 [4.4, 5.2] | 31 [28, 36] | -1.6 | 10.2% |

All surfaces, 1 to 40 m:

| Step | Median \|dr\| | 90th pct \|dr\| | Median dr | Missed | Phantom |
|---|---|---|---|---|---|
| Floor | 5.3 [4.9, 5.7] | 58 [54, 63] | -1.0 | 7.5% | - |
| A | 12.4 [11.9, 13.0] | 133 [123, 143] | -4.2 | 8.5% | 14.0% |
| B1 | 8.6 [8.0, 9.3] | 100 [90, 111] | -2.4 | 8.1% | 13.7% |
| B2 | 7.8 [7.1, 8.5] | 99 [89, 110] | -1.3 | 7.9% | 13.7% |
| C | 5.3 [5.0, 5.7] | 58 [54, 63] | -1.1 | 7.6% | 13.4% |

Coverage (share of a scan's returns within 10 cm of a surfel centre): median 0.91, lowest 0.57. 15 of
the 152 scans are below 0.8. Breakdowns by range, incidence and ring, and step-to-step changes with
intervals, are in [results/ladder_heap1_heldout.txt](results/ladder_heap1_heldout.txt). The first run,
before the surfel snap, is kept in [results/ladder_heap1_heldout_v1.txt](results/ladder_heap1_heldout_v1.txt).

The floor by surface, with each class's share of the floor's hits:

| Surface | Share | Median \|dr\| |
|---|---|---|
| Pavement | 1.2% | 3.4 [2.9, 5.0] |
| Gravel and dirt | 18.5% | 5.3 [5.0, 5.7] |
| Building wall | 2.3% | 1.7 [1.4, 2.1] |
| Grass | 17.1% | 7.8 [7.4, 8.2] |
| Trees and bushes | 7.8% | 10.0 [9.6, 10.3] |
| Vehicle | 4.4% | 1.2 [1.0, 1.4] |
| Other | 26.5% | 3.2 [2.9, 3.5] |
| Unlabelled | 22.0% | 7.4 [6.2, 9.0] |

Glass is under 0.1% of hits. "Other" includes ADE20K's rock, bridge, fence and person.

Step C lands within 0.1 cm of the floor, so with this scene nearly all of C's error is scene and pose
error. The phantom rate stays near 14%. Nothing yet models when a firing gets no return (that is step E),
and the scene may hold things that were not there at the held-out time.

## Why the floor is high

On the held-out scans, 84% of the floor's hard-surface hits are gravel and dirt ground, at 5.3 cm.
Building walls are at 1.7 cm and pavement at 3.4 cm. Everything else here is measured on validation
scans (every 20th scan offset by 10, never scored). Details are in
[results/floor_diagnostics.txt](results/floor_diagnostics.txt).

What has been tried:

- **Pose drift: not the cause.** A pose graph over DLIO's trajectory (ICP between 734 pairs of 2 s
  slices at least 4 s apart, with held-out and validation scans left out) moved the sensor by 1.3 cm
  median. On 31 validation scans it changed the floor median by +0.04 cm [-0.36, +0.45]
  ([results/pose_refinement_check.txt](results/pose_refinement_check.txt),
  [results/refine_poses_HEAP-1.txt](results/refine_poses_HEAP-1.txt)). DLIO's passes already agree to
  about 1 cm, so the numbers above keep DLIO's poses.
- **Stray returns in front of surfaces: the main cause, now fixed.** With the first scene, a quarter of
  the hits landed on voxels built from 2 to 4 returns, off by 17 cm median and in front of the real
  surface. Hits more than 5 cm in front of the real return came from voxels whose centre sat 2.5 cm
  (median) off the plane fitted to the voxels around them, against 1.0 cm for hits within 3 cm. Moving
  every surfel's centre onto its neighbourhood's plane cut the floor median on 31 validation scans from
  9.9 to 5.6 cm (-4.3 cm [-4.9, -3.7]), at 0.2 points more missed returns
  ([results/scene_snap_check.txt](results/scene_snap_check.txt)). Also dropping such voxels gained
  another 0.4 cm of median but made the 90th percentile and the missed rate worse, so it was not kept.
- **A different ground model: not enough.** On 8 validation scans, the floor's beam stops in the voxel
  that holds the real return for only 7% of gravel and dirt hits. Half stop two or more voxels away,
  mostly early, and those are off by 17 cm median
  ([results/ground_geometry_check.txt](results/ground_geometry_check.txt)). Five changes were tried:
  - snapping only sparse voxels;
  - letting dense voxels face their own plane;
  - smaller surfels (5 or 6 cm instead of 7.5);
  - a continuous triangle mesh over the ground;
  - the same mesh with each voxel's own height.

  None lowered the hard-surface median by more than 0.3 cm (6.9 to 6.6 cm), and every one that
  lowered it raised the missed rate by 2 to 5 points. None was kept. Even if every beam stopped on its
  own voxel's plane, gravel would sit at 2.6 cm: its returns scatter 0.8 cm around that plane, and the
  grazing angle nearly triples that.

What is left:

- **Grazing incidence on the ground.** Range error is the offset along the surface normal divided by
  cos i. Gravel and dirt ground sits 1.8 cm from the returns along the normal, but it is seen at a
  median 1 / cos i of 3.1, which makes 5.6 cm of range error. A 2 cm median there needs the ground
  modelled to about 0.6 cm along the normal, below the sensor's stated accuracy of +/-1 cm. Building
  walls, mostly seen head-on (median 1 / cos i of 1.1), are already at 1.6 cm. On all surfaces, the
  median of 1 / cos i is 2.4.
- **Sparsely seen surfaces.** Hits on voxels built from 2 to 4 returns are still off by 9.1 cm median;
  voxels with 100 or more returns are within 1.5 to 2.9 cm.
- **Wrong-surface hits.** About a fifth of the floor's hits are more than 20 cm off: holes in the scene
  let the beam reach something farther, or leftover geometry stops it early. These set the 90th
  percentile.
- **Missed returns on hard surfaces.** On held-out scans, 28% of pavement returns and 23% of
  building-wall returns get no simulated return (10% on hard surfaces overall), and walls have a 90th
  percentile of about 2 m. Not yet explained.

On the held-out scans, the floor's median on flat surfels (planarity at least 0.95, a post-hoc
diagnostic, not the gate) is 1.6 cm [1.3, 1.9].

With the scene models tried so far, HEAP-1's floor stays above the stop line, because most of its hard
surface is gravel seen at grazing angles. The stop line is not moved, so HEAP-1 supports no claims about
sensor effects. The protocol's second mission, LEICA-1, has not been run yet.

## Choices made after the protocol, disclosed

- Scene settings are chosen on validation scans only. Before that rule existed, held-out scans 1000 and
  2000 were looked at once with a scene without free-space carving (floor median 26 cm). That led to the
  carving step.
- The surfel snap was chosen on validation scans after the first held-out run. That run is kept as
  results/ladder_heap1_heldout_v1.txt, and the README reports both.
- Step B is reported as B1 (calibration file) and B2 (plus the lens offset). The lens offset was found
  while checking the data, before any simulation.
- Range is the distance from the sensor origin to the reported point.
- Surface labels were added after the held-out runs. They only split the existing held-out run; nothing
  was simulated again. The ADE20K-to-protocol class map was fixed before any score was split by class,
  by looking at segmented images and the classes of five validation scans. ADE20K's "rock" (boulders,
  and some gravel) and "bridge" (a concrete overpass) count as other, not as hard surfaces. Returns no
  camera sees cleanly at the scan's time are reported as unlabelled, not gated. The cameras stop 9 s
  before the LiDAR, so the last 5 held-out scans have no labels.

## Reproduce

Needs Python 3.12, a C++17 compiler, about 5 GB of disk for HEAP-1 (4 GB more for the camera images and
the segmentation model) and about an hour of CPU on an M4 Pro.

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
```

```bash
make -C native
```

```bash
.venv/bin/python scripts/download_data.py --images
```

```bash
.venv/bin/python scripts/build_scene_cache.py
```

```bash
.venv/bin/python scripts/run_ladder.py --scans held-out
```

```bash
.venv/bin/python scripts/label_surfaces.py --scans held-out
```

```bash
.venv/bin/python scripts/score.py out/HEAP-1/held-out-10s
```

## Data

GrandTour dataset by the Robotic Systems Lab, ETH Zürich. The dataset website states the data licence as
CC BY-SA 4.0. Anything derived from it that this repository publishes is under the same licence. This
project is not affiliated with ETH Zürich. If you use the data, cite GrandTour (arXiv:2602.18164) and
Boxi (Frey, Tuna et al., RSS 2025).

Surface labels use Mask2Former (Cheng et al., CVPR 2022) with Swin-L weights trained on ADE20K
(`facebook/mask2former-swin-large-ade-semantic` on Hugging Face). The weights are downloaded by
`scripts/download_data.py --images`, not redistributed here.

## Licence

Code: [MIT](LICENSE).
