# Protocol: how the simulator is scored

Written 2026-12-04, before any simulated scan exists. Commit this file before the first result so the
history shows the bar was set first. If a bar is missed, report the miss; do not move the bar.

## What is compared

Every Hesai XT32 scan is turned into a grid of 32 rings x 2000 azimuth steps (0.18 deg at 10 Hz). Each cell
is one laser firing: either a return (range, intensity) or no return. The simulator fills the same grid for
the same firings.

- Real grid: ring index from the data; azimuth step recovered from the point's azimuth, the unit's
  per-channel azimuth offset and the firing-time table. Empty cells are firings with no return.
- Cells the dataset filters out on the robot (crop box around the sensor, and the azimuth sectors within
  3 m in `grand_tour_box/.../lidar_filtering.yaml`) are removed from both grids with the same rule.
- Cells where neither grid has a return (mostly sky) count as agreement and are left out of the rates.

## Metrics

On cells where both grids have a return, with dr = simulated range - real range:

1. Range error: median |dr|, 90th percentile |dr|, and median dr (bias).
2. Missed returns: real return, no simulated return, as a share of real returns.
3. Phantom returns: simulated return, no real return, as a share of simulated returns.
4. Intensity (once an intensity model exists): Spearman correlation and median |difference| in reflectivity
   counts (0 to 255).

Each is reported per held-out scan and pooled, with 95% intervals from a bootstrap over held-out scans, and
broken down by range (0.7-5, 5-15, 15-40, 40+ m), incidence angle (0-30, 30-60, 60-80, 80-90 deg), ring,
and surface class (pavement, gravel/dirt, grass, trees and bushes, building wall, glass, vehicle, other),
labelled by projecting a pretrained segmentation of the HDR camera images onto the points.

## Held-out scans and scene

- Held out: every 20th Hesai scan (one every 2 s) of each mission, all of them, no picking.
- The scene for a held-out scan is built only from Hesai scans more than 10 s away from it, so its own
  viewpoint and the scans next to it are not in the map. Sensitivity at 5 s and 20 s is reported too.
- Coverage is reported: the share of the held-out scan's real returns that land within 10 cm of scene
  geometry. Low-coverage scans are reported separately, not dropped.
- Cross-sensor check: the same Hesai-built scene is used to simulate the ANYmal's own Velodyne VLP-16
  (different mount, beam pattern and timing), scored against real VLP-16 scans. The VLP-16 never
  contributes to the scene.

## Error budget

Each step adds one effect; the change in each metric is the effect's share of the gap.

| Step | Adds |
|---|---|
| Floor | Rays cast along each real return's own direction from the scan's pose: scene and pose error only, no sensor model |
| A | Naive sensor: uniform 1 deg table, whole sweep at one pose, one thin ray per firing, every hit returns |
| B | The unit's calibration file (per-channel elevation and azimuth offsets) |
| C | Firing times and the robot's motion during the 0.1 s sweep (pose interpolated per firing) |
| D | Beam divergence: several rays per firing, return chosen the way the sensor's return mode does |
| E | Return model: drop a return when the expected signal (reflectivity, incidence, range) is below a per-channel threshold |

Also reported: the pose source (DLIO odometry against the total-station positions), and, if their files are
public, the XT32 beam tables that ship with Isaac Sim and AWSIM swapped in for step B.

## The bar

Gated on hard surfaces (pavement, gravel/dirt ground, building walls), static parts of the scene, 1 to 40 m,
full model (step E), on each of HEAP-1 and LEICA-1:

- Median |dr| at most 3 cm and 90th percentile at most 15 cm.
- Missed returns at most 5% and phantom returns at most 5%.
- Cross-sensor VLP-16 on HEAP-1: median |dr| at most 5 cm, 90th percentile at most 25 cm.
- Metal against the CPU reference: at least 99.9% of firings agree on return or no return and on range
  within 1 mm.

Everything else (vegetation, glass, vehicles, people, beyond 40 m) is reported, not gated.

An effect counts as mattering only if its 95% interval for the change in the 90th percentile or in a rate
excludes zero.

Stop condition: if the floor alone has a median above 2 cm on hard surfaces, the scene or poses are the
bottleneck. Fix those first and make no claims about sensor effects until the floor is under 2 cm.

Why these numbers: the XT32 spec is +/-1 cm accuracy and 0.5 cm precision (1 sigma), so 3 cm is three
times the sensor's own accuracy. Physics raycasting baselines on car datasets were reported at 11 to 15 cm
median over all surfaces (UniSim's and NFL's LiDARsim baselines). Neural fields reach about 1 cm on frames
between training frames (NeuRAD on PandaSet). That is listed as the reference, not as a target.
