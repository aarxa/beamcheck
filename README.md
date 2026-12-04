# beamcheck

An open LiDAR simulator scored beam by beam against real scans. The real sensor is the Hesai XT32 on
ETH Zürich's ANYmal in the [GrandTour dataset](https://grand-tour.leggedrobotics.com/). One real scan is
held out, the scene is built from scans taken at other times, and the held-out scan is simulated with the
sensor's own beam table, firing times and the robot's motion during the sweep. Every laser firing is then
compared: range error, returns the simulator missed, and returns it invented.

The goal is an error budget: how much of the gap between simulation and the real sensor each modelled
effect closes, by surface, range and incidence angle.

**Status:** the scoring rules and the pass bar are in [PROTOCOL.md](PROTOCOL.md), committed before any
simulation was run. No results yet.

## Data

GrandTour dataset by the Robotic Systems Lab, ETH Zürich. The dataset website states the data licence as
CC BY-SA 4.0. Anything derived from it that this repository publishes is under the same licence. This
project is not affiliated with ETH Zürich. If you use the data, cite GrandTour (arXiv:2602.18164) and
Boxi (Frey, Tuna et al., RSS 2025).

## Licence

Code: [MIT](LICENSE).
