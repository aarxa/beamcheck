# beamcheck demo

A browser viewer for held-out scans: each of the scan's 64,000 laser firings is drawn along its beam at
the real range and at each simulation step's range, coloured by the error. Live at
https://aarxa.github.io/beamcheck/.

- `export.py` turns a scoring run's outputs into the viewer's data: a `manifest.json` (beam table, poses,
  per-scan and mission scores, the robot's path) and one gzipped file per scan of `uint16` millimetre
  ranges (real, floor, A, B1, B2, C) plus the surface class of each firing, and the nearest front-camera
  frame.
- `site/` is the static page: `index.html`, `style.css`, `app.js`, and three.js (MIT) in `vendor/`.

The exported data is derived from the GrandTour dataset, so like `data/` and `out/` it stays out of
`main` (`site/data/` is ignored) and is published only on the `gh-pages` branch, under CC BY-SA 4.0.

```bash
.venv/bin/python -I demo/export.py out/HEAP-1/held-out-10s --scans 16   # writes demo/site/data/
python3 -m http.server 5230 --directory demo/site                         # open http://localhost:5230
```

Publish by copying `demo/site/` (with `data/` and a `poster.jpg`) onto the `gh-pages` branch.
