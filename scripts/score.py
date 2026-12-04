#!/usr/bin/env python3
"""Score simulated scans (from scripts/run_ladder.py) by PROTOCOL.md: range error, missed and phantom returns.

Pooled over all scans in the folder, with 95% intervals from 2000 bootstrap resamples of whole scans, broken
down by range, incidence and ring, plus the change from each step to the next with its own interval.

Week 1 has no surface labels yet, so nothing here is the gated number (hard surfaces). "All surfaces, 1-40 m"
is the closest stand-in and is labelled as such.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from beamcheck.simulate import STEPS

RANGE_BINS = [(0.7, 5), (5, 15), (15, 40), (40, 1e9)]
INC_BINS = [(0, 30), (30, 60), (60, 80), (80, 90.01)]
B = 2000

# |dr| and dr histograms: 0.25 mm bins to 1 m, then coarse to 200 m
EDGES = np.r_[np.arange(0, 1, 0.00025), np.geomspace(1, 200, 101)]
SIGNED = np.r_[-EDGES[:0:-1], EDGES]


def quantile(hist, edges, q):
    """Quantiles of histogrammed data, interpolated inside bins. hist (..., bins)."""
    c = np.cumsum(hist, -1)
    n = c[..., -1:]
    target = q * n
    i = np.minimum((c < target).sum(-1), hist.shape[-1] - 1)
    lo = np.take_along_axis(c, np.maximum(i - 1, 0)[..., None], -1)[..., 0] * (i > 0)
    h = np.take_along_axis(hist, i[..., None], -1)[..., 0]
    f = np.where(h > 0, (target[..., 0] - lo) / np.maximum(h, 1), 0.5)
    v = edges[i] + f * (edges[i + 1] - edges[i])
    return np.where(n[..., 0] > 0, v, np.nan)


class Tally:
    """Per scan sums for one subset of cells: histograms of |dr| and dr, and the counts behind the rates."""

    def __init__(self, n_scans):
        self.abs = np.zeros((n_scans, len(EDGES) - 1), np.float32)
        self.sgn = np.zeros((n_scans, len(SIGNED) - 1), np.float32)
        self.real = np.zeros(n_scans)      # real returns in the subset
        self.missed = np.zeros(n_scans)
        self.sim = np.zeros(n_scans)       # simulated returns in the subset
        self.phantom = np.zeros(n_scans)

    def add(self, i, dr=None, real=0, missed=0, sim=0, phantom=0):
        if dr is not None and len(dr):
            self.abs[i] += np.histogram(np.minimum(np.abs(dr), 199.9), EDGES)[0]
            self.sgn[i] += np.histogram(np.clip(dr, -199.9, 199.9), SIGNED)[0]
        self.real[i] += real
        self.missed[i] += missed
        self.sim[i] += sim
        self.phantom[i] += phantom

    def stats(self, w):
        """Metrics for scan weights w (n_scans,) or (R, n_scans): median, p90, bias in cm; missed, phantom share."""
        a, s = w @ self.abs, w @ self.sgn
        return dict(median=quantile(a, EDGES, 0.5) * 100, p90=quantile(a, EDGES, 0.9) * 100,
                    bias=quantile(s, SIGNED, 0.5) * 100,
                    missed=(w @ self.missed) / np.maximum(w @ self.real, 1),
                    phantom=(w @ self.phantom) / np.maximum(w @ self.sim, 1),
                    n=w @ self.abs.sum(1))


def subsets(real, sim, inc, ring, covered, planarity):
    """Cell masks for each breakdown: (name, mask for both-hit/missed by real range, mask for phantoms by sim range)."""
    near = (real >= 1) & (real < 40)
    out = [("all surfaces, 1-40 m", near, (sim >= 1) & (sim < 40)),
           # diagnostics, not protocol breakdowns: returns with scene geometry near them, and flat hit surfels
           ("diagnostic: real returns with a surfel within 10 cm, 1-40 m", near & covered, np.zeros_like(near)),
           ("diagnostic: hit surfel planarity >= 0.95, 1-40 m", near & (planarity >= 0.95), near & (planarity >= 0.95)),
           ("all ranges", np.isfinite(real) | True, np.isfinite(sim) | True)]
    for lo, hi in RANGE_BINS:
        out.append((f"range {lo:g}-{hi:g} m" if hi < 1e8 else f"range {lo:g}+ m",
                    (real >= lo) & (real < hi), (sim >= lo) & (sim < hi)))
    for lo, hi in INC_BINS:      # incidence only exists where the simulation hit; rates here are for both-hit cells
        m = (inc >= lo) & (inc < hi) & (real >= 1) & (real < 40)
        out.append((f"incidence {lo:g}-{hi:g} deg, 1-40 m", m, m))
    for r0 in range(0, 32, 4):
        m = (ring >= r0) & (ring < r0 + 4)
        out.append((f"rings {r0}-{r0 + 3}, 1-40 m", m & (real >= 1) & (real < 40), m & (sim >= 1) & (sim < 40)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", help="out/<mission>/<set>-<window>s")
    ap.add_argument("--write", default=None, help="also write the report to this file")
    ap.add_argument("--min-coverage", type=float, default=0.0, help="only scans with at least this coverage")
    args = ap.parse_args()
    files = sorted(Path(args.folder).glob("scan_*.npz"))
    if not files:
        sys.exit("no scans")

    tallies, cover, meta = {}, [], []
    ring = np.broadcast_to(np.arange(32)[:, None], (32, 2000))
    kept = []
    for f in files:
        z = np.load(f)
        real = z["real_range"]
        c = z["coverage"][np.isfinite(real)].mean()
        if c < args.min_coverage:
            continue
        i = len(kept)
        kept.append(f)
        cover.append(c)
        meta.append((int(f.stem.split("_")[1]), float(z["turn_dps"]), float(z["speed"])))
        for step in STEPS:
            sim = z[f"{step}_range"]
            inc = z[f"{step}_incidence"].astype(np.float32)
            pl = z[f"{step}_planarity"].astype(np.float32)
            for name, m_real, m_sim in subsets(real, sim, inc, ring, z["coverage"], pl):
                t = tallies.setdefault((step, name), Tally(len(files)))
                rh, sh = np.isfinite(real), np.isfinite(sim)
                both = rh & sh & m_real
                if step == "floor":       # the floor only casts real returns' beams: no phantoms by construction
                    t.add(i, sim[both] - real[both], real=(rh & m_real).sum(), missed=(rh & ~sh & m_real).sum())
                else:
                    t.add(i, sim[both] - real[both], real=(rh & m_real).sum(), missed=(rh & ~sh & m_real).sum(),
                          sim=(sh & m_sim).sum(), phantom=(sh & ~rh & m_sim).sum())
    n = len(kept)
    rng = np.random.default_rng(0)
    W = np.stack([np.bincount(rng.integers(0, n, n), minlength=len(files)) for _ in range(B)]).astype(np.float32)
    w1 = np.r_[np.ones(n), np.zeros(len(files) - n)].astype(np.float32)

    def fmt(t):
        p, b = t.stats(w1), t.stats(W)
        lo = {k: np.nanpercentile(v, 2.5) for k, v in b.items()}
        hi = {k: np.nanpercentile(v, 97.5) for k, v in b.items()}
        cm = lambda k: f"{p[k]:6.2f} [{lo[k]:.2f}, {hi[k]:.2f}]"
        pc = lambda k: f"{100 * p[k]:5.1f}% [{100 * lo[k]:.1f}, {100 * hi[k]:.1f}]"
        return cm("median"), cm("p90"), cm("bias"), pc("missed"), pc("phantom"), int(p["n"])

    lines = [f"{args.folder}: {n} scans (indices {meta[0][0]}..{meta[-1][0]}), bootstrap over scans, {B} resamples",
             f"coverage (real returns within 10 cm of a surfel centre): median {np.median(cover):.3f}, "
             f"min {np.min(cover):.3f}, scans below 0.8: {int(np.sum(np.array(cover) < 0.8))}",
             "range errors in cm (median |dr|, 90th percentile |dr|, median dr), rates in % of real / simulated returns",
             "the floor casts only real returns' own beams, so it has no phantom rate", ""]
    names = [nm for (st, nm) in tallies if st == "floor"]
    for name in names:
        lines.append(name)
        lines.append(f"  {'step':6s} {'median |dr|':>22s} {'p90 |dr|':>22s} {'bias':>22s} {'missed':>20s} "
                     f"{'phantom':>20s} {'both-hit cells':>15s}")
        for step in STEPS:
            m, p9, bi, mi, ph, cnt = fmt(tallies[(step, name)])
            if step == "floor":
                ph = "-"
            if name.startswith("incidence") or "planarity" in name:   # from the simulated hit: no missed/phantom
                mi = ph = "-"
            if "within 10 cm" in name:             # a property of real returns: no phantom rate
                ph = "-"
            lines.append(f"  {step:6s} {m:>22s} {p9:>22s} {bi:>22s} {mi:>20s} {ph:>20s} {cnt:>15d}")
        lines.append("")

    lines.append("change from step to step (all surfaces, 1-40 m), 95% interval; * = interval excludes zero")
    name = "all surfaces, 1-40 m"
    for a, b in zip(STEPS[1:-1], STEPS[2:]):
        pa, pb = tallies[(a, name)].stats(W), tallies[(b, name)].stats(W)
        qa, qb = tallies[(a, name)].stats(w1), tallies[(b, name)].stats(w1)
        parts = []
        for k, scale, unit in [("median", 1, "cm"), ("p90", 1, "cm"), ("missed", 100, "pt"), ("phantom", 100, "pt")]:
            d = (pb[k] - pa[k]) * scale
            lo, hi = np.nanpercentile(d, [2.5, 97.5])
            star = "*" if lo > 0 or hi < 0 else " "
            parts.append(f"{k} {(qb[k] - qa[k]) * scale:+.2f} {unit} [{lo:+.2f}, {hi:+.2f}]{star}")
        lines.append(f"  {a:>2s} -> {b:2s}: " + "   ".join(parts))
    text = "\n".join(lines)
    print(text)
    if args.write:
        Path(args.write).write_text(text + "\n")


if __name__ == "__main__":
    main()
