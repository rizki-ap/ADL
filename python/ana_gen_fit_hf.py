r"""
ana_gen_fit_hf.py - fit the high-order loading harmonics (above 2 kHz) to the Salford hovers.

The hover fit (ana_gen_fit_hover.py) sees the first 8 blade harmonics, up to 0.7-1.7 kHz.
Above that the generator extrapolated the power law a_k = A k^-n as perfectly periodic
tones. Real hovers are different at 2-4 kHz (the realism test's main give-away):

  tilt   level of 2-4 kHz minus 50-1000 Hz (dB)      M300: real -7.5, v1.3 -3.5
  flat   spectral flatness in 2-4 kHz (0 = tones, 1 = white): real 0.52-0.54, v1.3 0.36-0.48
  jump   frame-to-frame change of the 2-4 kHz level (dB, 32 ms frames): real 0.34-0.52, v1.3 0.25-0.29

Three per-drone settings act on the harmonics above the 8th blade harmonic only:
  harm_hf_roll    extra roll-off (dB/octave)                 -> tilt
  harm_hf_jitter  azimuth wander per blade (rad, 100 Hz)     -> flat (tones spread into broadband)
  harm_hf_mod     level bursts per blade (neper, 10 Hz)      -> jump

Fitted one after the other on a grid (roll, then jitter, then mod), background = the
real file's quietest second (spectrum-matched) plus the fitted infrasound.
Writes gen_fig/hf_fit.json. The flyovers stay the independent check (ana_gen_realism.py).

Usage (from D:\GitHub\ADL):
    python python\ana_gen_fit_hf.py          (~15 min)
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import ana_gen_fluct as F  # noqa: E402
import ana_gen_realism as R  # noqa: E402

FS = 16000
GRID = {"harm_hf_roll": [-6.0, -3.0, 0.0, 3.0, 6.0, 9.0, 12.0],
        "harm_hf_jitter": [0.0, 0.05, 0.1, 0.2, 0.35],
        "harm_hf_mod": [0.0, 0.2, 0.4, 0.6, 0.9]}
TARGET = {"harm_hf_roll": "tilt", "harm_hf_jitter": "flat", "harm_hf_mod": "jump"}


def hf_stats(y):
    f, P = F.frames_power(y)
    b = (f > 2000) & (f < 4000)
    flat = np.exp(np.log(P[:, b] + 1e-20).mean(1)) / P[:, b].mean(1)
    hb = F.db(P[:, b].sum(1))
    return {"tilt": float(hb.mean() - F.db(P[:, (f >= 50) & (f < 1000)].sum(1)).mean()),
            "flat": float(flat.mean()), "jump": float(np.std(np.diff(hb)) / np.sqrt(2))}


def _gen(name, mass, xs, kw, seconds):
    rng = np.random.default_rng(4)
    out = []
    for i, x in enumerate(xs):
        p, _ = F.sim_hover(name, mass, seconds, 20 + i, kw)
        out.append(hf_stats(p + R.matched_noise(rng, x, len(p), FS)))
    return {k: float(np.mean([o[k] for o in out])) for k in out[0]}


def fit_one(args):
    name, mass, files, salford, seconds = args
    xs = []
    for fn in files:
        x, fs = sf.read(os.path.join(salford, fn + ".wav"))
        xs.append(resample_poly(x - x.mean(), FS, fs))
    real = [hf_stats(x) for x in xs]
    real = {k: float(np.mean([r[k] for r in real])) for k in real[0]}
    kw, log = {}, []
    base = _gen(name, mass, xs, {"harm_hf_roll": 0.0, "harm_hf_jitter": 0.0, "harm_hf_mod": 0.0}, seconds)
    for par, grid in GRID.items():
        key = TARGET[par]
        res = []
        for v in grid:
            g = _gen(name, mass, xs, {**kw, par: v}, seconds)
            res.append((abs(g[key] - real[key]), v, g))
            log.append({"set": {**kw, par: v}, "gen": g})
        _, best, g = min(res, key=lambda r: r[0])
        kw[par] = best
    return name, {"files": files, "real": real, "v1.3": base, "fit": kw, "gen": g, "log": log}


def main():
    salford = os.path.join(ROOT, "dataset", "salford", "wav")
    if len(sys.argv) > 1:
        salford = sys.argv[1]
    jobs = [(n, m, f, salford, 6.0) for n, m, f in F.HOVERS]
    with Pool(min(len(jobs), os.cpu_count() or 1)) as pool:
        out = dict(pool.map(fit_one, jobs))
    print(f"{'drone':6s} {'stat':5s} {'real':>7s} {'v1.3':>7s} {'fit':>7s}   settings")
    for n, d in out.items():
        for k in ("tilt", "flat", "jump"):
            print(f"{n:6s} {k:5s} {d['real'][k]:7.2f} {d['v1.3'][k]:7.2f} {d['gen'][k]:7.2f}   " +
                  (" ".join(f"{p}={v}" for p, v in d["fit"].items()) if k == "tilt" else ""))
    os.makedirs(os.path.join(HERE, "gen_fig"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "gen_fig", "hf_fit.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
