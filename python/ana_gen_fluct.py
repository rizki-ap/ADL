r"""
ana_gen_fluct.py - how the drone sound changes over time: real (Salford) vs generated.

The realism classifier's strongest give-away after the spectrum was level_std: the
level of the detector's 32 ms frames moves ~4 dB within a second in real flyovers
and ~2 dB in generated ones. This script measures the time behaviour on the
cleanest view (hovers, 10 m above the centre microphone: no geometry change, so
every fluctuation comes from the drone or the air) and on flyovers:

  level_std    std of the 32 ms frame level within 1 s windows (the detector feature), median
  band_fast    per octave band (125 Hz - 4 kHz): std of the band level after removing
               its 1 s moving average (fast fluctuation only), dB
  mod_*        where the broadband level fluctuation lives: share of its variance
               at 0.3-2 Hz, 2-6 Hz, 6-15 Hz
  tone_std     std of the first blade-pass harmonics' level (32 ms frames, +-4 % band), dB
  level_std_50 the same above 50 Hz (drone only; real quiet files are dominated by infrasound)
  slow_*       std of the 50 Hz-1 kHz and 1-4 kHz level over 0.25-2 Hz (4 s detrend, 0.25 s smoothing)
  f_jit        std of the blade-pass frequency (centre of the harmonic cluster, 128 ms frames), after removing a
               linear trend, relative (= effective rpm jitter seen at the microphone)
  f_band       frequency below which half of that jitter variance lies, Hz

--fit: for each hovered drone, simulate load_mod on a grid and pick the value whose
slow drift (both bands) and level_std_50 are closest to the real hovers; writes
gen_fig\fluct_fit.json with the values to put into da_gen_physic.PRESETS.

Usage (from D:\GitHub\ADL):
    python python\ana_gen_fluct.py                      # real vs current generator
    python python\ana_gen_fluct.py --set rpm_jitter=0.02 --set rpm_band=4
    python python\ana_gen_fluct.py --fit                # per-drone load_mod (~5 min)
"""
import argparse
import json
import os
import sys

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfiltfilt, welch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import da_gen_physic as phys  # noqa: E402

FS = 16000
NFFT, HOP = 2048, 512
OCT = [125, 250, 500, 1000, 2000, 4000]
HOVERS = [  # preset, mass, files (centre mic M5, 10 m above), BPF from ana_gen_fit_hover
    ("mini", None, ["46212081_Ed_3p_10_H00_N_C_nw_ev1_M5", "Ed_3p_10_H00_N_C_nw_ev2_M5", "Ed_3p_10_H00_N_C_nw_ev3_M5"]),
    ("m300", None, ["Ed_M3_10_H00_N_C_nw_ev1_M5"]),
    ("h520e", 1.983, ["Ed_Yn_10_H00_Y_C_nw_ev1_M5"]),
]


def frames_power(x):
    n = 1 + (len(x) - NFFT) // HOP
    idx = np.arange(NFFT)[None, :] + HOP * np.arange(n)[:, None]
    X = np.fft.rfft(x[idx] * np.hanning(NFFT)[None, :], axis=1)
    return np.fft.rfftfreq(NFFT, 1 / FS), np.abs(X) ** 2


def db(p):
    return 10 * np.log10(p + 1e-20)


def detrend_ma(v, n):
    k = np.ones(n) / n
    pad = np.concatenate([np.full(n, v[0]), v, np.full(n, v[-1])])
    return v - np.convolve(pad, k, "same")[n:-n]


def stats(x, bpf):
    f, P = frames_power(x)
    lev = db(P.sum(1))
    per = int(round(1.0 * FS / HOP))
    wstd = [lev[s:s + per].std() for s in range(0, len(lev) - per + 1, per // 2)]
    out = {"level_std": float(np.median(wstd))}
    # the same above 50 Hz: real quiet recordings carry strong infrasound (wind pressure on
    # the ground plate) that dominates the detector's all-bin level; this is the drone part
    l50 = db(P[:, f >= 50].sum(1))
    out["level_std_50"] = float(np.median([l50[s:s + per].std() for s in range(0, len(l50) - per + 1, per // 2)]))
    out["infra_share"] = float(P[:, f < 20].sum() / P.sum())
    # slow drift of the drone level (0.25-2 Hz): 4 s detrend, 0.25 s smoothing
    for lo, hi in ((50, 1000), (1000, 4000)):
        b = (f >= lo) & (f < hi)
        v = detrend_ma(db(P[:, b].sum(1)), 4 * per)
        v = np.convolve(v, np.ones(per // 4) / (per // 4), "same")[per:-per]
        out[f"slow_{lo}_{hi}"] = float(v.std())
    for fc in OCT:
        b = (f >= fc / np.sqrt(2)) & (f < fc * np.sqrt(2))
        out[f"band_fast_{fc}"] = float(detrend_ma(db(P[:, b].sum(1)), per).std())
    # modulation spectrum of the broadband level
    lv = detrend_ma(lev, 4 * per)
    fm, Pm = welch(lv, FS / HOP, nperseg=min(len(lv), 128))
    tot = Pm[(fm >= 0.3) & (fm < 15)].sum() + 1e-20
    for lo, hi in ((0.3, 2), (2, 6), (6, 15)):
        out[f"mod_{lo}_{hi}"] = float(Pm[(fm >= lo) & (fm < hi)].sum() / tot)
    # tone level fluctuation (harmonics 1-2)
    tb = np.zeros(len(f), bool)
    for m in (1, 2):
        tb |= (f > m * bpf * 0.96) & (f < m * bpf * 1.04)
    out["tone_std"] = float(detrend_ma(db(P[:, tb].sum(1)), per).std())
    # blade-pass frequency track on long frames: harmonic with the best peak-to-median ratio
    nf, hp = 8192, 2048
    n = 1 + (len(x) - nf) // hp
    idx = np.arange(nf)[None, :] + hp * np.arange(n)[:, None]
    S = np.abs(np.fft.rfft(x[idx] * np.hanning(nf)[None, :], axis=1)) ** 2
    ff = np.fft.rfftfreq(nf, 1 / FS)
    Sm = S.mean(0)
    best, track = -1, None
    for m in range(1, 7):
        b = np.where((ff > m * bpf * 0.95) & (ff < m * bpf * 1.05))[0]
        if len(b) < 5:
            continue
        snr = Sm[b].max() / (np.median(Sm[(ff > m * bpf * 0.7) & (ff < m * bpf * 1.3)]) + 1e-30)
        if snr > best:
            # power-weighted centre of the harmonic's cluster (the rotors' lines), robust to
            # the strongest line switching between rotors
            w = (S[:, b] - np.median(S[:, b], 1, keepdims=True)).clip(0)
            best, track = snr, (w * ff[b][None, :]).sum(1) / (w.sum(1) + 1e-30) / m
    t = np.arange(len(track))
    r = track - np.polyval(np.polyfit(t, track, 1), t)
    out["f_jit"] = float(r.std() / track.mean())
    fj, Pj = welch(r, FS / hp, nperseg=min(len(r), 32))
    cs = np.cumsum(Pj[1:]) / (Pj[1:].sum() + 1e-30)
    out["f_band"] = float(fj[1:][np.searchsorted(cs, 0.5)])
    return out


def sim_hover(name, mass, seconds, seed, opt_kw):
    spec = phys.PRESETS[name]
    if mass:
        spec = phys.replace(spec, mass=mass)
    res = phys.simulate(spec, phys.hover(0.0, 0.0, 10.0), np.array([[0.0, 0.0, 0.01]]), seconds,
                        phys.Air(10.0, 80.0), phys.Options(ground=1.0, seed=seed, **opt_kw), progress=lambda *a: None)
    return res.p[0], float(np.mean(res.truth["bpf_hz"]))


def bg_noise(x, n, rng):
    """Background at the level of the real file's quietest 1 s, 50 Hz - 4 kHz (pink)."""
    from da_gen_add_noise import layer_pink, band_power
    sos = butter(4, [50, 4000], "bandpass", fs=FS, output="sos")
    y = sosfiltfilt(sos, x) ** 2
    q = float(np.convolve(y, np.ones(FS) / FS, "valid").min())
    nz = layer_pink(rng, n, 1, 1.0)[0]
    return nz * np.sqrt(q / band_power(nz, FS))


def parse_set(items):
    kw = {}
    for s in items:
        k, v = s.split("=")
        kw[k] = None if v == "None" else float(v)
    return kw


def run(salford, opt_kw, seconds=8.0, verbose=True):
    fit = json.load(open(os.path.join(HERE, "gen_fig", "hover_fit.json")))
    rows = []
    rng = np.random.default_rng(1)
    for name, mass, files in HOVERS:
        bpf = fit[name]["bpf_hz"]
        for i, fn in enumerate(files):
            x, fs = sf.read(os.path.join(salford, fn + ".wav"))
            x = resample_poly(x - x.mean(), FS, fs)
            sr = stats(x, bpf)
            p, bpf_g = sim_hover(name, mass, seconds, 10 + i, opt_kw)
            sg = stats(p + bg_noise(x, len(p), rng), bpf_g)
            rows.append({"drone": name, "file": fn, "real": sr, "gen": sg})
            if verbose:
                print(f"  {name:6s} {fn[-12:]}  level_std {sr['level_std']:.2f} / {sg['level_std']:.2f} dB   "
                      f"f_jit {100 * sr['f_jit']:.2f} / {100 * sg['f_jit']:.2f} %   "
                      f"tone_std {sr['tone_std']:.2f} / {sg['tone_std']:.2f} dB")
    return rows


FIT_KEYS = ("slow_50_1000", "slow_1000_4000", "level_std_50")


def _fit_one(args):
    salford, name, mass, files, bpf, grid, seconds = args
    rng = np.random.default_rng(2)
    real, xs = [], []
    for fn in files:
        x, fs = sf.read(os.path.join(salford, fn + ".wav"))
        x = resample_poly(x - x.mean(), FS, fs)
        xs.append(x)
        real.append(stats(x, bpf))
    r = {k: float(np.mean([s_[k] for s_ in real])) for k in FIT_KEYS}
    res = []
    for lm in grid:
        g = []
        for i, x in enumerate(xs):
            p, bg = sim_hover(name, mass, seconds, 10 + i, {"load_mod": lm})
            g.append(stats(p + bg_noise(x, len(p), rng), bg))
        gm = {k: float(np.mean([s_[k] for s_ in g])) for k in FIT_KEYS}
        cost = float(sum((gm[k] - r[k]) ** 2 for k in FIT_KEYS))
        res.append({"load_mod": lm, "gen": gm, "cost": cost})
    best = min(res, key=lambda d: d["cost"])
    return name, {"files": files, "real": r, "grid": res, "load_mod": best["load_mod"]}


def fit(salford, seconds, grid=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6)):
    from multiprocessing import Pool
    hf = json.load(open(os.path.join(HERE, "gen_fig", "hover_fit.json")))
    jobs = [(salford, n, m, f, hf[n]["bpf_hz"], grid, seconds) for n, m, f in HOVERS]
    with Pool(min(len(jobs), os.cpu_count() or 1)) as pool:
        out = dict(pool.map(_fit_one, jobs))
    for n, d in out.items():
        b = [g for g in d["grid"] if g["load_mod"] == d["load_mod"]][0]["gen"]
        print(f"{n:6s} load_mod {d['load_mod']:.2f}   " + "   ".join(
            f"{k} {d['real'][k]:.2f}/{b[k]:.2f}" for k in FIT_KEYS) + "  (real/gen dB)")
    return out


def summary(rows):
    keys = list(rows[0]["real"].keys())
    print(f"\n{'statistic':16s} {'real':>8s} {'gen':>8s}   (mean over {len(rows)} hovers)")
    out = {}
    for k in keys:
        r = np.mean([x["real"][k] for x in rows])
        g = np.mean([x["gen"][k] for x in rows])
        out[k] = (float(r), float(g))
        print(f"{k:16s} {r:8.4f} {g:8.4f}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--salford", default=os.path.join(ROOT, "dataset", "salford", "wav"))
    ap.add_argument("--set", action="append", default=[], help="Options field=value for the generator")
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--out", default=os.path.join(HERE, "gen_fig", "fluct.json"))
    ap.add_argument("--fit", action="store_true", help="fit load_mod per drone, write gen_fig/fluct_fit.json")
    a = ap.parse_args()
    if a.fit:
        out = fit(a.salford, a.seconds)
        json.dump(out, open(os.path.join(os.path.dirname(a.out), "fluct_fit.json"), "w"), indent=1)
        return
    kw = parse_set(a.set)
    rows = run(a.salford, kw, a.seconds)
    s = summary(rows)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump({"options": kw, "summary": s, "rows": rows}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
