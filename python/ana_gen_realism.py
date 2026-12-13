r"""
ana_gen_realism.py - can a classifier tell generated drones from real ones?

The realism score of the generator. For every Salford flyover file (real), the
generator makes the same scene: same drone class, 10 m height, 15 m/s, the
microphone at the same lateral offset on a ground plate. Background noise is
added to the generated file at the level of the real file's quietest second
(pink + wind layers), so the classifier cannot simply use "no background".

Both are cut into the detector's 1 s windows; only windows within --within dB
(default 6) of the file's loudest are kept, so the drone, not the background,
dominates what the classifier sees. A random forest on the detector's 116 window
features learns real vs generated with grouped 5-fold cross-validation
(group = flight event or generated scene).

    AUC 0.5   indistinguishable (perfect generator, as far as these features see)
    AUC 1.0   trivially different
The most important features say what is still wrong.

Compare generator versions with --version: "fitted" (presets as in
da_gen_physic, loading fitted to hovers) or "v1" (no periodic loading,
turbulence 0.03, arm dip 0.05: the first version).

Usage (from D:\GitHub\ADL):  python python\ana_gen_realism.py [--version fitted|v1] [--mics M1,M5,M9]
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import soundfile as sf
from scipy.signal import welch, butter, resample_poly, sosfiltfilt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import da_gen_physic as phys  # noqa: E402
from da_gen_add_noise import layer_infra, layer_pink, layer_wind, band_power  # noqa: E402
from da_det_features import FeatureConfig, FeatureExtractor  # noqa: E402

FS = 16000
DRONE = {"M3": ("m300", None), "3p": ("mini", None), "Fp": ("fpv", None), "Yn": ("h520e", 1.983)}
MIC_Y = {1: -17.32, 2: -9.99, 3: -5.77, 4: -2.67, 5: 0.0, 6: 2.67, 7: 5.77, 8: 9.99, 9: 17.32}


def windows(ex, x, within_db):
    V, t, lev = ex.windows(x)
    keep = lev >= lev.max() - within_db
    return V[keep]


def quietest_second(x, fs, win=1.0):
    """The real file's quietest 1 s in 50-4000 Hz (the drone farthest away)."""
    sos = butter(4, [50, 4000], "bandpass", fs=fs, output="sos")
    n = int(win * fs)
    c = np.convolve(sosfiltfilt(sos, x) ** 2, np.ones(n) / n, "valid")
    i = int(np.argmin(c))
    return x[i:i + n]


def matched_noise(rng, x, n, fs):
    """Gaussian noise with the spectrum of the real file's quietest second above 50 Hz
    (smoothed over 1/6 octave) plus the fitted wind-pressure infrasound at the real file's
    1-50 Hz power: the background differs only in its random phase."""
    q = quietest_second(x, fs)
    f, P = welch(q, fs, nperseg=4096)
    lp = np.log(P + 1e-30)
    sm = np.array([lp[(f >= fi / 2 ** (1 / 12)) & (f <= fi * 2 ** (1 / 12))].mean() if fi > 0 else lp[0] for fi in f])
    F = np.fft.rfftfreq(n, 1 / fs)
    h = np.sqrt(np.exp(np.interp(F, f, sm)))
    h[F < 50] = 0.0
    y = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) * h, n)
    y *= np.sqrt(band_power(q, fs) / band_power(y, fs))
    return y + layer_infra(rng, n, fs, 1)[0] * np.sqrt(band_power(x, fs, 1.0, 50.0))


def quietest_band_power(x, fs, win=1.0):
    sos = butter(4, [50, 4000], "bandpass", fs=fs, output="sos")
    y = sosfiltfilt(sos, x) ** 2
    n = int(win * fs)
    c = np.convolve(y, np.ones(n) / n, "valid")
    return float(c.min())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--salford", default=os.path.join(ROOT, "dataset", "salford", "wav"))
    ap.add_argument("--version", choices=["fitted", "v1"], default="fitted")
    ap.add_argument("--mics", default="M1,M5,M9")
    ap.add_argument("--max-files", type=int, default=60)
    ap.add_argument("--within", type=float, default=6.0,
                    help="dB: keep windows within this of the file's loudest (6 = around the closest "
                         "approach, where the drone dominates the background)")
    ap.add_argument("--out", default=os.path.join(HERE, "gen_fig"))
    ap.add_argument("--bg", choices=["match", "infra", "v1"], default="match",
                    help="background for the generated twin: match = the real quietest second's spectrum above 50 Hz + "
                         "fitted infrasound at the real 1-50 Hz power (default); infra = pink+wind above 50 Hz at the real quietest "
                         "second + wind-pressure infrasound at the real file's 1-50 Hz power (v1.2); v1 = pink+wind only")
    ap.add_argument("--cache", default=None, help="folder to keep the simulated drone signals (re-runs skip simulate)")
    a = ap.parse_args()
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold

    ex = FeatureExtractor(FeatureConfig())
    pat = re.compile(r"^Ed_(3p|Fp|M3|Yn)_10_F15_.*_ev(\d+)_M(\d)\.wav$")
    mics = {int(m[1:]) for m in a.mics.split(",")}
    files = [f for f in sorted(glob.glob(os.path.join(a.salford, "Ed_*_F15_*.wav")))
             if pat.match(os.path.basename(f)) and int(pat.match(os.path.basename(f)).group(3)) in mics][:a.max_files]
    if a.version == "v1":
        opt_kw = dict(harm_amp=0.0, turbulence=0.03, arm_depth=0.05, rpm_spread=0.0)
    else:
        opt_kw = {}
    X, y, g = [], [], []
    rng = np.random.default_rng(0)
    air = phys.Air(10.0, 80.0)
    for i, f in enumerate(files):
        d, ev, mic = pat.match(os.path.basename(f)).groups()
        x, fs = sf.read(f)
        x = resample_poly(x - x.mean(), FS, fs)
        Vr = windows(ex, x, a.within)
        X.append(Vr); y += [0] * len(Vr); g += [f"real_{d}_{ev}"] * len(Vr)
        # generated twin
        name, mass = DRONE[d]
        spec = phys.PRESETS[name] if not mass else phys.replace(phys.PRESETS[name], mass=mass)
        dur = len(x) / FS
        micpos = np.array([[0.0, MIC_Y[int(mic)], 0.01]])
        cache = os.path.join(a.cache, f"{a.version}_{os.path.basename(f)[:-4]}.npy") if a.cache else None
        if cache and os.path.exists(cache):
            p = np.load(cache)
        else:
            res = phys.simulate(spec, phys.flyover(10.0, 15.0, min(dur, 12.0)), micpos, min(dur, 12.0), air,
                                phys.Options(ground=1.0, seed=100 + i, **opt_kw), progress=lambda *a_: None)
            p = res.p[0]
            if cache:
                os.makedirs(a.cache, exist_ok=True)
                np.save(cache, p)
        n = len(p)
        nz = 0.8 ** 0.5 * layer_pink(rng, n, 1, 1.0)[0] + 0.2 ** 0.5 * layer_wind(rng, n, FS, 1)[0]
        if a.bg == "match":
            nz = matched_noise(rng, x, n, FS)
        elif a.bg == "infra":
            # match the real background in two bands: 50-4000 Hz (quietest second) and the
            # wind-pressure infrasound below 50 Hz (whole file; the drones have nothing there)
            nz = sosfiltfilt(butter(4, 50, "highpass", fs=FS, output="sos"), nz)
            nz *= np.sqrt(quietest_band_power(x, FS) / band_power(nz, FS))
            nz += layer_infra(rng, n, FS, 1)[0] * np.sqrt(band_power(x, FS, 1.0, 50.0))
        else:
            nz *= np.sqrt(quietest_band_power(x, FS) / band_power(nz, FS))
        Vg = windows(ex, p + nz, a.within)
        X.append(Vg); y += [1] * len(Vg); g += [f"gen_{i}"] * len(Vg)
        print(f"  {os.path.basename(f)}: {len(Vr)} real, {len(Vg)} generated windows")
    X = np.concatenate(X)
    y = np.array(y)
    g = np.array(g)
    oof = np.zeros(len(y))
    imp = np.zeros(X.shape[1])
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, g):
        m = RandomForestClassifier(200, min_samples_leaf=3, n_jobs=-1, random_state=0).fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
        imp += m.feature_importances_
    auc = roc_auc_score(y, oof)
    names = ex.window_names()
    top = np.argsort(imp)[::-1][:10]
    print(f"\nGenerator '{a.version}': real vs generated AUC {auc:.3f} "
          f"({(y == 0).sum()} real, {(y == 1).sum()} generated windows, {len(files)} files)")
    print("Features that give it away (importance, real mean -> generated mean):")
    for k in top:
        print(f"  {names[k]:18s} {imp[k] / 5:.3f}   {X[y == 0, k].mean():8.3f} -> {X[y == 1, k].mean():8.3f}")
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, f"realism_{a.version}.json"), "w") as f:
        json.dump({"version": a.version, "within_db": a.within, "auc": auc, "n_real": int((y == 0).sum()), "n_gen": int((y == 1).sum()),
                   "files": [os.path.basename(f) for f in files],
                   "top_features": [{"name": names[k], "importance": float(imp[k] / 5),
                                     "real_mean": float(X[y == 0, k].mean()), "gen_mean": float(X[y == 1, k].mean())}
                                    for k in top]}, f, indent=1)


if __name__ == "__main__":
    main()
