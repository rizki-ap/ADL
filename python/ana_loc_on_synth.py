r"""
ana_loc_on_synth.py - the locator (da_det_locate) on generated scenes with the UMA-8.

Generates drone passes with da_gen_physic onto the UMA-8 (device/mics/uma8.json, 1.2 m
tripod), adds noise at several SNRs and runs the detector + locator exactly as on a
recording. The generator's ground truth (drone position at the emission time) gives
the direction error. Noise:
  diffuse   isotropic pink ambient field (physical inter-mic coherence)
  common    the old pink layer, 50 % identical on all mics (zero delay = "a source
            straight overhead"); also run with the background-map subtraction (common_bg)
plus independent wind and the capsule self-noise.

Prints, per noise type and SNR: share of windows detected, and the median / 90 %
azimuth and great-circle direction error of the track (azimuth error grows near the
zenith, where azimuth is ill-defined; the great-circle error does not). Writes gen_fig/loc_on_synth.json and loc_on_synth.png.

Usage (from D:\GitHub\ADL):
    python python\ana_loc_on_synth.py            (~10 min)
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import da_gen_physic as phys  # noqa: E402
from da_gen_add_noise import band_power, layer_diffuse, layer_floor, layer_pink, layer_wind, loudest_band_power  # noqa: E402
import da_det_locate as L  # noqa: E402
from da_det_array import load_array  # noqa: E402

FS = 16000
SCENES = [  # drone, height m, speed m/s, closest horizontal distance m, heading deg
    ("mavic", 30.0, 10.0, 25.0, 0.0),
    ("mavic", 50.0, 12.0, 60.0, 120.0),
    ("mini", 25.0, 8.0, 15.0, 240.0),
    ("m300", 60.0, 12.0, 80.0, 45.0),
    ("fpv", 20.0, 20.0, 30.0, 300.0),
]
SNRS = [20, 10, 5, 0, -5]
DUR = 12.0


def scene(i, sc, arr_pos):
    name, h, v, off, hd = sc
    path = phys.flyover(h, v, DUR, offset=off, heading_deg=hd)
    res = phys.simulate(phys.PRESETS[name], path, arr_pos, DUR, phys.Air(25.0, 75.0),
                        phys.Options(seed=30 + i), progress=lambda *a: None)
    te = np.asarray(res.truth["emission_t"])[0]
    d = path.pos(te) - arr_pos.mean(0)
    tt = np.asarray(res.truth["t"]) - res.t0               # recording time of each truth sample
    az = np.rad2deg(np.arctan2(d[:, 1], d[:, 0])) % 360
    el = np.rad2deg(np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1])))
    return res.p, (tt, az, el)


def noise(kind, rng, n, pos):
    if kind == "diffuse":
        x = layer_diffuse(rng, n, FS, pos)
    else:
        x = layer_pink(rng, n, len(pos), 0.5)
        x = x / np.sqrt(band_power(x[0], FS))
    w = layer_wind(rng, n, FS, len(pos))
    w = w / np.sqrt(band_power(w[0], FS))
    return np.sqrt(0.8) * x + np.sqrt(0.2) * w


def main():
    import joblib
    from da_det_features import FeatureConfig, FeatureExtractor
    det = joblib.load(os.path.join(ROOT, "models", "detector_rf.joblib"))
    ex = FeatureExtractor(FeatureConfig(**det["feature_config"]))
    th = det["stage2_threshold"]
    arr = load_array("uma8")
    pos = phys.mic_array("uma8", 1.2)
    out = {k: {s: [] for s in SNRS} for k in ("diffuse", "common", "common_bg")}
    for i, sc in enumerate(SCENES):
        p, truth = scene(i, sc, pos)
        n = p.shape[1]
        pd, _ = loudest_band_power(p[0], FS)
        print(f"scene {i}: {sc}", flush=True)
        for kind in ("diffuse", "common"):
            rng = np.random.default_rng(100 + i)
            nz = noise(kind, rng, n, pos)
            fl = layer_floor(rng, n, FS, len(pos), 29.0)
            for snr in SNRS:
                y = p + nz * np.sqrt(pd / 10 ** (snr / 10) / band_power(nz[0], FS)) + fl
                V, t, _ = ex.windows(y[0].astype(np.float32))
                pr = det["model"].predict_proba(V)[:, 1]
                variants = [(kind, False)] + ([("common_bg", True)] if kind == "common" else [])
                for key, use_bg in variants:
                    rows = L.locate(y, arr, t, pr, th, ex.cfg.win_s, use_bg=use_bg)
                    e = L.errors(rows, truth, ex.cfg.win_s)
                    out[key][snr].append({"scene": i, "detected": float(np.mean([r["drone"] for r in rows])),
                                          "az_err": e[:, 1].tolist() if len(e) else [],
                                          "ang_err": e[:, 3].tolist() if len(e) else [],
                                          "el_true": [float(np.interp(r_[0], truth[0], truth[2])) for r_ in e] if len(e) else []})
    summ = {}
    print(f"\n{'noise':12s} {'SNR':>4s} {'detected':>9s} {'az med':>7s} {'az 90%':>7s} {'ang med':>7s} {'ang 90%':>7s}")
    for key, d in out.items():
        summ[key] = {}
        for snr, lst in d.items():
            errs = np.concatenate([np.array(x["az_err"]) for x in lst]) if any(x["az_err"] for x in lst) else np.array([])
            det_ = float(np.mean([x["detected"] for x in lst]))
            med = float(np.median(errs)) if len(errs) else float("nan")
            p90 = float(np.percentile(errs, 90)) if len(errs) else float("nan")
            ang = np.concatenate([np.array(x["ang_err"]) for x in lst]) if len(errs) else np.array([])
            am = float(np.median(ang)) if len(ang) else float("nan")
            a90 = float(np.percentile(ang, 90)) if len(ang) else float("nan")
            summ[key][snr] = {"detected": det_, "az_med": med, "az_p90": p90, "ang_med": am, "ang_p90": a90,
                              "n": int(len(errs))}
            print(f"{key:12s} {snr:4d} {100 * det_:8.0f}% {med:7.1f} {p90:7.1f} {am:7.1f} {a90:7.1f}")
    os.makedirs(os.path.join(HERE, "gen_fig"), exist_ok=True)
    json.dump({"scenes": SCENES, "summary": summ, "detail": out}, open(os.path.join(HERE, "gen_fig", "loc_on_synth.json"), "w"), indent=1)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for key, st in (("diffuse", "-o"), ("common", "-s"), ("common_bg", "--s")):
        ax.plot(SNRS, [summ[key][s]["ang_med"] for s in SNRS], st, label=f"{key} median")
        ax.plot(SNRS, [summ[key][s]["ang_p90"] for s in SNRS], st, alpha=0.4, label=f"{key} 90 %")
    ax.set_xlabel("SNR (dB, 50-4000 Hz, loudest second)")
    ax.set_ylabel("direction error (deg, great circle)")
    ax.set_yscale("log")
    ax.invert_xaxis()
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    ax.set_title("UMA-8 locator on generated passes")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "gen_fig", "loc_on_synth.png"), dpi=120)


if __name__ == "__main__":
    main()
