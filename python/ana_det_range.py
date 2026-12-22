r"""
ana_det_range.py - detection range: how far away does the current detector hear each drone?

Analysis script (may use both pipelines). The generator makes each drone HOVERING at a
horizontal distance and height from the microphone (a stationary target: no Doppler or
closing-speed help); a synthetic background is added at a fixed A-weighted level; the
detector reads ONLY the WAV (centre microphone, 1.2 m) and its 1 s window decisions are
scored afterwards with the generator's ground truth (slant range).

Background (no file the detector was trained on):
    ambient   pink 80 % + wind 20 % (da_gen_env), wind infrasound -15 dB (calm),
              scaled to the target LAeq (dBA): 35 quiet rural night, 45 rural day, 55 suburban
    floor     UMA-8 capsule self-noise (device/mics/uma8.json), added at its own level
Ground: grass-like reflection 0.8; air 15 C, 70 % RH (ISO 9613-1 absorption).

Outputs (python/gen_fig/): det_range.json (every scene), det_range.png (Pd vs slant range),
and printed tables: detection range (Pd >= 0.5) per drone, height and background,
false-alarm rate on background alone.

Usage (from D:\GitHub\ADL):
    python python\ana_det_range.py                         (5 drones x 7 distances (0-200 m) x 3 heights, ~10 min on 2 cores)
    python python\ana_det_range.py --drones m300 --distances 100,300 --heights 60 --levels 45
The drone signals are cached (--cache, default dataset/synth/det_range): rerunning with other
backgrounds or detector models reuses them.
"""
import argparse
import json
import os
import sys
import tempfile
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)


# ---------------------------------------------------------------- generator side
def scene_key(drone, dist, height, duration, seed):
    """Cache name; includes a hash of the drone preset, so a refitted preset is regenerated."""
    import hashlib
    from dataclasses import asdict
    from da_gen_drone import PRESETS
    h = hashlib.sha1(repr(sorted(asdict(PRESETS[drone]).items())).encode()).hexdigest()[:8]
    return f"{drone}_{h}_d{dist:g}_h{height:g}_t{duration:g}_s{seed}"


def make_scene(job):
    """Drone signal (Pa) at the microphone + ground truth; cached as .npz."""
    drone, dist, height, duration, seed, cache = job
    fn = os.path.join(cache, scene_key(drone, dist, height, duration, seed) + ".npz")
    if os.path.exists(fn):
        return fn
    import da_gen_config as gcfg
    from da_gen_scene import simulate
    cfg = gcfg.load([], [f"drone.type={drone}", "flight.path=hover", f"flight.offset_m={dist}",
                         f"flight.height_m={height}", "sensor.array=single", "sensor.height_m=1.2",
                         f"run.duration_s={duration}", f"run.seed={seed}", "environment.enabled=false"])
    spec, path, mics, air, opt, _ = gcfg.build(cfg)
    res = simulate(spec, path, mics, duration, air, opt, progress=lambda *a: None)
    np.savez(fn + ".tmp.npz", p=res.p[0].astype(np.float32), fs=res.fs,
             slant_m=float(np.median(res.truth["range_m"][0])), bpf_hz=float(np.mean(res.truth["bpf_hz"])),
             mass=spec.mass)
    os.replace(fn + ".tmp.npz", fn)
    print(f"  generated {os.path.basename(fn)}", flush=True)
    return fn


# ---------------------------------------------------------------- levels
def a_weight_db(x, fs):
    """LAeq (dB re 20 uPa) of x in Pa."""
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / fs)
    f2 = f ** 2
    ra = (12194 ** 2 * f2 ** 2) / ((f2 + 20.6 ** 2) * np.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2)) * (f2 + 12194 ** 2) + 1e-30)
    w = ra * 10 ** (2.0 / 20)                                   # 0 dB at 1 kHz
    p2 = 2 * np.sum(np.abs(X * w) ** 2) / len(x) ** 2
    return 10 * np.log10(p2 / 4e-10 + 1e-30)


def background(n, fs, laeq, seed):
    """Ambient (scaled to laeq dBA) + capsule floor, Pa, one channel."""
    from da_gen_env import EnvSpec, capsule_floor_db, environment, layer_floor
    env = EnvSpec(layers=("pink", "wind"), weights=(0.8, 0.2), level_db=50.0, floor_mic="none",
                  infra_db=-15.0, seed=seed)
    amb, _ = environment(np.zeros((1, n)), fs, env)
    amb = amb[0] * 10 ** ((laeq - a_weight_db(amb[0], fs)) / 20)
    floor_db, _ = capsule_floor_db("uma8")
    floor = layer_floor(np.random.default_rng(seed + 1000), n, fs, 1, floor_db)[0]
    return amb + floor


# ---------------------------------------------------------------- detector side (WAV only)
def detector_probs(wav, det, ex):
    from da_det_audio import load
    x, _ = load(wav)
    V, t, _ = ex.windows(x)
    return det["model"].predict_proba(V)[:, 1]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--drones", default="mini,mavic,fpv,h520e,m300")
    ap.add_argument("--distances", default="0,25,50,75,100,150,200", help="horizontal distances (m)")
    ap.add_argument("--heights", default="30,60,120", help="drone heights (m)")
    ap.add_argument("--levels", default="35,45,55", help="background LAeq (dBA)")
    ap.add_argument("--duration", type=float, default=6.0, help="s per scene (11 detector windows)")
    ap.add_argument("--noise-seeds", type=int, default=2, help="background realisations per scene")
    ap.add_argument("--seed", type=int, default=1, help="generator seed")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--cache", default=os.path.join(ROOT, "dataset", "synth", "det_range"))
    ap.add_argument("--models", default=os.path.join(ROOT, "models"))
    ap.add_argument("--fig", default=os.path.join(HERE, "gen_fig"))
    ap.add_argument("--tag", default="det_range", help="output file name")
    a = ap.parse_args()

    drones = a.drones.split(",")
    dists = [float(v) for v in a.distances.split(",")]
    heights = [float(v) for v in a.heights.split(",")]
    levels = [float(v) for v in a.levels.split(",")]
    os.makedirs(a.cache, exist_ok=True)

    # 1. generator: drone signals (cached)
    jobs = [(d, x, h, a.duration, a.seed, a.cache) for d in drones for h in heights for x in dists]
    print(f"[range] {len(jobs)} scenes ({sum(not os.path.exists(os.path.join(a.cache, scene_key(*j[:5]) + '.npz')) for j in jobs)} to generate)")
    if a.workers > 1:
        with Pool(a.workers) as pool:
            files = pool.map(make_scene, jobs, chunksize=1)
    else:
        files = [make_scene(j) for j in jobs]

    # 2. mix + detector on the WAV only, 3. score with the truth
    import joblib
    import soundfile as sf
    from da_det_features import FeatureConfig, FeatureExtractor
    from da_gen_env import band_power
    det = joblib.load(os.path.join(a.models, "detector_rf.joblib"))
    ex = FeatureExtractor(FeatureConfig(**det["feature_config"]))
    th = det["stage2_threshold"]
    tmp = tempfile.mkdtemp()
    wav = os.path.join(tmp, "scene.wav")
    rows, fa = [], {}
    for lev in levels:
        hits = []
        for s in range(a.noise_seeds):
            z = np.load(files[0])
            bg = background(len(z["p"]), int(z["fs"]), lev, 100 + s)
            sf.write(wav, bg.astype(np.float32), int(z["fs"]), subtype="FLOAT")
            hits.append(detector_probs(wav, det, ex) > th)
        fa[lev] = float(np.concatenate(hits).mean())
        print(f"[range] background {lev:.0f} dBA alone: {fa[lev] * 100:.1f} % of windows flagged")
    for (d, x, h, *_), fn in zip(jobs, files):
        z = np.load(fn)
        p, fs = z["p"].astype(np.float64), int(z["fs"])
        la_drone = a_weight_db(p, fs)
        for lev in levels:
            probs = []
            for s in range(a.noise_seeds):
                bg = background(len(p), fs, lev, 100 + s)
                sf.write(wav, (p + bg).astype(np.float32), fs, subtype="FLOAT")
                probs.append(detector_probs(wav, det, ex))
            pr = np.concatenate(probs)
            rows.append({"drone": d, "distance_m": x, "height_m": h, "slant_m": float(z["slant_m"]),
                         "background_dba": lev, "drone_dba": la_drone,
                         "snr_band_db": 10 * np.log10(band_power(p, fs) / band_power(bg, fs)),
                         "pd": float((pr > th).mean()), "p_median": float(np.median(pr)),
                         "bpf_hz": float(z["bpf_hz"]), "mass_kg": float(z["mass"])})
            r = rows[-1]
            print(f"  {d:6s} h {h:4.0f} d {x:4.0f}  slant {r['slant_m']:5.0f} m  {lev:.0f} dBA  drone {la_drone:5.1f} dBA"
                  f"  SNR {r['snr_band_db']:6.1f} dB  Pd {r['pd']:.2f}")

    # detection range: largest slant range with Pd >= 0.5 before Pd first drops below 0.5
    def det_range(rr):
        rr = sorted(rr, key=lambda r: r["slant_m"])
        best = None
        for r in rr:
            if r["pd"] < 0.5:
                break
            best = r["slant_m"]
        return best

    summary = {}
    print("\nDetection range (slant m with Pd >= 0.5; '<' = not detected at the nearest point)")
    print("drone  height " + "".join(f"{lev:>9.0f} dBA" for lev in levels))
    for d in drones:
        for h in heights:
            cells = []
            for lev in levels:
                rr = [r for r in rows if r["drone"] == d and r["height_m"] == h and r["background_dba"] == lev]
                v = det_range(rr)
                summary[f"{d}|{h:g}|{lev:g}"] = v
                nearest = min(r["slant_m"] for r in rr)
                cells.append(f"{v:>13.0f}" if v else f"{'<' + format(nearest, '.0f'):>13s}")
            print(f"{d:6s} {h:5.0f}  " + "".join(cells))

    os.makedirs(a.fig, exist_ok=True)
    out = {"note": __doc__.split("\n")[1], "threshold": th, "false_alarm_rate": {str(k): v for k, v in fa.items()},
           "duration_s": a.duration, "noise_seeds": a.noise_seeds, "detection_range_m": summary, "rows": rows}
    with open(os.path.join(a.fig, a.tag + ".json"), "w") as f:
        json.dump(out, f, indent=1)
    plot(rows, drones, heights, levels, fa, os.path.join(a.fig, a.tag + ".png"))
    print(f"[range] Wrote {os.path.join(a.fig, a.tag)}.json / .png")


def plot(rows, drones, heights, levels, fa, fn):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = ["#2a6fdb", "#e07a1f", "#2e9e5b", "#c63d5d", "#7a4fc9", "#6b6b6b"]
    marks = {h: m for h, m in zip(heights, ["o", "s", "^", "D", "v"])}
    fig, axs = plt.subplots(1, len(levels), figsize=(4.2 * len(levels), 3.8), sharey=True, squeeze=False)
    for ax, lev in zip(axs[0], levels):
        for c, d in zip(colors, drones):
            for h in heights:
                rr = sorted([r for r in rows if r["drone"] == d and r["height_m"] == h and r["background_dba"] == lev],
                            key=lambda r: r["slant_m"])
                ax.plot([r["slant_m"] for r in rr], [r["pd"] for r in rr], marker=marks[h], ms=4, lw=1, color=c,
                        alpha=0.9, label=d if h == heights[0] else None)
        ax.axhline(0.5, color="0.6", lw=0.7, ls="--")
        ax.set_xlabel("slant range (m)")
        ax.set_title(f"{lev:.0f} dBA background (false alarms {fa[lev] * 100:.1f} %)", fontsize=9)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axs[0][0].set_ylabel("share of 1 s windows detected")
    axs[0][0].legend(frameon=False, fontsize=8, title="drone", title_fontsize=8)
    hl = [plt.Line2D([], [], color="0.3", marker=marks[h], lw=0, label=f"{h:.0f} m high") for h in heights]
    axs[0][-1].legend(handles=hl, frameon=False, fontsize=8, loc="upper right")
    fig.suptitle("Current detector (centre mic, random forest) vs range: hovering drones, synthetic background",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(fn, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
