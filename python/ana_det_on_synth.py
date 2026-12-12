r"""
ana_det_on_synth.py - how far away does the detector hear a generated drone?

Analysis script: it may use both pipelines. The generator writes WAV + JSON
files (stages 1 and 2, called through their command-line entry points); the
detector reads ONLY the WAV, exactly as da_det_detect.py does; this script then
scores the detector's output against the generator's JSON ground truth.

Scene: each drone preset flies a straight line at --height and --speed, passing
the microphone at horizontal distances --distances. Background noise is
synthetic (pink + wind + microphone floor, a fixed --noise-db dB SPL in
50-4000 Hz), so that the SNR follows from the physics (distance, absorption)
and no noise file used to train the detector is reused.

Output: python\gen_fig\det_vs_distance.png and a table: share of windows
around the closest approach (+-2 s) with p(drone) above the detector's threshold.

Usage (from D:\GitHub\ADL):
    python python\ana_det_on_synth.py [--drones mini,mavic,fpv,h520e,m300] [--distances 0,25,50,100,200]
"""
import argparse
import json
import os
import sys
import tempfile

import joblib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import da_gen_add_noise  # noqa: E402
import da_gen_clean_signal  # noqa: E402
from da_det_audio import load  # noqa: E402
from da_det_features import FeatureConfig, FeatureExtractor  # noqa: E402


def detector_on_wav(wav, model, ex):
    """The detector's view: only the audio file."""
    x, _ = load(wav)
    V, t, _ = ex.windows(x)
    return model.predict_proba(V)[:, 1], t


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--drones", default="mini,mavic,fpv,h520e,m300")
    ap.add_argument("--distances", default="0,25,50,100,200", help="horizontal miss distances (m)")
    ap.add_argument("--height", type=float, default=30.0)
    ap.add_argument("--speed", type=float, default=10.0)
    ap.add_argument("--duration", type=float, default=12.0)
    ap.add_argument("--noise-db", type=float, default=45.0, help="background, dB SPL in 50-4000 Hz")
    ap.add_argument("--models", default=os.path.join(ROOT, "models"))
    ap.add_argument("--fig", default=os.path.join(HERE, "gen_fig"))
    ap.add_argument("--keep", default=None, help="folder to keep the generated files (default: temporary)")
    a = ap.parse_args()
    det = joblib.load(os.path.join(a.models, "detector_rf.joblib"))
    model, th = det["model"], det["stage2_threshold"]
    ex = FeatureExtractor(FeatureConfig(**det["feature_config"]))
    drones = a.drones.split(",")
    dists = [float(v) for v in a.distances.split(",")]
    work = a.keep or tempfile.mkdtemp()
    os.makedirs(work, exist_ok=True)
    rows = []
    for d in drones:
        for dist in dists:
            name = os.path.join(work, f"{d}_d{int(dist)}")
            da_gen_clean_signal.main(["--drone", d, "--path", "flyover", "--height", str(a.height), "--speed",
                                      str(a.speed), "--offset", str(dist), "--duration", str(a.duration),
                                      "--seed", "3", "-o", name])
            da_gen_add_noise.main([name + "_clean.wav", "--layers", "pink,wind", "--weights", "0.8,0.2",
                                   "--level-db", str(a.noise_db), "--floor-db", "25", "--seed", "4"])
            for stage in ("clean", "noisy"):
                p, t = detector_on_wav(f"{name}_{stage}.wav", model, ex)
                with open(f"{name}_{stage}.json") as f:           # ground truth: only after detection
                    truth = json.load(f)
                tc = truth["truth"]["closest_approach_t_s"][0] - truth["t0_s"]
                m = np.abs(t + 0.5 - tc) <= 2.0                   # windows centred within +-2 s of the closest approach
                rows.append({"drone": d, "distance": dist, "stage": stage,
                             "closest_m": truth["truth"]["closest_range_m"][0],
                             "snr_db": truth.get("noise", {}).get("snr_db"),
                             "detected": float((p[m] > th).mean()) if m.any() else float("nan"),
                             "p_max": float(p[m].max()) if m.any() else float("nan")})
                r = rows[-1]
                print(f"  {d:6s} {dist:5.0f} m  {stage:5s}  closest {r['closest_m']:6.1f} m  "
                      f"SNR {r['snr_db'] if r['snr_db'] is not None else float('nan'):6.1f} dB  "
                      f"detected {r['detected']:.2f}  max p {r['p_max']:.2f}")
    with open(os.path.join(work, "det_vs_distance.json"), "w") as f:
        json.dump(rows, f, indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(a.fig, exist_ok=True)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, stage in zip(axs, ("clean", "noisy")):
        for d in drones:
            rr = [r for r in rows if r["drone"] == d and r["stage"] == stage]
            ax.plot([r["closest_m"] for r in rr], [r["detected"] for r in rr], "o-", ms=4, label=d)
        ax.set_xscale("log")
        ax.set_xlabel("closest distance (m)")
        ax.set_title(f"{stage}: " + ("no background" if stage == "clean" else f"{a.noise_db:.0f} dB SPL background"),
                     fontsize=9)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].set_ylabel("windows detected near closest approach")
    axs[1].legend(frameon=False, fontsize=8)
    fig.suptitle(f"Detector on generated flyovers ({a.height:.0f} m height, {a.speed:.0f} m/s)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(a.fig, "det_vs_distance.png"), dpi=130)
    print(f"Wrote {os.path.join(a.fig, 'det_vs_distance.png')}")


if __name__ == "__main__":
    main()
