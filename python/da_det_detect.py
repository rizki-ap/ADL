r"""
da_det_detect.py - run the trained ADL detector (and optional drone-type classifier) on WAV files.

For every 1 s window (0.5 s hop) it prints the stage-1 harmonicity score, the
stage-2 drone probability and the decision, then lists the detected segments.

Usage (from D:\GitHub\ADL):
    python python\da_det_detect.py dataset\salford\wav\Ed_M3_10_F15_N_E_dw_ev1_M5.wav
    python python\da_det_detect.py "dataset\DADS\dev\DADS_0_02_*.wav" --max 5 --quiet
    python python\da_det_detect.py some.wav --plot figures      # save a picture: spectrogram + scores
    python python\da_det_detect.py some.wav --classify          # also guess the drone type (Salford classes)
"""

import argparse
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from da_det_audio import load  # noqa: E402
from da_det_features import FeatureConfig, FeatureExtractor  # noqa: E402

try:
    import joblib
except ImportError:
    sys.exit("Run:  python -m pip install -U numpy scipy scikit-learn joblib matplotlib")


def segments(t, on, win, max_gap=1.0):
    """Turn per-window decisions into time segments.

    Each detected window covers [t, t + win]. Spans that overlap, or are
    separated by at most `max_gap` seconds, are merged into one segment.
    """
    out = []
    for ti, o in zip(t, on):
        if not o:
            continue
        a, b = float(ti), float(ti) + win
        if out and a <= out[-1][1] + max_gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [tuple(s) for s in out]


def main():
    ap = argparse.ArgumentParser(description="Run the ADL drone detector on WAV files")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "detector_rf.joblib"))
    ap.add_argument("--classifier", default=os.path.join(ROOT, "models", "classifier_rf.joblib"))
    ap.add_argument("--classify", action="store_true", help="also estimate the drone type")
    ap.add_argument("--threshold", type=float, help="stage-2 probability threshold (default: saved one)")
    ap.add_argument("--channel", type=int, help="use only this channel (1 = first); default: the array's "
                    "detector mic for files in the array's layout, else the mix")
    ap.add_argument("--array", default="uma8", help="device/mics/<name>.json the recordings come from (default uma8)")
    ap.add_argument("--max", type=int, default=20)
    ap.add_argument("--max-gap", type=float, default=1.0,
                    help="merge detected segments closer than this (s, default 1)")
    ap.add_argument("--quiet", action="store_true", help="only print the summary per file")
    ap.add_argument("--plot", metavar="DIR", help="save a PNG per file into DIR")
    args = ap.parse_args()

    det = joblib.load(args.model)
    ex = FeatureExtractor(FeatureConfig(**det["feature_config"]))
    th = args.threshold if args.threshold is not None else det["stage2_threshold"]
    clf = joblib.load(args.classifier) if args.classify and os.path.exists(args.classifier) else None
    if args.classify and clf is None:
        print("No classifier model found; run da_det_train_classifier.py first.")

    files = sorted({p for pat in args.files for p in glob.glob(pat)})[: args.max]
    for path in files:
        x, fs = load(path, args.channel, array=args.array)
        V, t, _ = ex.windows(x)
        s1 = V[:, det["stage1_index"]]
        p = det["model"].predict_proba(V)[:, 1]
        on = p > th
        segs = segments(t, on, ex.cfg.win_s, args.max_gap)
        print(f"\n{os.path.basename(path)}  ({len(x) / fs:.1f} s, {len(t)} windows)  "
              f"drone in {on.mean() * 100:.0f} % of windows, max p = {p.max():.2f}")
        if not args.quiet:
            for ti, a, b, o in zip(t, s1, p, on):
                print(f"   {ti:7.1f} s  harmonicity {a:5.1f} dB   p(drone) {b:.2f}  {'DRONE' if o else ''}")
        for a, b in segs:
            print(f"   detected: {a:.1f} - {b:.1f} s")
        if clf is not None and on.any():
            probs = clf["model"].predict_proba(V[on]).mean(axis=0)
            order = np.argsort(probs)[::-1]
            print("   drone type (Salford classes): " + ", ".join(
                f"{clf['classes'][i]} {clf['class_names'][clf['classes'][i]]} {probs[i]:.2f}" for i in order))

        if args.plot:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True,
                                         gridspec_kw={"height_ratios": [2, 1]})
            a1.specgram(x, NFFT=2048, Fs=fs, noverlap=1536, cmap="magma")
            a1.set_ylim(0, 2000)
            a1.set_ylabel("frequency (Hz)")
            a1.set_title(os.path.basename(path), fontsize=10)
            tc = t + ex.cfg.win_s / 2
            a2.plot(tc, p, label="stage 2 p(drone)")
            a2.axhline(th, color="r", lw=0.8, ls="--", label=f"threshold {th:.2f}")
            a2.set_ylim(0, 1)
            a2.set_ylabel("p(drone)")
            a2.set_xlabel("time (s)")
            ax = a2.twinx()
            ax.plot(tc, s1, color="C2", lw=0.8, alpha=0.7)
            ax.set_ylabel("harmonicity (dB)", color="C2")
            a2.legend(loc="upper right", fontsize=8)
            fig.tight_layout()
            os.makedirs(args.plot, exist_ok=True)
            out = os.path.join(args.plot, os.path.splitext(os.path.basename(path))[0] + "_detect.png")
            fig.savefig(out, dpi=110)
            plt.close(fig)
            print(f"   saved {out}")


if __name__ == "__main__":
    main()
