r"""
ana_det_ddl.py - both detectors on REAL drones at 10-250 m: DDL (Phantom 4 Pro rural, Mini 2 suburban).

Analysis script. The detectors read the joined DDL recordings (util_ddl_index.py --join, channel 1
of 8, 16 kHz); the clip labels (range, drone) are joined afterwards from ddl_index.csv.
  random forest   1 s windows, its own threshold (models/detector_rf.joblib)
  narrowband      stage 1 only (da_det_narrowband.py): track score on the last 5 s and the tracked f0.
                  Reported: score percentiles per range bin, and how often the track sits on the
                  drone's blade-pass frequency (Phantom 4 Pro ~176 Hz, i.e. the drone and not a
                  background tone). Stage 2 (drone / not drone, da_det_nb_train.py) is not applied.
DDL has no drone-free recordings, so false alarms cannot be measured here (see da_det_nb_train.py).

Outputs: python/gen_fig/ddl_detect.json / .png
Usage (from D:\GitHub\ADL):  python python\ana_det_ddl.py [--joined dataset\DDL-surrey\derived\joined]
"""
import argparse
import collections
import csv
import glob
import json
import os
import re
import sys

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from da_det_narrowband import NarrowbandDetector  # noqa: E402

BPF = {"PRO4": 176.0, "MINI": None}       # Mini 2: no stable tone found in DDL (suburban background)
BINS = [0, 15, 30, 45, 60, 80, 100, 130, 160, 210, 260]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    d = os.path.join(ROOT, "dataset", "DDL-surrey", "derived")
    ap.add_argument("--joined", default=os.path.join(d, "joined"))
    ap.add_argument("--index", default=os.path.join(d, "ddl_index.csv"))
    ap.add_argument("--models", default=os.path.join(ROOT, "models"))
    ap.add_argument("--fig", default=os.path.join(HERE, "gen_fig"))
    a = ap.parse_args()
    import joblib
    from da_det_features import FeatureConfig, FeatureExtractor
    lab = collections.defaultdict(dict)
    with open(a.index, newline="") as fh:
        for r in csv.DictReader(fh):
            lab[r["folder"]][int(r["seq"])] = (float(r["range_m"]), r["drone"])
    nb = NarrowbandDetector()
    det = joblib.load(os.path.join(a.models, "detector_rf.joblib"))
    ex = FeatureExtractor(FeatureConfig(**det["feature_config"]))
    th = det["stage2_threshold"]
    rows = []
    for fn in sorted(glob.glob(os.path.join(a.joined, "ddl_*_run*_seq*.wav"))):
        m = re.search(r"ddl_(.+?)_run\d+_seq(\d+)\.wav", os.path.basename(fn))
        ses, s0 = m.group(1), int(m.group(2))
        L = lab.get(ses)
        if not L:
            continue
        x, fs = sf.read(fn, dtype="float32", always_2d=True)
        x = x[:, 0].astype(float)
        drone = next(iter(L.values()))[1]

        def rng(t0, t1):
            v = [L[s][0] for s in range(s0 + int(t0 * 10), s0 + int(t1 * 10)) if s in L]
            return float(np.median(v)) if v else float("nan")
        t, s, f0 = nb.scores(x)
        rows += [{"det": "nb", "session": ses, "drone": drone, "range_m": rng(ti - nb.cfg.T, ti), "score": float(si),
                  "f0": float(fi)} for ti, si, fi in zip(t, s, f0)]
        V, tw, _ = ex.windows(x)
        p = det["model"].predict_proba(V)[:, 1] if len(V) else []
        rows += [{"det": "rf", "session": ses, "drone": drone, "range_m": rng(ti, ti + 1), "score": float(pi)}
                 for ti, pi in zip(tw, p)]
        print(f"[ddl] {ses} {drone} {len(x) / fs:.0f} s", flush=True)

    summary = {}
    for drone in ("PRO4", "MINI"):
        summary[drone] = {}
        print(f"\n{drone}: range m   random forest   narrowband score p10/p50/p90   track on the BPF")
        for lo, hi in zip(BINS[:-1], BINS[1:]):
            rf = np.array([r["score"] for r in rows if r["det"] == "rf" and r["drone"] == drone and lo <= r["range_m"] < hi])
            sel = [r for r in rows if r["det"] == "nb" and r["drone"] == drone and lo <= r["range_m"] < hi]
            if len(sel) < 5:
                continue
            sc = np.array([r["score"] for r in sel])
            f0 = np.array([r["f0"] for r in sel])
            on = float(np.mean(np.abs(np.log(f0 / BPF[drone])) < 0.06)) if BPF[drone] else None
            summary[drone][f"{lo}-{hi}"] = {"rf_detected": float(np.mean(rf > th)) if len(rf) else None,
                                            "nb_score_p10_p50_p90": np.percentile(sc, [10, 50, 90]).tolist(),
                                            "nb_on_bpf": on, "n": len(sel)}
            v = summary[drone][f"{lo}-{hi}"]
            print(f"      {lo:3d}-{hi:<4d}   {(v['rf_detected'] or 0) * 100:5.1f} %        "
                  f"{v['nb_score_p10_p50_p90'][0]:5.1f} {v['nb_score_p10_p50_p90'][1]:5.1f} {v['nb_score_p10_p50_p90'][2]:5.1f}"
                  f"          {('%.0f %%' % (on * 100)) if on is not None else '.'}")
    os.makedirs(a.fig, exist_ok=True)
    with open(os.path.join(a.fig, "ddl_detect.json"), "w") as fo:
        json.dump({"rf_threshold": th, "summary": summary, "rows": rows}, fo)
    plot(summary, os.path.join(a.fig, "ddl_detect.png"))
    print(f"\nWrote {os.path.join(a.fig, 'ddl_detect')}.json / .png")


def plot(summary, fn):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for ax, drone, title in zip(axs, ("PRO4", "MINI"), ("Phantom 4 Pro (rural)", "Mini 2 (suburban)")):
        b = summary[drone]
        x = [np.sqrt(float(k.split("-")[0]) * float(k.split("-")[1])) if k.split("-")[0] != "0" else 10 for k in b]
        ax.plot(x, [v["rf_detected"] for v in b.values()], "o--", color="#e07a1f", label="random forest: share detected")
        if BPF[drone]:
            ax.plot(x, [v["nb_on_bpf"] for v in b.values()], "s-", color="#2a6fdb",
                    label="narrowband: share of tracks on the drone's BPF")
        ax2 = ax.twinx()
        ax2.plot(x, [v["nb_score_p10_p50_p90"][1] for v in b.values()], ":", color="0.4", label="narrowband score (median)")
        ax2.set_ylabel("narrowband score", color="0.4")
        ax.set_xscale("log")
        ax.set_ylim(-0.05, 1.05)
        ax.set_xlabel("horizontal range (m), drone at 30 m")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, fontsize=7, loc="lower left")
    fig.suptitle("Real drones (DDL): random forest vs narrowband tracking", fontsize=10)
    fig.tight_layout()
    fig.savefig(fn, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
