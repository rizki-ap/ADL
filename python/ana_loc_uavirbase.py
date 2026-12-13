r"""
ana_loc_uavirbase.py - the locator's direction finding on UaVirBASE (real, labelled).

For every drone recording in dataset/uavirbase (uavirbase_<time>.wav + .json):
SRP-PHAT (da_det_array, array device/mics/uavirbase.json) on 1 s blocks, compared with
the label. The mics are shotguns pointing outward: by default each mic pair is weighted
by both mics' pattern toward the candidate direction (--no-directivity to switch off). Labels are read as: horizontal distance d and height h (m) of the drone,
compass bearing b of the drone from the array centre. In the array frame (x east,
y north, origin at the lower ring, 1.49 m above ground):
    azimuth = 90 - b,  elevation = atan((h - 1.49) / d)

Reports per recording: median azimuth/elevation estimate and error, share of blocks
within 10 / 20 deg; overall: median and 90 % errors, and the SIGNED errors per bearing,
which separate a constant offset (array or label orientation) from a direction-
dependent one (mic directivity, reflections).

Usage (from D:\GitHub\ADL):
    python python\ana_loc_uavirbase.py                     # all 128 drone files (~20 min)
    python python\ana_loc_uavirbase.py --rotation Front    # one heading per position (32 files)
Writes python/loc_fig/uavirbase.csv, uavirbase.json, uavirbase.png.
"""
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np
from scipy.signal import resample_poly

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from da_det_array import load_array, srp_phat  # noqa: E402
from da_det_audio import read_wav  # noqa: E402

FS = 16000
Z0 = 1.49


def truth(lbl):
    d = lbl["drone"]
    dist, h, b = float(d["distance"]), float(d["height"]), float(d["azimuth"])
    return (90.0 - b) % 360.0, float(np.degrees(np.arctan2(h - Z0, dist))), b, dist, h


def ang(a):
    return (a + 180.0) % 360.0 - 180.0


def gc(az1, el1, az2, el2):
    u = lambda a, e: np.array([np.cos(np.radians(e)) * np.cos(np.radians(a)),
                               np.cos(np.radians(e)) * np.sin(np.radians(a)), np.sin(np.radians(e))])
    return float(np.degrees(np.arccos(np.clip(u(az1, el1) @ u(az2, el2), -1, 1))))


def run_file(wav, lbl, arr, band, el_range, fs=FS, cache=None, directivity=True):
    if cache is not None and (wav, fs) in cache:
        m = cache[(wav, fs)]
    else:
        xs, sr, _ = read_wav(wav)
        m = arr.mic_signals(xs)
        g = np.gcd(int(sr), fs)
        m = resample_poly(m, fs // g, sr // g, axis=1)
        if cache is not None:
            cache[(wav, fs)] = m
    m = m - m.mean(1, keepdims=True)
    az_t, el_t, b, dist, h = truth(lbl)
    est = []
    for s in range(0, m.shape[1] - fs + 1, fs):
        a, e, *_ = srp_phat(m[:, s:s + fs], arr, fs, band=band, az_step=1.0, el_step=1.0, el_range=el_range,
                              directivity=directivity)
        est.append((a, e))
    est = np.array(est)
    da = ang(est[:, 0] - az_t)
    de = est[:, 1] - el_t
    g_ = np.array([gc(a, e, az_t, el_t) for a, e in est])
    az_med = float(np.degrees(np.angle(np.exp(1j * np.radians(est[:, 0])).mean())) % 360)
    return {"file": os.path.basename(wav), "bearing": b, "distance": dist, "height": h,
            "rotation": lbl["drone"]["rotation"], "az_true": az_t, "el_true": el_t,
            "az_est": az_med, "el_est": float(np.median(est[:, 1])),
            "az_err_signed": float(np.median(da)), "el_err_signed": float(np.median(de)),
            "gc_err_med": float(np.median(g_)), "within10": float(np.mean(g_ < 10)), "within20": float(np.mean(g_ < 20)),
            "n_blocks": int(len(est))}


def summary(rows):
    g = np.array([r["gc_err_med"] for r in rows])
    out = {"n_files": len(rows), "gc_err_median": float(np.median(g)), "gc_err_p90": float(np.percentile(g, 90)),
           "az_err_signed_median": float(np.median([r["az_err_signed"] for r in rows])),
           "el_err_signed_median": float(np.median([r["el_err_signed"] for r in rows])),
           "blocks_within10": float(np.mean([r["within10"] for r in rows])),
           "blocks_within20": float(np.mean([r["within20"] for r in rows])), "by_bearing": {}, "by_geometry": {}}
    for b in sorted({r["bearing"] for r in rows}):
        rr = [r for r in rows if r["bearing"] == b]
        out["by_bearing"][str(int(b))] = {"az_err_signed": float(np.median([r["az_err_signed"] for r in rr])),
                                          "el_err_signed": float(np.median([r["el_err_signed"] for r in rr])),
                                          "gc_err": float(np.median([r["gc_err_med"] for r in rr]))}
    for d, h in sorted({(r["distance"], r["height"]) for r in rows}):
        rr = [r for r in rows if r["distance"] == d and r["height"] == h]
        out["by_geometry"][f"d{int(d)}_h{int(h)}"] = {
            "el_true": rr[0]["el_true"], "el_est": float(np.median([r["el_est"] for r in rr])),
            "az_err_signed": float(np.median([r["az_err_signed"] for r in rr])),
            "gc_err": float(np.median([r["gc_err_med"] for r in rr]))}
    return out


def main():
    ap = argparse.ArgumentParser(description="SRP-PHAT direction finding on UaVirBASE vs labels")
    ap.add_argument("--root", default=os.path.join(ROOT, "dataset", "uavirbase"))
    ap.add_argument("--rotation", help="only this drone heading (Front, Back, Left, Right)")
    ap.add_argument("--band", default="300,3000", help="Hz")
    ap.add_argument("--el-min", type=float, default=0.0, help="deg; below 0 lets the ground image compete (worse)")
    ap.add_argument("--no-directivity", action="store_true", help="ignore the mics' pointing directions (equal weights)")
    ap.add_argument("--out", default=os.path.join(HERE, "loc_fig"))
    a = ap.parse_args()
    arr = load_array("uavirbase")
    band = tuple(float(v) for v in a.band.split(","))
    rows = []
    for js in sorted(glob.glob(os.path.join(a.root, "uavirbase_*.json"))):
        lbl = json.load(open(js))
        if lbl["drone"]["sound_source"] != "Drone":
            continue
        if a.rotation and lbl["drone"]["rotation"] != a.rotation:
            continue
        wav = js[:-5] + ".wav"
        if not os.path.exists(wav):
            continue
        r = run_file(wav, lbl, arr, band, (a.el_min, 90.0), directivity=not a.no_directivity)
        rows.append(r)
        print(f"{r['file']}: bearing {r['bearing']:5.0f} d {r['distance']:.0f} h {r['height']:.0f} {r['rotation']:5s}  "
              f"az {r['az_est']:6.1f} (true {r['az_true']:5.1f})  el {r['el_est']:5.1f} (true {r['el_true']:4.1f})  "
              f"err {r['gc_err_med']:5.1f} deg  within 20: {100 * r['within20']:.0f} %", flush=True)
    if not rows:
        sys.exit("no labelled drone recordings found")
    s = summary(rows)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "uavirbase.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    json.dump({"band_hz": band, "el_min": a.el_min, "directivity": not a.no_directivity, "summary": s}, open(os.path.join(a.out, "uavirbase.json"), "w"), indent=1)
    print(f"\n{s['n_files']} files: direction error median {s['gc_err_median']:.1f} deg, 90 % {s['gc_err_p90']:.1f} deg; "
          f"signed azimuth {s['az_err_signed_median']:+.1f}, elevation {s['el_err_signed_median']:+.1f} deg; "
          f"blocks within 10 deg {100 * s['blocks_within10']:.0f} %, within 20 deg {100 * s['blocks_within20']:.0f} %")
    print("by bearing (signed az / el error, deg):",
          "  ".join(f"{b}: {v['az_err_signed']:+.0f}/{v['el_err_signed']:+.0f}" for b, v in s["by_bearing"].items()))
    print("by geometry (true el -> estimated el):",
          "  ".join(f"{k}: {v['el_true']:.0f}->{v['el_est']:.0f}" for k, v in s["by_geometry"].items()))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    for d, h, mk in ((10, 10, "o"), (10, 20, "s"), (20, 10, "^"), (20, 20, "D")):
        rr = [r for r in rows if r["distance"] == d and r["height"] == h]
        ax[0].scatter([r["az_true"] for r in rr], [r["az_est"] for r in rr], marker=mk, s=18, label=f"d {d} h {h}")
        ax[1].scatter([r["el_true"] for r in rr], [r["el_est"] for r in rr], marker=mk, s=18)
    ax[0].plot([0, 360], [0, 360], "k:", lw=0.8)
    ax[1].plot([0, 70], [0, 70], "k:", lw=0.8)
    ax[0].set_xlabel("true azimuth (deg, array frame)")
    ax[0].set_ylabel("estimated")
    ax[1].set_xlabel("true elevation (deg)")
    ax[1].set_ylabel("estimated")
    ax[0].legend(fontsize=7)
    fig.suptitle(f"UaVirBASE: SRP-PHAT {band[0]:.0f}-{band[1]:.0f} Hz, median error {s['gc_err_median']:.1f} deg")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "uavirbase.png"), dpi=120)


if __name__ == "__main__":
    main()
