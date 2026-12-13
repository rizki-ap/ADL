r"""
da_det_locate.py - drone direction finding with the target array (default UMA-8).

For every detector window (1 s, 0.5 s hop):
  1. detection on the array's detector mic (da_det_detect models): p(drone)
  2. SRP-PHAT map over azimuth x elevation (da_det_array.srp_phat), normalised
  3. optional (--bg): background map = running mean of the maps in windows the detector
     calls drone-free, subtracted in drone windows, against steady directional noise
     (a road, a generator). Off by default: on generated passes it made things worse,
     because the "drone-free" windows still hold the faint, not-yet-detected drone, so
     the drone's own direction gets subtracted (ana_loc_on_synth.py)
  4. peak -> direction; peak contrast -> confidence
  5. tracking: drone windows only; the direction is smoothed on the unit sphere with a
     gate (a jump larger than --gate degrees needs two windows in a row to be accepted);
     the track ends after --max-gap seconds without detection

Reads WAV files only (plus device files and its own models): never generator parameters.
Truth for checking can be given as CSV (t_rec_s, azimuth_array_deg, elevation_deg), e.g.
from util_align_flightlog.py.

Usage (from D:\GitHub\ADL):
    python python\da_det_locate.py rec.wav
    python python\da_det_locate.py rec.wav --truth rec_truth.csv
Writes <wav>_loc.csv.
"""
import argparse
import csv
import os
import sys

import numpy as np
from scipy.signal import resample_poly

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from da_det_array import DEFAULT_ARRAY, load_array, srp_phat  # noqa: E402
from da_det_audio import read_wav  # noqa: E402

FS = 16000


def unit(az, el):
    a, e = np.deg2rad(az), np.deg2rad(el)
    return np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])


def angles(u):
    u = u / np.linalg.norm(u)
    return float(np.rad2deg(np.arctan2(u[1], u[0])) % 360), float(np.rad2deg(np.arcsin(np.clip(u[2], -1, 1))))


def ang_dist(u, v):
    return float(np.rad2deg(np.arccos(np.clip(np.dot(u, v) / np.linalg.norm(u) / np.linalg.norm(v), -1, 1))))


def locate(mics, arr, t_win, p_win, threshold, win_s=1.0, band=(500.0, 3900.0), bg_alpha=0.1,
           gate=30.0, smooth=0.5, max_gap=3.0, az_step=2.0, el_step=3.0, use_bg=False):
    """mics: (n_mics, n) at FS. t_win, p_win: detector window starts and p(drone).
    Returns a list of dict rows per window."""
    nb = int(win_s * FS)
    bg = None
    track, last_t, pending = None, -1e9, None
    rows = []
    for t, p in zip(t_win, p_win):
        i0 = int(round(t * FS))
        blk = mics[:, i0:i0 + nb]
        if blk.shape[1] < nb:
            break
        _, _, P, azg, elg = srp_phat(blk, arr, FS, band=band, az_step=az_step, el_step=el_step)
        Pn = (P - P.mean()) / (P.std() + 1e-12)
        det = p > threshold
        if not det:
            bg = Pn if bg is None else (1 - bg_alpha) * bg + bg_alpha * Pn
            rows.append({"t": t, "p": p, "drone": 0})
            if track is not None and t - last_t > max_gap:
                track = None
            continue
        Q = Pn - bg if (use_bg and bg is not None) else Pn
        i, j = np.unravel_index(np.argmax(Q), Q.shape)
        az, el = float(azg[i]), float(elg[j])
        conf = float((Q.max() - np.median(Q)) / (Q.std() + 1e-12))
        u = unit(az, el)
        if track is None or t - last_t > max_gap:
            track, pending = u, None
        elif ang_dist(u, track) > gate:
            # a big jump needs confirmation by the next window
            if pending is not None and ang_dist(u, pending) < gate:
                track, pending = u, None
            else:
                pending = u
        else:
            track = smooth * track + (1 - smooth) * u
            track /= np.linalg.norm(track)
            pending = None
        last_t = t
        ta, te = angles(track)
        rows.append({"t": t, "p": p, "drone": 1, "az": az, "el": el, "conf": conf, "az_track": ta, "el_track": te})
    return rows


def load_mics(path, arr):
    xs, sr, _ = read_wav(path)
    m = arr.mic_signals(xs)
    if sr != FS:
        g = np.gcd(int(sr), FS)
        m = resample_poly(m, FS // g, sr // g, axis=1)
    return m - m.mean(1, keepdims=True)


def read_truth(path):
    r = list(csv.DictReader(open(path)))
    return (np.array([float(x["t_rec_s"]) for x in r]), np.array([float(x["azimuth_array_deg"]) for x in r]),
            np.array([float(x["elevation_deg"]) for x in r]))


def errors(rows, truth, win_s=1.0):
    tt, ta, te = truth
    out = []
    for r in rows:
        if not r.get("drone"):
            continue
        tc = r["t"] + win_s / 2
        if tc < tt[0] or tc > tt[-1]:
            continue
        a_t = float(np.rad2deg(np.angle(np.interp(tc, tt, np.exp(1j * np.deg2rad(ta))))) % 360)
        e_t = float(np.interp(tc, tt, te))
        da = abs((r["az_track"] - a_t + 180) % 360 - 180)
        out.append((tc, da, abs(r["el_track"] - e_t), ang_dist(unit(r["az_track"], r["el_track"]), unit(a_t, e_t))))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser(description="Drone direction finding with the target microphone array")
    ap.add_argument("wav")
    ap.add_argument("--array", default=DEFAULT_ARRAY)
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "detector_rf.joblib"))
    ap.add_argument("--threshold", type=float, help="p(drone) threshold (default: the model's)")
    ap.add_argument("--band", default="500,3900", help="Hz")
    ap.add_argument("--gate", type=float, default=30.0, help="deg")
    ap.add_argument("--truth", help="CSV with t_rec_s, azimuth_array_deg, elevation_deg")
    ap.add_argument("--bg", action="store_true", help="subtract the drone-free background map (steady noise sources)")
    a = ap.parse_args()

    import joblib
    from da_det_features import FeatureConfig, FeatureExtractor
    arr = load_array(a.array)
    det = joblib.load(a.model)
    ex = FeatureExtractor(FeatureConfig(**det["feature_config"]))
    th = a.threshold if a.threshold is not None else det["stage2_threshold"]
    m = load_mics(a.wav, arr)
    k = arr.channels.index(arr.detector_channel)
    V, t, _ = ex.windows(m[k].astype(np.float32))
    p = det["model"].predict_proba(V)[:, 1]
    lo, hi = (float(v) for v in a.band.split(","))
    rows = locate(m, arr, t, p, th, ex.cfg.win_s, (lo, hi), gate=a.gate, use_bg=a.bg)
    dst = os.path.splitext(a.wav)[0] + "_loc.csv"
    keys = ["t", "p", "drone", "az", "el", "conf", "az_track", "el_track"]
    with open(dst, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        for r in rows:
            w.writerow({k_: (round(r[k_], 3) if isinstance(r.get(k_), float) else r.get(k_, "")) for k_ in keys})
    for r in rows:
        s = f"  t {r['t']:6.1f} s  p {r['p']:.2f}"
        if r["drone"]:
            s += f"  DRONE  az {r['az_track']:6.1f}  el {r['el_track']:5.1f}  (raw {r['az']:6.1f}/{r['el']:4.1f}, conf {r['conf']:.1f})"
        print(s)
    print(f"Wrote {dst}")
    if a.truth:
        e = errors(rows, read_truth(a.truth), ex.cfg.win_s)
        if len(e):
            print(f"vs truth ({len(e)} drone windows): azimuth error median {np.median(e[:, 1]):.1f} deg, "
                  f"90 % {np.percentile(e[:, 1], 90):.1f} deg; elevation median {np.median(e[:, 2]):.1f} deg; "
                  f"angle median {np.median(e[:, 3]):.1f} deg")


if __name__ == "__main__":
    main()
