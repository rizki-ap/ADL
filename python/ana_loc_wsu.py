r"""
ana_loc_wsu.py - the locator on the Western Sydney 24-mic recordings vs the drone's GPS log.

Per session (files in dataset/wsu/, prefix e.g. WSU_20241011_0349PM_f5_):
  <prefix>device_{1..4}_nosync.wav    4 Zoom F6 recorders x 6 channels, 48 kHz
  <prefix>alignment_params.json       skip_seconds, corrections_samples, start_index_csv, mic_array
  <prefix>Flight-Airdata.csv          drone GPS log (100 ms)

Assumptions (checked by the result, see dataset/wsu/readme.md):
  * channel order = device 1 ch 1-6, device 2 ch 1-6, ... = mic 1..24 of the authors'
    geometry (mics 1-18: 6 height rings x 3 legs at a_; mics 19-24: ring 2 at a2_);
  * device k is read from sample skip_seconds*48000 + corrections_samples[k];
  * recording time skip_seconds corresponds to flight-log row start_index_csv.
The array's position relative to the take-off point and its rotation are not in the
public files (the authors used a reference flight); they are fitted here (3 numbers:
east, north, rotation) from the blocks with a clear SRP peak, and reported next to the
authors' initial azimuth as a check. This makes the error slightly optimistic.

Usage (from D:\GitHub\ADL):
    python python\ana_loc_wsu.py --prefix WSU_20241011_0349PM_f5_
Writes python/loc_fig/wsu_<prefix>.json/.csv/.png.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from da_det_array import MicArray, srp_phat  # noqa: E402

FS_IN, FS = 48000, 16000


def positions(m):
    pos = [(m["r_"][i] * np.cos(np.radians(a)), m["r_"][i] * np.sin(np.radians(a)), m["h_"][i])
           for i in range(6) for a in m["a_"]]
    pos += [(m["r_"][2] * np.cos(np.radians(a)), m["r_"][2] * np.sin(np.radians(a)), m["h_"][2]) for a in m["a2_"]]
    return np.array(pos)


def find(folder, prefix, k):
    for name in (f"{prefix}device_{k}_nosync.wav", f"{prefix}device_{k}_nosync_part1.wav"):
        if os.path.exists(os.path.join(folder, name)):
            return os.path.join(folder, name)
    raise SystemExit(f"missing device {k} file for {prefix}")


def load_block(wavs, corr, t0, dur):
    out = []
    for f, c in zip(wavs, corr):
        x, _ = sf.read(f, start=int(t0 * FS_IN) + int(c), frames=int(dur * FS_IN))
        out.append(x.T)
    m = resample_poly(np.concatenate(out, 0), 1, FS_IN // FS, axis=1)
    return m - m.mean(1, keepdims=True)


def read_log(path):
    r = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    t = np.array([float(x["time(millisecond)"]) for x in r]) / 1000
    lat = np.array([float(x["latitude"]) for x in r])
    lon = np.array([float(x["longitude"]) for x in r])
    h = np.array([float(x["height_above_takeoff(feet)"]) for x in r]) * 0.3048
    e = (lon - lon[0]) * np.cos(np.radians(lat[0])) * 111320.0
    n = (lat - lat[0]) * 111320.0
    return t, np.stack([e, n, h], 1)


def unit(az, el):
    a, e = np.radians(az), np.radians(el)
    return np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], -1)


def dirs_from(D, E0, N0, psi, z0):
    v = D - np.array([E0, N0, z0])
    c, s = np.cos(np.radians(-psi)), np.sin(np.radians(-psi))
    va = np.stack([c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1], v[:, 2]], 1)
    return va / np.linalg.norm(va, axis=1, keepdims=True), np.linalg.norm(v, axis=1)


def fit_pose(D, U, mask, z0):
    """Array position (E0, N0) from take-off and rotation psi minimising the median angle."""
    def med(E0, N0, psi):
        v, _ = dirs_from(D[mask], E0, N0, psi, z0)
        return np.median(np.degrees(np.arccos(np.clip((v * U[mask]).sum(1), -1, 1))))
    best = min(((med(e, n, p), e, n, p) for e in np.arange(-80, 81, 4) for n in np.arange(-80, 81, 4)
                for p in np.arange(0, 360, 5)))
    _, e0, n0, p0 = best
    best = min(((med(e, n, p), e, n, p) for e in np.arange(e0 - 4, e0 + 4.1, 0.5)
                for n in np.arange(n0 - 4, n0 + 4.1, 0.5) for p in np.arange(p0 - 5, p0 + 5.1, 0.5)))
    return best[1], best[2], best[3]


def main():
    ap = argparse.ArgumentParser(description="Locator on Western Sydney 24-mic recordings vs GPS")
    ap.add_argument("--folder", default=os.path.join(ROOT, "dataset", "wsu"))
    ap.add_argument("--prefix", default="WSU_20241011_0349PM_f5_")
    ap.add_argument("--band", default="200,4000")
    ap.add_argument("--block", type=float, default=1.0)
    ap.add_argument("--fit-range", type=float, default=1e9,
                    help="m; only blocks nearer than this (horizontal) fit the array pose. Default: all blocks "
                         "with above-median SRP contrast (near-only fits are ambiguous while the drone climbs "
                         "above take-off)")
    ap.add_argument("--out", default=os.path.join(HERE, "loc_fig"))
    a = ap.parse_args()
    P = json.load(open(os.path.join(a.folder, a.prefix + "alignment_params.json")))
    wavs = [find(a.folder, a.prefix, k) for k in (1, 2, 3, 4)]
    t_log, D_log = read_log(os.path.join(a.folder, a.prefix + "Flight-Airdata.csv"))
    pos = positions(P["mic_array"])
    arr = MicArray("wsu", pos, list(range(1, 25)), 24, 1, None, None, None, FS_IN)
    band = tuple(float(v) for v in a.band.split(","))
    skip, t0csv = P["skip_seconds"], t_log[P["start_index_csv"]]
    dur = min(sf.info(w).duration for w in wavs)
    t_end = min(dur - 1, skip + (t_log[-1] - t0csv))
    rows = []
    for ta in np.arange(skip, t_end - a.block, a.block):
        az, el, Pm, _, _ = srp_phat(load_block(wavs, P["corrections_samples"], ta, a.block), arr, FS, band=band,
                                    az_step=1.0, el_step=1.0, el_range=(-10.0, 90.0))
        rows.append((ta, az, el, float((Pm.max() - np.median(Pm)) / Pm.std())))
    R = np.array(rows)
    tc = R[:, 0] + a.block / 2 - skip + t0csv
    D = np.stack([np.interp(tc, t_log, D_log[:, j]) for j in range(3)], 1)
    U = unit(R[:, 1], R[:, 2])
    z0 = float(np.mean(pos[:, 2]))
    near = np.linalg.norm(D[:, :2], axis=1) < a.fit_range
    E0, N0, psi = fit_pose(D, U, near & (R[:, 3] > np.median(R[:, 3])), z0)
    # sound travel time: the heard sound left the drone range/c earlier
    _, rng = dirs_from(D, E0, N0, psi, z0)
    D2 = np.stack([np.interp(tc - rng / 343.0, t_log, D_log[:, j]) for j in range(3)], 1)
    V, rng = dirs_from(D2, E0, N0, psi, z0)
    err = np.degrees(np.arccos(np.clip((V * U).sum(1), -1, 1)))
    summ = {"session": a.prefix, "blocks": int(len(R)), "block_s": a.block, "band_hz": band,
            "array_pose_fit": {"east_m": E0, "north_m": N0, "rotation_deg": psi,
                               "authors_initial_azimuth_deg": P.get("initial_azimuth_deg")},
            "by_range": {}}
    print(f"array pose (fitted): {E0:.1f} m east, {N0:.1f} m north of take-off, x axis {psi:.1f} deg "
          f"(authors' initial azimuth {P.get('initial_azimuth_deg')} deg)")
    for lo, hi in ((0, 40), (40, 80), (80, 160), (160, 400)):
        s = (rng >= lo) & (rng < hi)
        if s.sum():
            summ["by_range"][f"{lo}-{hi}"] = {"n": int(s.sum()), "median": float(np.median(err[s])),
                                             "p90": float(np.percentile(err[s], 90)),
                                             "within10": float(np.mean(err[s] < 10))}
            print(f"  slant range {lo:3d}-{hi:3d} m: {s.sum():3d} blocks, median {np.median(err[s]):5.1f} deg, "
                  f"90 % {np.percentile(err[s], 90):5.1f} deg, within 10 deg {100 * np.mean(err[s] < 10):3.0f} %")
    os.makedirs(a.out, exist_ok=True)
    tag = a.prefix.rstrip("_")
    json.dump(summ, open(os.path.join(a.out, f"{tag}.json"), "w"), indent=1)
    with open(os.path.join(a.out, f"{tag}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_rec_s", "az_est", "el_est", "contrast", "range_m", "err_deg"])
        for row, r_, e_ in zip(R, rng, err):
            w.writerow([round(row[0], 2), round(row[1], 1), round(row[2], 1), round(row[3], 2), round(r_, 1), round(e_, 1)])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
    az_t = np.degrees(np.arctan2(V[:, 1], V[:, 0])) % 360
    el_t = np.degrees(np.arcsin(V[:, 2]))
    ax[0].plot(R[:, 0], az_t, "k-", lw=1, label="GPS")
    ax[0].plot(R[:, 0], R[:, 1], ".", ms=4, label="SRP-PHAT")
    ax[0].set_ylabel("azimuth (deg)")
    ax[0].legend(fontsize=7)
    ax[1].plot(R[:, 0], el_t, "k-", lw=1)
    ax[1].plot(R[:, 0], R[:, 2], ".", ms=4)
    ax[1].set_ylabel("elevation (deg)")
    ax2 = ax[1].twinx()
    ax2.plot(R[:, 0], rng, "r:", lw=1)
    ax2.set_ylabel("slant range (m)", color="r")
    ax[1].set_xlabel("recording time (s)")
    fig.suptitle(f"Western Sydney {tag}: 24-mic SRP-PHAT vs GPS")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, f"{tag}.png"), dpi=120)


if __name__ == "__main__":
    main()
