r"""
ana_det_adapt.py - does learning the first minute (da_det_adapt.py) work? Two tests with real audio.

Analysis script (may read dataset truth; the detectors only see audio).
  A. Western Sydney flight 5 (mic 1): the recording starts ~80 s before the motors (people, a ~99 Hz
     line, insects). Learn the first 60 s, measure false alarms on the next ~18 drone-free seconds,
     then detection during the flight by GPS range. Compared with the fixed narrowband threshold.
  B. Steady machine background: synthetic 35 dBA ambient + a looped DADS no-drone clip with steady
     harmonic lines (as loud as the ambient), 150 s; learn 60 s; false alarms at 65-98 s; a real
     Salford hover (Mini 3 Pro, M300, H520E) added at 100-118 s at a band SNR of -15..0 dB relative
     to ambient + machine.
Outputs python/gen_fig/adapt.json.
Usage (from D:\GitHub\ADL):  python python\ana_det_adapt.py
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from da_det_adapt import AdaptConfig, AdaptiveNarrowband  # noqa: E402
from da_det_narrowband import NarrowbandDetector  # noqa: E402

FS = 16000
FIXED_TH = 6.5


def test_wsu(folder, out):
    import ana_loc_wsu as W
    pre = "WSU_20241011_0349PM_f5_"
    P = json.load(open(os.path.join(folder, pre + "alignment_params.json")))
    wavs = [W.find(folder, pre, k) for k in (1, 2, 3, 4)]
    skip = P["skip_seconds"]
    t_log, D_log = W.read_log(os.path.join(folder, pre + "Flight-Airdata.csv"))
    t0c = t_log[P["start_index_csv"]]
    T0 = 2.0
    x = W.load_block(wavs, P["corrections_samples"], T0, skip + 160)[0]
    det = AdaptiveNarrowband(cfg=AdaptConfig(learn_s=60))
    r = det.run(x)
    tn, sn, _ = NarrowbandDetector().scores(x)

    def rng_at(t):
        tl = t + T0 - skip + t0c
        p = np.array([np.interp(tl, t_log, D_log[:, j]) for j in range(3)])
        return float(np.linalg.norm(p - np.array([-8.5, 0.0, 0.8])))
    q = (r["t"] >= 60) & (r["t"] < skip - T0 - 4)
    qn = (tn >= 60) & (tn < skip - T0 - 4)
    res = {"threshold": r["threshold"], "background_lines": det.background_lines(),
           "false_alarms": {"adaptive": float(r["alarm"][q].mean()), "fixed": float(np.mean(sn[qn] > FIXED_TH))},
           "detection_by_range": {}}
    print(f"A. WSU: site threshold {r['threshold']:.2f}; background lines "
          + ", ".join(f"{f:.0f} Hz" for f, _ in det.background_lines(3)))
    print(f"   false alarms before take-off: adaptive {res['false_alarms']['adaptive'] * 100:.0f} %, "
          f"fixed {res['false_alarms']['fixed'] * 100:.0f} %")
    for lo, hi in ((0, 25), (25, 50), (50, 80), (80, 140)):
        ma = np.array([t + T0 > skip + 5 and lo <= rng_at(t) < hi for t in r["t"]])
        mf = np.array([t + T0 > skip + 5 and lo <= rng_at(t) < hi for t in tn])
        res["detection_by_range"][f"{lo}-{hi}"] = {"adaptive": float(r["alarm"][ma].mean()),
                                                   "fixed": float(np.mean(sn[mf] > FIXED_TH)), "n": int(ma.sum())}
        v = res["detection_by_range"][f"{lo}-{hi}"]
        print(f"   {lo:3d}-{hi:<3d} m: adaptive {v['adaptive'] * 100:5.1f} %   fixed {v['fixed'] * 100:5.1f} %")
    out["wsu"] = res


def test_machine(dads, salford, out):
    from ana_det_range import background
    from da_det_audio import load
    from da_gen_env import band_power
    clutter = ["DADS_0_01_0005_9s.wav", "DADS_0_01_0021_9s.wav", "DADS_0_01_0115_11s.wav"]
    drones = []
    for f in sorted(glob.glob(os.path.join(salford, "*_H00_*M5.wav"))):
        x = np.asarray(load(f)[0], float)
        if len(x) >= 18 * FS:
            drones.append((os.path.basename(f), x[:18 * FS]))
    nb = NarrowbandDetector()
    rows = []
    for cname in clutter:
        c = np.asarray(load(os.path.join(dads, cname))[0], float)
        n = 150 * FS
        bg = background(n, FS, 35, 11)
        cl = np.tile(c, int(np.ceil(n / len(c))))[:n]
        base = bg + cl * np.sqrt(band_power(bg, FS) / band_power(cl, FS))
        for dname, d in drones:
            for snr in (-15, -10, -5, 0):
                k = np.sqrt(band_power(base, FS) * 10 ** (snr / 10) / band_power(d, FS))
                x = base.copy()
                x[100 * FS:118 * FS] += k * d
                r = AdaptiveNarrowband(cfg=AdaptConfig(learn_s=60)).run(x)
                t = r["t"]
                tn, sn, _ = nb.scores(x)
                rows.append({"machine": cname, "drone": dname, "snr_db": snr,
                             "fa_adaptive": float(r["alarm"][(t >= 65) & (t < 98)].mean()),
                             "pd_adaptive": float(r["alarm"][(t >= 105) & (t < 118)].mean()),
                             "fa_fixed": float(np.mean(sn[(tn >= 65) & (tn < 98)] > FIXED_TH)),
                             "pd_fixed": float(np.mean(sn[(tn >= 105) & (tn < 118)] > FIXED_TH))})
    print(f"B. steady machine background ({len(clutter)} machines x {len(drones)} Salford hovers)")
    summ = {}
    for snr in (-15, -10, -5, 0):
        R = [r for r in rows if r["snr_db"] == snr]
        summ[snr] = {k: float(np.mean([r[k] for r in R])) for k in ("fa_adaptive", "pd_adaptive", "fa_fixed", "pd_fixed")}
        v = summ[snr]
        print(f"   drone at {snr:+3d} dB: adaptive false alarms {v['fa_adaptive'] * 100:4.0f} %, detected {v['pd_adaptive'] * 100:4.0f} %"
              f"   | fixed false alarms {v['fa_fixed'] * 100:4.0f} %, detected {v['pd_fixed'] * 100:4.0f} %")
    out["machine"] = {"summary": summ, "rows": rows}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--wsu", default=os.path.join(ROOT, "dataset", "wsu"))
    ap.add_argument("--dads", default=os.path.join(ROOT, "dataset", "DADS", "dev"))
    ap.add_argument("--salford", default=os.path.join(ROOT, "dataset", "salford", "wav"))
    ap.add_argument("--fig", default=os.path.join(HERE, "gen_fig"))
    a = ap.parse_args()
    out = {"fixed_threshold": FIXED_TH, "config": AdaptConfig().__dict__}
    test_wsu(a.wsu, out)
    test_machine(a.dads, a.salford, out)
    os.makedirs(a.fig, exist_ok=True)
    with open(os.path.join(a.fig, "adapt.json"), "w") as fo:
        json.dump(out, fo, indent=1)
    print(f"Wrote {os.path.join(a.fig, 'adapt.json')}")


if __name__ == "__main__":
    main()
