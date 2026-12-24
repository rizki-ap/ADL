r"""
ana_det_combined.py - the combined detector (da_det_combined.py) end to end, on real and generated drones.

Analysis script (may read truth; the detector only sees audio). Stage 2 is used OUT OF FOLD: for a
recording that was in stage 2's training data, the model of the fold that left it out is used
(folds and features from da_det_nb_train.py, --cache).
  A. Western Sydney flight 5 (mic 1): first 60 s learned (motors off), false alarms on the next
     drone-free seconds, alarms during the flight by GPS range.
  B. Steady machine background (looped DADS no-drone clip + 35 dBA ambient), 150 s: learn 60 s,
     false alarms at 65-98 s, real Salford hover at 100-118 s at -15..0 dB.
  C. DDL (real drones 10-250 m; no drone-free start, so no site learning, generic thresholds).
  E. False alarms from NEW sounds after learning: 60 s of synthetic background (35 / 45 dBA)
     learned, then ~600 drone-free events (ESC-50 sample + DADS no-drone), 3 s apart, at 0 and
     +10 dB band SNR re the background: alarms per hour, and what set them off.
  D. (--range) generated drones 0-300 m (det_range cache, ana_det_range.py): 60 s of the same
     synthetic background learned first, then the 6 s scene; per-decision hits (6 s is too short
     for the 3-of-4 persistence rule).
Outputs python/gen_fig/combined.json (+ combined_range.json / .png with --range).
Usage (from D:\GitHub\ADL):  python python\ana_det_combined.py --cache <nb features npz> [--range]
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

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from da_det_combined import CombinedDetector  # noqa: E402
from da_det_nb_train import fold_of  # noqa: E402

FS = 16000


def fold_models(cache):
    """Stage-2 models trained without each fold (same model and label cleaning as da_det_nb_train.py)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from da_det_narrowband import NarrowbandDetector
    z = np.load(cache)
    X, y, fold, src = z["X"], z["y"], z["fold"], z["src"]
    hum = X[:, NarrowbandDetector.FEATURES.index("hum_dist")]
    keep = ~((y == 1) & (np.char.startswith(src, "DDL") | np.char.startswith(src, "WSU")) & (hum < 0.75))
    X, y, fold, src = X[keep], y[keep], fold[keep], src[keep]
    neg = (y == 0) & (np.char.startswith(src, "DADS") | np.char.startswith(src, "ESC"))
    out, oof = {}, np.zeros(len(y))
    for k in range(5):
        tr = fold != k
        w = np.where(y[tr] == 0, (y[tr] == 1).sum() / max((y[tr] == 0).sum(), 1), 1.0)
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                           random_state=0).fit(X[tr], y[tr], sample_weight=w)
        out[k] = m
        oof[fold == k] = m.predict_proba(X[fold == k])[:, 1]
    th = float(np.quantile(oof[neg], 0.99))
    return out, th


def summarise(r, mask):
    return {k: float(np.mean(r[k][mask])) if mask.any() else None for k in ("rf_hit", "nb_hit", "hit", "alarm")}


def test_wsu(folder, models, s2m, th, out):
    import ana_loc_wsu as W
    pre = "WSU_20241011_0349PM_f5_"
    P = json.load(open(os.path.join(folder, pre + "alignment_params.json")))
    wavs = [W.find(folder, pre, k) for k in (1, 2, 3, 4)]
    skip = P["skip_seconds"]
    t_log, D_log = W.read_log(os.path.join(folder, pre + "Flight-Airdata.csv"))
    t0c = t_log[P["start_index_csv"]]
    T0 = 2.0
    x = W.load_block(wavs, P["corrections_samples"], T0, skip + 160)[0]
    det = CombinedDetector(models, s2m[fold_of("wsu_f5")], th)
    n = 60 * FS
    thr = det.learn(x[:n])
    r = det.detect(x[n:])
    t = r["t"] + 60.0 + T0                                             # recording time

    def rng_at(tr):
        p = np.array([np.interp(tr - skip + t0c, t_log, D_log[:, j]) for j in range(3)])
        return float(np.linalg.norm(p - np.array([-8.5, 0.0, 0.8])))
    res = {"thresholds": thr, "false_alarms": summarise(r, t < skip - 3), "by_range": {}}
    print(f"A. WSU: site thresholds nb {thr['nb']:.2f}, stage 2 {thr['s2']:.2f}, random forest {thr['rf']:.2f}")
    fa = res["false_alarms"]
    print(f"   drone-free seconds after learning: hits rf {fa['rf_hit'] * 100:.0f} %, nb {fa['nb_hit'] * 100:.0f} %, "
          f"ALARM {fa['alarm'] * 100:.0f} %")
    for lo, hi in ((0, 25), (25, 50), (50, 80), (80, 140)):
        m = np.array([tr > skip + 5 and lo <= rng_at(tr) < hi for tr in t])
        res["by_range"][f"{lo}-{hi}"] = summarise(r, m)
        v = res["by_range"][f"{lo}-{hi}"]
        print(f"   {lo:3d}-{hi:<3d} m: rf {v['rf_hit'] * 100:5.1f} %  nb {v['nb_hit'] * 100:5.1f} %  "
              f"hit {v['hit'] * 100:5.1f} %  ALARM {v['alarm'] * 100:5.1f} %")
    out["wsu"] = res


def test_machine(dads, salford, models, s2m, th, out):
    from ana_det_range import background
    from da_det_audio import load
    from da_gen_env import band_power
    clutter = ["DADS_0_01_0005_9s.wav", "DADS_0_01_0021_9s.wav", "DADS_0_01_0115_11s.wav"]
    drones = []
    for f in sorted(glob.glob(os.path.join(salford, "*_H00_*M5.wav"))):
        xx = np.asarray(load(f)[0], float)
        if len(xx) >= 18 * FS:
            drones.append((os.path.basename(f), xx[:18 * FS]))
    rows = []
    for cname in clutter:
        c = np.asarray(load(os.path.join(dads, cname))[0], float)
        nn = 150 * FS
        bg = background(nn, FS, 35, 11)
        cl = np.tile(c, int(np.ceil(nn / len(c))))[:nn]
        base = bg + cl * np.sqrt(band_power(bg, FS) / band_power(cl, FS))
        for dname, d in drones:
            det = CombinedDetector(models, s2m[fold_of(dname.replace("_M5.wav", ""))], th)
            det.learn(base[:60 * FS])
            for snr in (-15, -10, -5, 0):
                k = np.sqrt(band_power(base, FS) * 10 ** (snr / 10) / band_power(d, FS))
                x = base.copy()
                x[100 * FS:118 * FS] += k * d
                det.adapt.learn(base[:60 * FS])                          # fresh map for every run
                r = det.detect(x[60 * FS:])
                t = r["t"] + 60
                rows.append({"machine": cname, "drone": dname, "snr_db": snr,
                             "fa_alarm": float(r["alarm"][(t >= 65) & (t < 98)].mean()),
                             "pd_alarm": float(r["alarm"][(t >= 105) & (t < 118)].mean()),
                             "pd_hit": float(r["hit"][(t >= 105) & (t < 118)].mean())})
    print(f"B. steady machine background ({len(clutter)} machines x {len(drones)} Salford hovers)")
    summ = {}
    for snr in (-15, -10, -5, 0):
        R = [q for q in rows if q["snr_db"] == snr]
        summ[snr] = {k: float(np.mean([q[k] for q in R])) for k in ("fa_alarm", "pd_alarm", "pd_hit")}
        v = summ[snr]
        print(f"   drone at {snr:+3d} dB: false ALARMS {v['fa_alarm'] * 100:4.1f} %, ALARM while drone present "
              f"{v['pd_alarm'] * 100:5.1f} % (hits {v['pd_hit'] * 100:5.1f} %)")
    out["machine"] = {"summary": summ, "rows": rows}


def test_ddl(joined, index, models, s2m, th, out):
    import soundfile as sf
    lab = collections.defaultdict(dict)
    with open(index, newline="") as fh:
        for r in csv.DictReader(fh):
            lab[r["folder"]][int(r["seq"])] = (float(r["range_m"]), r["drone"])
    rows = []
    for fn in sorted(glob.glob(os.path.join(joined, "ddl_*_run*_seq*.wav"))):
        m = re.search(r"ddl_(.+?)_run\d+_seq(\d+)\.wav", os.path.basename(fn))
        ses, s0 = m.group(1), int(m.group(2))
        L = lab.get(ses)
        if not L:
            continue
        x = sf.read(fn, dtype="float32", always_2d=True)[0][:, 0].astype(float)
        det = CombinedDetector(models, s2m[fold_of("ddl_" + ses)], th)
        r = det.detect(x)
        drone = next(iter(L.values()))[1]
        for i, ti in enumerate(r["t"]):
            v = [L[q][0] for q in range(s0 + int((ti - 5) * 10), s0 + int(ti * 10)) if q in L]
            if v:
                rows.append((drone, float(np.median(v)), bool(r["rf_hit"][i]), bool(r["nb_hit"][i]),
                             bool(r["hit"][i]), bool(r["alarm"][i])))
        print(f"   DDL {ses} {drone}", flush=True)
    res = {}
    print("C. DDL (no site learning, generic thresholds; stage 2 out of fold)")
    for drone in ("PRO4", "MINI"):
        print(f"   {drone}: range m     rf      nb     hit   ALARM")
        for lo, hi in ((0, 30), (30, 60), (60, 100), (100, 130), (130, 160), (160, 210), (210, 260)):
            sel = [q for q in rows if q[0] == drone and lo <= q[1] < hi]
            if len(sel) < 5:
                continue
            v = [float(np.mean([q[k] for q in sel])) for k in (2, 3, 4, 5)]
            res[f"{drone}|{lo}-{hi}"] = dict(zip(("rf_hit", "nb_hit", "hit", "alarm"), v), n=len(sel))
            print(f"        {lo:3d}-{hi:<4d}  " + "  ".join(f"{q * 100:5.1f}" for q in v))
    out["ddl"] = res


def test_events(dads, esc50, models, out, n_esc=400, event_snr=(0.0, 10.0)):
    """False alarms from NEW sounds after learning: 60 s of synthetic background learned, then a stream of
    drone-free events (ESC-50 sample + DADS no-drone) inserted into the same background, 3 s apart."""
    from ana_det_range import background
    from da_det_audio import load
    from da_gen_env import band_power
    rng = np.random.default_rng(5)
    files = []
    with open(os.path.join(esc50, "meta", "esc50.csv"), newline="", encoding="utf-8") as fh:
        er = list(csv.DictReader(fh))
    for i in rng.choice(len(er), min(n_esc, len(er)), replace=False):
        files.append(("ESC-50:" + er[i]["category"], os.path.join(esc50, "audio", er[i]["filename"])))
    with open(os.path.join(dads, "dev_metadata.csv"), newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["label"] == "0" and os.path.exists(os.path.join(dads, r["file"])):
                files.append(("DADS no-drone", os.path.join(dads, r["file"])))
    res = {}
    for lev in (35, 45):
        for snr in event_snr:
            det = CombinedDetector(models)
            det.learn(background(60 * FS, FS, lev, 40 + lev))
            # processed in chunks of ~10 events (memory), each with the previous 6 s prepended so the
            # 5 s tracker and the persistence rule carry over
            marks, t0, alarms_t, n_dec, n_alarm_dec = [], 0.0, [], 0, 0
            prev, prev_alarm = np.zeros(0), False
            for c0 in range(0, len(files), 10):
                parts = []
                for name, fn in files[c0:c0 + 10]:
                    e = np.asarray(load(fn)[0], float)
                    if e.ndim > 1:
                        e = e[:, 0]
                    bgp = background(3 * FS + len(e), FS, lev, int(rng.integers(1e6)))
                    k = np.sqrt(band_power(bgp, FS) * 10 ** (snr / 10) / (band_power(e, FS) + 1e-30))
                    seg = bgp.copy()
                    seg[3 * FS:] += k * e
                    parts.append(seg)
                    marks.append((t0 + 3.0, t0 + 3.0 + len(e) / FS, name))
                    t0 += 3.0 + len(e) / FS
                chunk = np.concatenate(parts)
                x = np.concatenate([prev, chunk])
                r = det.detect(x)
                off = len(prev) / FS
                keep = r["t"] >= off
                t_abs = r["t"][keep] - off + (t0 - len(chunk) / FS)
                al = r["alarm"][keep]
                st = al & ~np.concatenate([[prev_alarm], al[:-1]])
                alarms_t += list(t_abs[st])
                n_dec += int(keep.sum())
                n_alarm_dec += int(al.sum())
                prev_alarm = bool(al[-1]) if len(al) else prev_alarm
                prev = chunk[-6 * FS:]
            hours = t0 / 3600
            who = collections.Counter()
            for ti in alarms_t:
                hit = [m[2] for m in marks if m[0] - 1 <= ti <= m[1] + 5]
                who[hit[0] if hit else "none"] += 1
            starts = alarms_t
            res[f"{lev}|{snr:+.0f}"] = {"hours": hours, "alarms": int(len(starts)), "alarms_per_hour": len(starts) / hours,
                                       "decisions_alarm": n_alarm_dec / max(n_dec, 1), "by_source": dict(who),
                                       "n_events": len(files)}
            v = res[f"{lev}|{snr:+.0f}"]
            print(f"E. new sounds after learning ({len(files)} events, {hours:.2f} h, {lev} dBA, events at {snr:+.0f} dB): "
                  f"{v['alarms']} alarms = {v['alarms_per_hour']:.1f} per hour ({v['decisions_alarm'] * 100:.2f} % of decisions)"
                  f" {dict(who.most_common(6))}", flush=True)
    out["events"] = res


def test_range(cache_dir, models, out, fig):
    from ana_det_range import background, scene_key
    drones, dists, heights, levels = ["mini", "mavic", "fpv", "h520e", "m300"], [0, 25, 50, 75, 100, 150, 200, 250, 300], \
        [30, 60, 120], [35, 45, 55]
    rows = []
    for lev in levels:
        for s in range(2):
            det = CombinedDetector(models)
            det.learn(background(60 * FS, FS, lev, 900 + s))
            state = (det.adapt.mu.copy(), det.adapt.sd.copy())
            fa = det.detect(background(30 * FS, FS, lev, 950 + s))
            rows.append({"drone": None, "background_dba": lev, "fa_hit": float(fa["hit"].mean())})
            for d in drones:
                for h in heights:
                    for dist in dists:
                        fn = os.path.join(cache_dir, scene_key(d, float(dist), float(h), 6.0, 1) + ".npz")
                        if not os.path.exists(fn):
                            continue
                        z = np.load(fn)
                        p = z["p"].astype(float)
                        x = p + background(len(p), FS, lev, 100 + s)
                        det.adapt.mu, det.adapt.sd = state[0].copy(), state[1].copy()   # same learned site
                        r = det.detect(x)
                        rows.append({"drone": d, "height_m": h, "distance_m": dist, "slant_m": float(z["slant_m"]),
                                     "background_dba": lev, "hit": float(r["hit"].mean()) if len(r["hit"]) else 0.0,
                                     "rf_hit": float(r["rf_hit"].mean()) if len(r["hit"]) else 0.0,
                                     "nb_hit": float(r["nb_hit"].mean()) if len(r["hit"]) else 0.0})
            print(f"   range sweep: {lev} dBA, seed {s} done", flush=True)
    print("D. generated drones (learned 60 s of the same background); detection range = largest slant range with")
    print("   half the decisions hit, best height; random forest / combined")
    summ = {}
    for lev in levels:
        fa = np.mean([q["fa_hit"] for q in rows if q["drone"] is None and q["background_dba"] == lev])
        line = []
        for d in drones:
            best = {}
            for key in ("rf_hit", "hit"):
                rr = 0
                for h in heights:
                    pts = sorted([q for q in rows if q["drone"] == d and q["height_m"] == h and q["background_dba"] == lev],
                                 key=lambda q: q["slant_m"])
                    agg = collections.defaultdict(list)
                    for q in pts:
                        agg[q["slant_m"]].append(q[key])
                    for sl in sorted(agg):
                        if np.mean(agg[sl]) >= 0.5:
                            rr = max(rr, sl)
                        else:
                            break
                best[key] = rr
            summ[f"{d}|{lev}"] = best
            line.append(f"{d} {best['rf_hit']:.0f}/{best['hit']:.0f}")
        print(f"   {lev} dBA (false hits {fa * 100:.1f} %): " + ", ".join(line) + " m")
    with open(os.path.join(fig, "combined_range.json"), "w") as fo:
        json.dump({"summary": summ, "rows": rows}, fo)
    out["range"] = summ


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    d_ddl = os.path.join(ROOT, "dataset", "DDL-surrey", "derived")
    ap.add_argument("--cache", required=True, help="stage-2 feature cache (da_det_nb_train.py --cache)")
    ap.add_argument("--models", default=os.path.join(ROOT, "models"))
    ap.add_argument("--wsu", default=os.path.join(ROOT, "dataset", "wsu"))
    ap.add_argument("--dads", default=os.path.join(ROOT, "dataset", "DADS", "dev"))
    ap.add_argument("--salford", default=os.path.join(ROOT, "dataset", "salford", "wav"))
    ap.add_argument("--esc50", default=os.path.join(ROOT, "dataset", "esc50", "ESC-50"))
    ap.add_argument("--ddl-joined", default=os.path.join(d_ddl, "joined"))
    ap.add_argument("--ddl-index", default=os.path.join(d_ddl, "ddl_index.csv"))
    ap.add_argument("--range", action="store_true")
    ap.add_argument("--range-cache", default=os.path.join(ROOT, "dataset", "synth", "det_range"))
    ap.add_argument("--only", default="", help="comma list of tests: wsu,machine,ddl,events")
    ap.add_argument("--fig", default=os.path.join(HERE, "gen_fig"))
    a = ap.parse_args()
    os.makedirs(a.fig, exist_ok=True)
    s2m, th = fold_models(a.cache)
    print(f"stage 2: 5 fold models, generic threshold {th:.3f} (1 % false alarms out of fold)")
    out = {"s2_threshold": th}
    only = set(a.only.split(",")) if a.only else {"wsu", "machine", "ddl", "events"}
    if "wsu" in only:
        test_wsu(a.wsu, a.models, s2m, th, out)
    if "machine" in only:
        test_machine(a.dads, a.salford, a.models, s2m, th, out)
    if "ddl" in only:
        test_ddl(a.ddl_joined, a.ddl_index, a.models, s2m, th, out)
    if "events" in only:
        test_events(a.dads, a.esc50, a.models, out)
    if a.range:
        test_range(a.range_cache, a.models, out, a.fig)
    tag = "combined" + ("_" + "_".join(sorted(only)) if a.only else "")
    with open(os.path.join(a.fig, tag + ".json"), "w") as fo:
        json.dump(out, fo, indent=1, default=float)
    print(f"Wrote {os.path.join(a.fig, tag)}.json")


if __name__ == "__main__":
    main()
