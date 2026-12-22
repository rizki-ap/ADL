r"""
da_det_nb_train.py - train stage 2 of the narrowband detector: is this harmonic track a drone?

Detector side (da_det_*): trained on REAL labelled audio only (no generated audio, no generator
parameters), so the generated range sweep stays an independent test.

Stage 1 (da_det_narrowband.py) finds the best harmonic track in the last T seconds and its score.
Many real sounds are harmonic too (vacuum cleaners, engines, alarms, helicopters, insects), so a
threshold on the score alone gives false alarms. Stage 2 is a small classifier on the track's
features (score, f0, rpm jitter and drift, persistence, harmonic profile, odd/even balance, line
splitting from several rotors, subharmonic, mains-hum distance, fast-tracker gain) that decides
drone / not drone (gradient-boosted trees; a random forest and extra trees did no better).

Training data (5 folds, grouped by source recording so no recording is on both sides):
  drone      Salford hovers and flyovers (centre mic M5; flyovers within 20 dB of their peak),
             DADS drone clips and UaVirBASE hovers (Mavic 3); each also mixed into backgrounds at band SNRs of -16..+10 dB:
             synthetic (pink + wind + infrasound + capsule floor) and real drone-free clips
             (ESC-50 / DADS no-drone of the SAME fold)
             DDL as recorded (Phantom 4 Pro rural, Mini 2 suburban, 10-250 m; fold = session) and the
             Western Sydney Air 3 flight (8-130 m): real drones at range in real outdoor background
  no drone   DADS no-drone clips, ESC-50 (2000 clips, 50 classes), synthetic backgrounds
Threshold: stage-2 probability for --fa false alarms per decision on the out-of-fold DADS no-drone
+ ESC-50 decisions. Outputs models/narrowband_cls.joblib, models/narrowband.json, and the
cross-validated report python/gen_fig/narrowband_cv.json.

Usage (from D:\GitHub\ADL):  python python\da_det_nb_train.py [--fa 0.01]
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from da_det_audio import load  # noqa: E402
from da_det_narrowband import NarrowbandDetector, NBConfig  # noqa: E402

FS = 16000
SNRS = (-16, -12, -8, -4, 0, 4, 10)


def fold_of(key):
    return int(hashlib.md5(key.encode()).hexdigest(), 16) % 5


def band_power(x):
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / FS)
    m = (f >= 50) & (f <= 4000)
    return 2 * np.sum(np.abs(X[m]) ** 2) / len(x) ** 2


def pink_wind_background(n, rng, level_rel):
    """Synthetic background (detector-side copy, no generator import): pink + low-frequency gusts + white floor."""
    w = rng.standard_normal(n)
    X = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1 / FS)
    X[1:] /= np.sqrt(f[1:])
    X[0] = 0
    pink = np.fft.irfft(X, n)
    g = np.fft.rfft(rng.standard_normal(n))
    g[(f < 2) | (f > 200)] = 0
    wind = np.fft.irfft(g, n) * (1 + 0.5 * np.sin(2 * np.pi * 0.2 * np.arange(n) / FS + rng.uniform(0, 6)))
    y = pink / np.std(pink) + 0.4 * wind / (np.std(wind) + 1e-12) + 0.05 * rng.standard_normal(n)
    return y * level_rel


def mono16(path):
    x, _ = load(path)
    x = np.asarray(x, float)
    return x[:, 0] if x.ndim > 1 else x


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--fa", type=float, default=0.01)
    ap.add_argument("--dads", default=os.path.join(ROOT, "dataset", "DADS", "dev"))
    ap.add_argument("--esc50", default=os.path.join(ROOT, "dataset", "esc50", "ESC-50"))
    ap.add_argument("--salford", default=os.path.join(ROOT, "dataset", "salford", "wav"))
    ap.add_argument("--models", default=os.path.join(ROOT, "models"))
    ap.add_argument("--fig", default=os.path.join(HERE, "gen_fig"))
    ap.add_argument("--max-pos-s", type=float, default=20.0, help="seconds used per drone recording")
    d_ddl = os.path.join(ROOT, "dataset", "DDL-surrey", "derived")
    ap.add_argument("--ddl-joined", default=os.path.join(d_ddl, "joined"), help="DDL joined recordings (util_ddl_index.py --join)")
    ap.add_argument("--ddl-index", default=os.path.join(d_ddl, "ddl_index.csv"))
    ap.add_argument("--uavirbase", default=os.path.join(ROOT, "dataset", "uavirbase"))
    ap.add_argument("--wsu", default=os.path.join(ROOT, "dataset", "wsu"))
    ap.add_argument("--cache", default=None, help="npz with the extracted decisions (written if missing, reused if present)")
    a = ap.parse_args()

    nb = NarrowbandDetector(NBConfig())
    rng = np.random.default_rng(0)
    X, y, fold, src, snr_l, rng_l = [], [], [], [], [], []
    if a.cache and os.path.exists(a.cache):
        z = np.load(a.cache)
        X, y, fold, src, snr_l, rng_l = ([z["X"]], list(z["y"]), list(z["fold"]), list(z["src"]), list(z["snr"]),
                                         list(z["range"]))

    if not X:
        extract(a, nb, rng, X, y, fold, src, snr_l, rng_l)
    X = np.concatenate(X)
    y, fold, src, snr_l, rng_l = np.array(y), np.array(fold), np.array(src), np.array(snr_l), np.array(rng_l, float)
    if a.cache and not os.path.exists(a.cache):
        np.savez(a.cache, X=X, y=y, fold=fold, src=src, snr=snr_l, range=rng_l)
    train(a, nb, X, y, fold, src, snr_l, rng_l)


def extract(a, nb, rng, X, y, fold, src, snr_l, rng_l):
    def add(x, label, f, source, snr=np.nan, every=2, range_fn=None):
        t, _, _, F = nb.features(x)
        if len(F) == 0:
            return
        F, t = F[::every], t[::every]
        X.append(F)
        y.extend([label] * len(F))
        fold.extend([f] * len(F))
        src.extend([source] * len(F))
        snr_l.extend([snr] * len(F))
        rng_l.extend([range_fn(ti) for ti in t] if range_fn else [np.nan] * len(F))

    # ------------------------------------------------ drone-free audio
    negs = {k: [] for k in range(5)}                     # per fold, for mixing
    with open(os.path.join(a.dads, "dev_metadata.csv"), newline="", encoding="utf-8") as fh:
        dmeta = list(csv.DictReader(fh))
    for r in dmeta:
        p = os.path.join(a.dads, r["file"])
        if r["label"] != "0" or not os.path.exists(p):
            continue
        x = mono16(p)
        f = fold_of(f"dads_{r['shard']}_{int(r['row']) // 100}")
        add(x, 0, f, "DADS no-drone")
        if len(x) >= 6 * FS:
            negs[f].append(x)
    print(f"[nb-train] DADS no-drone done ({len(X)} blocks)", flush=True)
    meta = os.path.join(a.esc50, "meta", "esc50.csv")
    with open(meta, newline="", encoding="utf-8") as fh:
        erows = list(csv.DictReader(fh))
    for i, r in enumerate(erows):
        x = mono16(os.path.join(a.esc50, "audio", r["filename"]))
        f = int(r["fold"]) - 1
        add(x, 0, f, "ESC-50:" + r["category"], every=1)
        negs[f].append(x)
        if (i + 1) % 500 == 0:
            print(f"[nb-train] ESC-50 {i + 1}/{len(erows)}", flush=True)
    for s in range(10):
        add(pink_wind_background(30 * FS, rng, 1.0), 0, s % 5, "synthetic", every=2)

    # ------------------------------------------------ drone audio (real), clean and mixed
    pos = []
    for fn in sorted(glob.glob(os.path.join(a.salford, "*M5.wav"))):
        x = mono16(fn)
        env = np.convolve(x ** 2, np.ones(FS // 2) / (FS // 2), "same")
        pk = int(np.argmax(env))
        keep = env > env[pk] / 100                                   # within 20 dB of the peak
        idx = np.where(keep)[0]
        seg = x[max(idx[0], pk - int(a.max_pos_s / 2 * FS)):min(idx[-1], pk + int(a.max_pos_s / 2 * FS))]
        if len(seg) >= 6 * FS:
            pos.append((seg, fold_of(os.path.basename(fn).replace("_M5.wav", "")), "Salford:" + os.path.basename(fn)))
    for r in dmeta:
        p = os.path.join(a.dads, r["file"])
        if r["label"] != "1" or not os.path.exists(p):
            continue
        x = mono16(p)[: int(a.max_pos_s * FS)]
        if len(x) >= 6 * FS:
            pos.append((x, fold_of(f"dads_{r['shard']}_{int(r['row']) // 100}"), "DADS drone"))
    uv = sorted(glob.glob(os.path.join(a.uavirbase, "uavirbase_*.wav")))
    for fn in uv:
        x = mono16(fn)[: int(a.max_pos_s * FS)]
        if len(x) >= 6 * FS:
            pos.append((x, fold_of(os.path.basename(fn)), "UaVirBASE"))
    print(f"[nb-train] {len(pos)} drone recordings >= 6 s (Salford, DADS, {len(uv)} UaVirBASE)", flush=True)
    # DDL: real drones at 10-250 m in real outdoor background, as recorded (labels: range per decision)
    import re
    import soundfile as sf
    lab = {}
    if os.path.exists(a.ddl_index):
        with open(a.ddl_index, newline="") as fh:
            for r in csv.DictReader(fh):
                lab.setdefault(r["folder"], {})[int(r["seq"])] = (float(r["range_m"]), r["drone"])
    for fn in sorted(glob.glob(os.path.join(a.ddl_joined, "ddl_*_run*_seq*.wav"))):
        m = re.search(r"ddl_(.+?)_run\d+_seq(\d+)\.wav", os.path.basename(fn))
        ses, s0 = m.group(1), int(m.group(2))
        L = lab.get(ses)
        if not L:
            continue
        x, fs = sf.read(fn, dtype="float32", always_2d=True)
        x = x[:, 0].astype(float)
        drone = next(iter(L.values()))[1]

        def rng_at(t, L=L, s0=s0):
            v = [L[q][0] for q in range(s0 + int((t - nb.cfg.T) * 10), s0 + int(t * 10)) if q in L]
            return float(np.median(v)) if v else np.nan
        add(x, 1, fold_of("ddl_" + ses), f"DDL:{drone}:{ses}", every=2, range_fn=rng_at)
        print(f"[nb-train] DDL {ses} {drone} {len(x) / fs:.0f} s", flush=True)
    # Western Sydney: DJI Air 3 flight, 8-130 m (device 1, first channel, in flight)
    wf = glob.glob(os.path.join(a.wsu, "*_f5_device_1_nosync.wav"))
    pj = glob.glob(os.path.join(a.wsu, "*_f5_alignment_params.json"))
    if wf and pj:
        x = mono16(wf[0])
        skip = json.load(open(pj[0]))["skip_seconds"]
        seg = x[int((skip + 3) * FS): int((skip + 160) * FS)]
        add(seg, 1, fold_of("wsu_f5"), "WSU:Air3", every=2)
        print("[nb-train] WSU flight 5 added", flush=True)
    for seg, f, name in pos:
        add(seg, 1, f, name)                                          # as recorded
        ps = band_power(seg)
        for snr in SNRS:
            for kind in ("synthetic", "real"):
                if kind == "real" and negs[f]:
                    bg = negs[f][rng.integers(len(negs[f]))]
                    reps = int(np.ceil(len(seg) / len(bg)))
                    bg = np.tile(bg, reps)[: len(seg)]
                else:
                    bg = pink_wind_background(len(seg), rng, 1.0)
                k = np.sqrt(band_power(bg) * 10 ** (snr / 10) / (ps + 1e-30))
                add(k * seg + bg, 1, f, name + f"|{kind}", snr=snr, every=3)


def train(a, nb, X, y, fold, src, snr_l, rng_l):
    from sklearn.ensemble import HistGradientBoostingClassifier
    import joblib

    def model():
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, random_state=0)
    # label cleaning: a far drone recorded on site (DDL, WSU) is "present", but when its track sits on a
    # mains-hum line (multiple of 50 / 60 Hz within 0.75 %) the track is the hum, not the drone; such
    # decisions would teach stage 2 that hum is a drone, so they are left out of training and scoring
    hum = X[:, nb.FEATURES.index("hum_dist")]
    keep = ~((y == 1) & (np.char.startswith(src, "DDL") | np.char.startswith(src, "WSU")) & (hum < 0.75))
    print(f"[nb-train] left out {int((~keep).sum())} on-site drone decisions whose track is on a mains-hum line")
    X, y, fold, src, snr_l, rng_l = X[keep], y[keep], fold[keep], src[keep], snr_l[keep], rng_l[keep]
    w = np.where(y == 0, (y == 1).sum() / max((y == 0).sum(), 1), 1.0)     # balance the two classes
    print(f"[nb-train] {len(y)} decisions: {int(y.sum())} drone, {int((y == 0).sum())} no drone", flush=True)

    # ------------------------------------------------ cross-validation
    oof = np.zeros(len(y))
    for k in range(5):
        tr, te = fold != k, fold == k
        oof[te] = model().fit(X[tr], y[tr], sample_weight=w[tr]).predict_proba(X[te])[:, 1]
    real_neg = (y == 0) & np.array([s.startswith(("DADS", "ESC")) for s in src])
    th = float(np.quantile(oof[real_neg], 1 - a.fa))
    print(f"\n[nb-train] stage-2 threshold {th:.3f} for {a.fa * 100:.1f} % false alarms (out-of-fold DADS + ESC-50)")
    rep = {"threshold": th, "fa_target": a.fa, "false_alarms": {}, "detection_by_snr": {}, "features": nb.FEATURES}
    os.makedirs(a.fig, exist_ok=True)
    np.savez(os.path.join(a.fig, "narrowband_oof.npz"), oof=oof, y=y, src=src, snr=snr_l, range=rng_l, fold=fold)
    for name, m in (("DADS no-drone", src == "DADS no-drone"), ("ESC-50", np.char.startswith(src, "ESC")),
                    ("synthetic", src == "synthetic")):
        rep["false_alarms"][name] = float(np.mean(oof[m] > th))
        print(f"  false alarms {name:14s} {rep['false_alarms'][name] * 100:5.2f} %")
    cls = {}
    for s_, p_ in zip(src[np.char.startswith(src, "ESC")], oof[np.char.startswith(src, "ESC")]):
        c = s_.split(":", 1)[1]
        d = cls.setdefault(c, [0, 0])
        d[0] += int(p_ > th)
        d[1] += 1
    rep["esc50_classes"] = cls
    top = sorted(cls.items(), key=lambda kv: -kv[1][0] / kv[1][1])[:8]
    print("  ESC-50 classes flagged most: " + ", ".join(f"{c} {v[0]}/{v[1]}" for c, v in top))
    print("  drone decisions detected (out of fold), by band SNR of the mix:")
    for snr in SNRS:
        for kind in ("synthetic", "real"):
            m = (y == 1) & (snr_l == snr) & np.char.endswith(src, "|" + kind)
            rep["detection_by_snr"][f"{snr}|{kind}"] = float(np.mean(oof[m] > th)) if m.any() else None
        print(f"    {snr:+3d} dB  synthetic background {rep['detection_by_snr'][f'{snr}|synthetic'] * 100:5.1f} %   "
              f"real drone-free clip {rep['detection_by_snr'][f'{snr}|real'] * 100:5.1f} %")
    rep["as_recorded"] = {}
    for key in ("Salford", "DADS drone", "UaVirBASE", "WSU", "DDL"):
        m = (y == 1) & np.isnan(snr_l) & np.char.startswith(src, key)
        if m.any():
            rep["as_recorded"][key] = float(np.mean(oof[m] > th))
            print(f"    as recorded, {key:10s}: {rep['as_recorded'][key] * 100:5.1f} %  ({int(m.sum())} decisions)")
    rep["ddl_by_range"] = {}
    for drone in ("PRO4", "MINI"):
        md = (y == 1) & np.char.startswith(src, f"DDL:{drone}")
        if not md.any():
            continue
        print(f"  DDL {drone}, detected by range (out of fold):")
        for lo, hi in ((0, 30), (30, 60), (60, 100), (100, 130), (130, 160), (160, 210), (210, 260)):
            m = md & (rng_l >= lo) & (rng_l < hi)
            if m.sum() >= 5:
                rep["ddl_by_range"][f"{drone}|{lo}-{hi}"] = float(np.mean(oof[m] > th))
                print(f"    {lo:3d}-{hi:<3d} m  {rep['ddl_by_range'][f'{drone}|{lo}-{hi}'] * 100:5.1f} %  ({int(m.sum())})")
    imp = model().fit(X, y, sample_weight=w)
    os.makedirs(a.models, exist_ok=True)
    joblib.dump({"model": imp, "features": nb.FEATURES, "threshold": th, "nb_config": nb.cfg.to_dict()},
                os.path.join(a.models, "narrowband_cls.joblib"))
    with open(os.path.join(a.models, "narrowband.json"), "w") as fo:
        json.dump({"config": nb.cfg.to_dict(), "stage2_threshold": th, "target_fa": a.fa,
                   "note": "stage 2 = models/narrowband_cls.joblib (da_det_nb_train.py)"}, fo, indent=1)
    os.makedirs(a.fig, exist_ok=True)
    with open(os.path.join(a.fig, "narrowband_cv.json"), "w") as fo:
        json.dump(rep, fo, indent=1)
    print(f"\nWrote models/narrowband_cls.joblib, models/narrowband.json, {os.path.join(a.fig, 'narrowband_cv.json')}")


if __name__ == "__main__":
    main()
