r"""
da_det_validate.py - Phase 1 validation of the ADL drone detector.

Answers the questions a reviewer asks before trusting the cross-validation numbers
of da_det_train.py:

  1. HELD-OUT TEST: a fixed test split that is never used for training, threshold
     selection or any tuning. The threshold comes from grouped CV on the training part.
  2. CROSS-DATASET: train on DADS, test on Salford + ESC-50; train on Salford + ESC-50,
     test on DADS. Shows whether the model learned "drone" or "this dataset".
  3. Pd vs SNR: held-out drone audio (closest approach of Salford flights) mixed into
     held-out no-drone audio at +20 ... -20 dB (power in 50-4000 Hz).
  4. FALSE ALARMS PER HOUR: windows above threshold merged into events (as da_det_detect.py),
     counted per hour of held-out no-drone audio, plus the alarm rate per ESC-50 class
     (helicopter, airplane, engine, insects, wind, ...).
  5. SNR AUGMENTATION: the same tests after adding training drones mixed into training
     noise at -5 ... +20 dB (an experiment; da_det_train.py does not do this yet).

Data: dataset\DADS\dev (dads_select_set.py), dataset\salford\wav, dataset\esc50
(git clone --depth 1 https://github.com/karolpiczak/ESC-50 dataset\esc50\ESC-50 ; licence CC BY-NC 3.0,
no-drone audio only). Without ESC-50 the script runs with DADS no-drone audio only.

Test split (deterministic, written to models\validation\test_split.csv):
  * Salford: the last flight event of each drone (4 of 20 events, all microphones)
  * DADS and ESC-50: groups whose MD5(group name) mod 5 == 0 (about 20 %)

Usage (from D:\GitHub\ADL):
    python python\da_det_validate.py                     # everything, ~5-15 min the first time
    python python\da_det_validate.py --skip-snr          # without the SNR mixing
Output: models\validation\validation.json, python\validation_fig\*.png
"""

import argparse
import csv
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import da_det_metrics as metrics  # noqa: E402
from da_det_audio import load  # noqa: E402
from da_det_data import FeatureCache, WindowSet, add_dads, add_esc50, add_salford  # noqa: E402
from da_det_features import FeatureConfig, FeatureExtractor, harm_index  # noqa: E402

FA = 0.05
SNRS = [20, 10, 5, 0, -5, -10, -15, -20]


# ------------------------------------------------------------------ helpers
def make_rf(seed=0):
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(n_estimators=64, max_depth=10, min_samples_leaf=5,
                                  class_weight="balanced_subsample", n_jobs=-1, random_state=seed)


def h5(name):
    return int(hashlib.md5(name.encode()).hexdigest(), 16) % 5


def test_groups(group, source):
    """Fixed held-out split (see module docstring)."""
    test = set()
    sal = sorted({g for g, s in zip(group, source) if s == "Salford"})
    for drone in ("3p", "Fp", "M3", "Yn"):
        ev = [g for g in sal if g.startswith(f"salford_{drone}_")]
        if ev:
            test.add(ev[-1])
    for g, s in set(zip(group, source)):
        if s in ("DADS", "ESC-50") and h5(g) == 0:
            test.add(g)
    return test


def cv_threshold(X, y, g, fa=FA, folds=5, seed=0):
    """Out-of-fold scores with grouped CV -> threshold at `fa` (training data only)."""
    from sklearn.model_selection import StratifiedGroupKFold
    oof = np.zeros(len(y))
    cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    for tr, te in cv.split(X, y, g):
        m = make_rf(seed).fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
    return metrics.threshold_at_fa(y, oof, fa), oof


def events(t, on, win=1.0, gap=1.0):
    """Merge detected windows into events (same rule as da_det_detect.py)."""
    ev = []
    for ti, o in zip(t, on):
        if not o:
            continue
        if ev and ti <= ev[-1][1] + gap:
            ev[-1][1] = max(ev[-1][1], ti + win)
        else:
            ev.append([ti, ti + win])
    return ev


def per_hour(p, th, files, t, dur):
    """Alarm events per hour over the negative files."""
    n_ev = 0
    for f in np.unique(files):
        m = files == f
        n_ev += len(events(t[m], p[m] > th))
    return n_ev / (sum(dur.values()) / 3600.0), n_ev


def band_power(x, fs=16000, lo=50.0, hi=4000.0):
    X = np.abs(np.fft.rfft((x - x.mean()) * np.hanning(len(x)))) ** 2
    f = np.fft.rfftfreq(len(x), 1.0 / fs)
    return float(X[(f >= lo) & (f <= hi)].sum())


def drone_segments(files, cache, L, fs=16000, within_db=6.0, max_per_file=None, rng=None):
    """1-window audio segments at a recording's closest approach (windows within
    `within_db` of its loudest window)."""
    segs = []
    for f in files:
        x, _ = load(f)
        _, tw, lev = cache.get(f)
        ts = tw[lev >= lev.max() - within_db]
        if max_per_file and len(ts) > max_per_file:
            ts = rng.choice(ts, max_per_file, replace=False)
        for ti in ts:
            s0 = int(round(ti * fs))
            if s0 + L <= len(x):
                segs.append(x[s0:s0 + L])
    return segs


def noise_segments(files, L):
    out = []
    for f in files:
        x, _ = load(f)
        for s0 in range(0, len(x) - L + 1, L):
            out.append(x[s0:s0 + L])
    return out


def snr_curve(model, th, Vn, Vmix, hi, th_h, n_seg, n_noise, pairs):
    pn = model.predict_proba(Vn)[:, 1]
    c = {"snr_db": SNRS, "pd": [], "pd_harmonicity_baseline": [], "fa_noise_only": float((pn > th).mean()),
         "fa_noise_only_baseline": float((Vn[:, hi] > th_h).mean()), "n_drone_segments": n_seg,
         "n_noise_segments": n_noise, "pairs": pairs}
    for snr in SNRS:
        pm = model.predict_proba(Vmix[snr])[:, 1]
        c["pd"].append(float((pm > th).mean()))
        c["pd_harmonicity_baseline"].append(float((Vmix[snr][:, hi] > th_h).mean()))
        print(f"   SNR {snr:+4d} dB: Pd {c['pd'][-1]:.3f}   (harmonicity baseline {c['pd_harmonicity_baseline'][-1]:.3f})")
    print(f"   noise alone flagged: {c['fa_noise_only']:.3f} (baseline {c['fa_noise_only_baseline']:.3f})")
    return c


def mix(d, nz, snr):
    gain = np.sqrt(band_power(nz) / max(band_power(d), 1e-20) * 10 ** (snr / 10.0))
    return nz + gain * d


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--dads", default=os.path.join(ROOT, "dataset", "DADS", "dev"))
    ap.add_argument("--salford", default=os.path.join(ROOT, "dataset", "salford", "wav"))
    ap.add_argument("--esc50", default=os.path.join(ROOT, "dataset", "esc50", "ESC-50"))
    ap.add_argument("--out", default=os.path.join(ROOT, "models", "validation"))
    ap.add_argument("--fig", default=os.path.join(HERE, "validation_fig"))
    ap.add_argument("--cache", default=os.path.join(ROOT, "build", "feature_cache"))
    ap.add_argument("--skip-snr", action="store_true")
    ap.add_argument("--snr-pairs", type=int, default=3, help="noise segments per drone segment and SNR")
    ap.add_argument("--no-augment", action="store_true",
                    help="skip experiment 5 (training with drones mixed into noise at -5..+20 dB)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.fig, exist_ok=True)
    t0 = time.time()
    rng = np.random.default_rng(0)

    ex = FeatureExtractor(FeatureConfig())
    cache = FeatureCache(ex, a.cache)
    ws = WindowSet()
    print("Loading features ...")
    add_dads(ws, cache, a.dads)
    if os.path.isdir(a.salford):
        add_salford(ws, cache, a.salford)
    have_esc = os.path.isdir(os.path.join(a.esc50, "audio"))
    if have_esc:
        add_esc50(ws, cache, a.esc50)
    else:
        print("  ESC-50 not found - hard-negative tests skipped")
    X, y, g, src, kind, files, t = ws.arrays()
    hi = harm_index(ex)
    R = {"fa_target": FA}

    # ============================================================ 1. held-out test
    tg = test_groups(g, src)
    is_te = np.array([x in tg for x in g])
    with open(os.path.join(a.out, "test_split.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "source", "label", "windows"])
        for grp in sorted(tg):
            m = g == grp
            w.writerow([grp, src[m][0], int(y[m][0]), int(m.sum())])
    tr = ~is_te
    print(f"\n1. Held-out test: {is_te.sum()} test windows ({len(tg)} groups), {tr.sum()} training windows")
    for s in np.unique(src):
        m = src == s
        print(f"   {s:8s} train {int((m & tr).sum()):6d} (drone {int((m & tr & (y == 1)).sum())})   "
              f"test {int((m & is_te).sum()):6d} (drone {int((m & is_te & (y == 1)).sum())})")
    th, oof = cv_threshold(X[tr], y[tr], g[tr])
    th_h = metrics.threshold_at_fa(y[tr], X[tr, hi], FA)
    model = make_rf().fit(X[tr], y[tr])
    p = model.predict_proba(X)[:, 1]
    yt, pt = y[is_te], p[is_te]
    test = {"threshold": th, "cv_on_training": metrics.summary(y[tr], oof),
            "test": metrics.summary(yt, pt),
            "test_pd_at_threshold": float((pt[yt == 1] > th).mean()),
            "test_fa_at_threshold": float((pt[yt == 0] > th).mean()),
            "baseline_harmonicity_test": metrics.summary(yt, X[is_te, hi]),
            "per_source": {}}
    for s in np.unique(src[is_te]):
        for lab in (0, 1):
            m = is_te & (src == s) & (y == lab)
            if m.any():
                test["per_source"][f"{s} {'drone' if lab else 'no-drone'}"] = {
                    "windows": int(m.sum()), "flagged": float((p[m] > th).mean())}
    print(f"   threshold (from training CV at {FA:.0%} FA) {th:.3f}")
    print(metrics.fmt("training CV (out-of-fold)", test["cv_on_training"]))
    print(metrics.fmt("HELD-OUT TEST", test["test"]))
    print(metrics.fmt("held-out, harmonicity baseline", test["baseline_harmonicity_test"]))
    print(f"   at the training threshold: Pd {test['test_pd_at_threshold']:.3f}, "
          f"FA {test['test_fa_at_threshold']:.3f}")
    for k, v in test["per_source"].items():
        print(f"     {k:22s} {v['windows']:6d} windows, flagged {v['flagged']:.3f}")
    R["heldout"] = test

    # ============================================================ 2. cross-dataset
    print("\n2. Cross-dataset")
    cross = {}

    def cross_run(name, mtr, mte):
        th_c, _ = cv_threshold(X[mtr], y[mtr], g[mtr])
        m = make_rf().fit(X[mtr], y[mtr])
        pc = m.predict_proba(X[mte])[:, 1]
        yc = y[mte]
        r = {"train_windows": int(mtr.sum()), "test_windows": int(mte.sum()), "threshold": th_c,
             "test": metrics.summary(yc, pc)}
        if (yc == 1).any():
            r["pd_at_threshold"] = float((pc[yc == 1] > th_c).mean())
        if (yc == 0).any():
            r["fa_at_threshold"] = float((pc[yc == 0] > th_c).mean())
        cross[name] = r
        print(f"   {name}: train {r['train_windows']} windows, test {r['test_windows']}")
        print(metrics.fmt("  test", r["test"]))
        print(f"     at the training threshold {th_c:.3f}: Pd {r.get('pd_at_threshold', float('nan')):.3f}, "
              f"FA {r.get('fa_at_threshold', float('nan')):.3f}")

    dads = src == "DADS"
    if (src == "Salford").any():
        cross_run("train DADS -> test Salford + ESC-50" if have_esc else "train DADS -> test Salford",
                  dads, ~dads)
    if have_esc and (src == "Salford").any():
        cross_run("train Salford + ESC-50 -> test DADS", ~dads, dads)
    R["cross_dataset"] = cross

    # ============================================================ 3. false alarms per hour
    print("\n3. False alarms per hour (held-out no-drone audio, events = merged windows)")
    neg = is_te & (y == 0)
    dur = {}
    for f in np.unique(files[neg]):
        m = files == f
        dur[f] = float(t[m].max() + 1.0)
    hours = sum(dur.values()) / 3600.0
    fa = {"hours": hours, "files": len(dur)}
    sweep = []
    pos_te = is_te & (y == 1)
    for q in np.linspace(0.05, 0.95, 37):
        r_h, n_ev = per_hour(p[neg], q, files[neg], t[neg], dur)
        sweep.append({"threshold": float(q), "alarms_per_hour": r_h,
                      "pd_window": float((p[pos_te] > q).mean())})
    fa["sweep"] = sweep
    fa["at_threshold"], fa["events_at_threshold"] = per_hour(p[neg], th, files[neg], t[neg], dur)
    print(f"   {hours * 60:.1f} min of held-out no-drone audio in {len(dur)} files")
    print(f"   at the training threshold {th:.3f}: {fa['events_at_threshold']} alarm events "
          f"= {fa['at_threshold']:.0f} per hour")
    for target in (60, 10, 1):
        ok = [s for s in sweep if s["alarms_per_hour"] <= target]
        if ok:
            s = ok[0]
            print(f"   <= {target:3d} alarms/hour needs threshold {s['threshold']:.2f}: "
                  f"held-out drone windows detected {s['pd_window']:.3f}")
    # per ESC-50 class (all held-out ESC-50 clips)
    if have_esc:
        cls = {}
        for c in np.unique(kind[neg & (src == "ESC-50")]):
            m = neg & (src == "ESC-50") & (kind == c)
            cls[c] = {"windows": int(m.sum()), "flagged": float((p[m] > th).mean())}
        fa["esc50_classes"] = dict(sorted(cls.items(), key=lambda kv: -kv[1]["flagged"]))
        top = list(fa["esc50_classes"].items())[:8]
        print("   ESC-50 classes most often flagged (held-out windows):")
        for c, v in top:
            print(f"     {c:20s} {v['flagged']:.2f} of {v['windows']} windows")
    R["false_alarms"] = fa

    # ============================================================ 4. Pd vs SNR
    L = ex.cfg.n_fft + int(round(ex.cfg.win_s * ex.cfg.fs / ex.cfg.hop) - 1) * ex.cfg.hop   # one window
    snr_test = None
    if not a.skip_snr:
        print("\n4. Detection vs SNR (held-out drones mixed into held-out no-drone audio)")
        segs = drone_segments(np.unique(files[pos_te & (src == "Salford")]), cache, L)
        noise = noise_segments(np.unique(files[neg]), L)
        print(f"   {len(segs)} drone segments (closest approach), {len(noise)} noise segments of {L / 16000:.2f} s")
        pairs = {snr: [(i, k) for i in range(len(segs))
                       for k in rng.choice(len(noise), size=min(a.snr_pairs, len(noise)), replace=False)]
                 for snr in SNRS}
        Vn = np.stack([ex.windows(nz)[0][0] for nz in noise])
        Vmix = {snr: np.stack([ex.windows(mix(segs[i], noise[k], snr))[0][0] for i, k in pairs[snr]]) for snr in SNRS}
        snr_test = (Vn, Vmix)
        R["pd_vs_snr"] = snr_curve(model, th, Vn, Vmix, hi, th_h, len(segs), len(noise), a.snr_pairs)

    # ============================================================ 5. SNR augmentation
    if not a.no_augment:
        print("\n5. Training with drones mixed into noise (SNR -5 ... +20 dB), same held-out test")
        tr_pos = tr & (y == 1) & ((src == "Salford") | (kind == "drone_long"))
        tr_neg = tr & (y == 0)
        segs_tr, grp_tr = [], []
        for f in np.unique(files[tr_pos]):
            sg = drone_segments([f], cache, L, max_per_file=40, rng=rng)
            segs_tr += sg
            grp_tr += [g[files == f][0]] * len(sg)
        noise_tr = noise_segments(np.unique(files[tr_neg]), L)
        Va, ga = [], []
        for d, grp in zip(segs_tr, grp_tr):
            for _ in range(2):
                nz = noise_tr[rng.integers(len(noise_tr))]
                Va.append(ex.windows(mix(d, nz, rng.uniform(-5.0, 20.0)))[0][0])
                ga.append(grp)
        Va = np.stack(Va)
        print(f"   {len(Va)} mixed drone windows added to the {int(tr.sum())} training windows")
        Xa = np.concatenate([X[tr], Va])
        ya = np.concatenate([y[tr], np.ones(len(Va), int)])
        gtr = np.concatenate([g[tr], np.array(ga)])
        th_a, oof_a = cv_threshold(Xa, ya, gtr)
        model_a = make_rf().fit(Xa, ya)
        pa = model_a.predict_proba(X)[:, 1]
        aug = {"threshold": th_a, "added_windows": int(len(Va)), "cv_on_training": metrics.summary(ya, oof_a),
               "test": metrics.summary(y[is_te], pa[is_te]),
               "test_pd_at_threshold": float((pa[pos_te] > th_a).mean()),
               "test_fa_at_threshold": float((pa[neg] > th_a).mean())}
        aug["alarms_per_hour"], _ = per_hour(pa[neg], th_a, files[neg], t[neg], dur)
        print(metrics.fmt("HELD-OUT TEST (augmented)", aug["test"]))
        print(f"   at its training threshold {th_a:.3f}: Pd {aug['test_pd_at_threshold']:.3f}, "
              f"FA {aug['test_fa_at_threshold']:.3f}, {aug['alarms_per_hour']:.0f} alarms per hour")
        aug["sweep"] = [{"threshold": float(q), "alarms_per_hour": per_hour(pa[neg], q, files[neg], t[neg], dur)[0],
                         "pd_window": float((pa[pos_te] > q).mean())} for q in np.linspace(0.05, 0.95, 37)]
        for target in (60, 10):
            ok = [s_ for s_ in aug["sweep"] if s_["alarms_per_hour"] <= target]
            if ok:
                print(f"   <= {target:3d} alarms/hour: held-out drone windows detected {ok[0]['pd_window']:.3f}")
        if snr_test is not None:
            aug["pd_vs_snr"] = snr_curve(model_a, th_a, snr_test[0], snr_test[1], hi, th_h,
                                         R["pd_vs_snr"]["n_drone_segments"], R["pd_vs_snr"]["n_noise_segments"],
                                         a.snr_pairs)
        R["augmented"] = aug

    with open(os.path.join(a.out, "validation.json"), "w") as f:
        json.dump(R, f, indent=1)
    figures(R, a.fig)
    print(f"\nSaved {os.path.join(a.out, 'validation.json')} and figures in {a.fig}  ({time.time() - t0:.0f} s)")


# ------------------------------------------------------------------ figures
def figures(R, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    BLUE, ORANGE, GREY = "#2a6fdb", "#e8833a", "#8a8f98"

    def style(ax):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.25, lw=0.6)

    if "pd_vs_snr" in R:
        c = R["pd_vs_snr"]
        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        ax.plot(c["snr_db"], c["pd"], "o-", color=BLUE, lw=1.8, label="detector (random forest)")
        if "augmented" in R and "pd_vs_snr" in R["augmented"]:
            ax.plot(c["snr_db"], R["augmented"]["pd_vs_snr"]["pd"], "^-", color="#3a9d5d", lw=1.8,
                    label="detector trained with mixed drones")
        ax.plot(c["snr_db"], c["pd_harmonicity_baseline"], "s--", color=ORANGE, lw=1.4, label="harmonicity baseline")
        ax.axhline(c["fa_noise_only"], color=GREY, lw=0.8, ls=":", label=f"noise alone flagged ({c['fa_noise_only']:.2f})")
        ax.set_xlabel("SNR, 50-4000 Hz (dB)")
        ax.set_ylabel("detection rate")
        ax.set_ylim(0, 1.02)
        ax.invert_xaxis()
        ax.set_title("Held-out drones mixed into held-out no-drone audio", fontsize=10)
        ax.legend(frameon=False, fontsize=8, loc="lower left")
        style(ax)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "pd_vs_snr.png"), dpi=130)
        plt.close(fig)

    s = R["false_alarms"]["sweep"]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ah = np.maximum([v["alarms_per_hour"] for v in s], 0.1)
    ax.plot(ah, [v["pd_window"] for v in s], "o-", color=BLUE, ms=3, label="detector (random forest)")
    th = R["heldout"]["threshold"]
    ax.plot([max(R["false_alarms"]["at_threshold"], 0.1)], [R["heldout"]["test_pd_at_threshold"]], "o",
            color=ORANGE, ms=7, label=f"training threshold {th:.2f}")
    if "augmented" in R:
        sa = R["augmented"]["sweep"]
        ax.plot(np.maximum([v["alarms_per_hour"] for v in sa], 0.1), [v["pd_window"] for v in sa], "^-",
                color="#3a9d5d", ms=3, label="trained with mixed drones")
    ax.set_xscale("log")
    floor = 3600.0 / (R["false_alarms"]["hours"] * 3600.0)
    ax.axvline(floor, color=GREY, lw=0.8, ls=":")
    ax.text(floor * 1.1, 0.32, "1 event in the\ntest audio", fontsize=7, color=GREY)
    ax.set_xlabel("alarm events per hour of held-out no-drone audio")
    ax.set_ylabel("held-out drone windows detected")
    ax.set_title("Operating curve: alarms per hour vs detection", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "alarms_per_hour.png"), dpi=130)
    plt.close(fig)

    if "esc50_classes" in R["false_alarms"]:
        cl = list(R["false_alarms"]["esc50_classes"].items())[:15][::-1]
        fig, ax = plt.subplots(figsize=(6.4, 4.4))
        ax.barh([c for c, _ in cl], [v["flagged"] for _, v in cl], color=BLUE)
        ax.set_xlabel("held-out windows flagged as drone")
        ax.set_title("ESC-50 classes most often taken for a drone", fontsize=10)
        ax.tick_params(axis="y", labelsize=8)
        style(ax)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "hard_negatives.png"), dpi=130)
        plt.close(fig)


if __name__ == "__main__":
    main()
