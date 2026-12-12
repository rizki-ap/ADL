r"""
da_det_train.py - train and evaluate the ADL drone detector (Python reference).

The detector is ONE model: a random forest on 116 level-independent window
features (log-mel, MFCC, harmonicity, f0 stability, spectral shape). Its
decision is p(drone) > threshold, the same in da_det_detect.py and on the FPGA's ARM.
For comparison the script also scores a harmonicity-only BASELINE (a threshold
on the window's mean harmonicity). The saved files keep the keys "stage1_*"
(baseline) and "stage2_*" (detector) for compatibility, but it is not a gate in front of the
forest: as a gate it removes only about a third of the noise windows
(python/report.md, section 4.1); harmonicity is used as a forest feature instead.

Evaluation is recording-grouped cross-validation: all windows of one recording
stay together in either the training or the test fold, so the scores are not
inflated by near-duplicate slices (see EchoHawk, Shulman 2026).

Usage (PowerShell, from D:\GitHub\ADL):
    python -m pip install -U numpy scipy scikit-learn joblib matplotlib
    python python\da_det_train.py                    # DADS dev + Salford, 5-fold CV, then train + save
    python python\da_det_train.py --no-salford       # without Salford
    python python\da_det_train.py --no-esc50         # without ESC-50 (used if dataset\esc50\ESC-50 exists)
    python python\da_det_train.py --trees 32 --depth 8   # smaller forest (FPGA budget)

Output:
    models\detector_rf.joblib      trained stage-2 model + config + thresholds
    models\detector_report.json    cross-validation results
    models\detector_oof.npz        out-of-fold scores (for da_det_report_figures.py)
    build\feature_cache\           cached features (delete to recompute)
"""

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from da_det_data import FeatureCache, WindowSet, add_dads, add_esc50, add_salford  # noqa: E402
from da_det_features import FeatureConfig, FeatureExtractor, harm_index  # noqa: E402
import da_det_metrics as metrics  # noqa: E402

try:
    import joblib
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedGroupKFold
except ImportError:
    sys.exit("Run:  python -m pip install -U numpy scipy scikit-learn joblib matplotlib")


def forest_size(rf):
    nodes = sum(e.tree_.node_count for e in rf.estimators_)
    depth = max(e.tree_.max_depth for e in rf.estimators_)
    # per node in hardware: feature index (1 B) + 16-bit threshold (2 B) + child/leaf (2 B)
    return nodes, depth, nodes * 5


def make_rf(args, seed=0):
    return RandomForestClassifier(n_estimators=args.trees, max_depth=args.depth, min_samples_leaf=5,
                                  max_features="sqrt", class_weight="balanced_subsample",
                                  n_jobs=-1, random_state=seed)


def main():
    ap = argparse.ArgumentParser(description="Train / evaluate the ADL drone detector")
    ap.add_argument("--dads-dev", default=os.path.join(ROOT, "dataset", "DADS", "dev"))
    ap.add_argument("--salford", default=os.path.join(ROOT, "dataset", "salford", "wav"))
    ap.add_argument("--no-salford", action="store_true", help="do not use the Salford recordings")
    ap.add_argument("--esc50", default=os.path.join(ROOT, "dataset", "esc50", "ESC-50"))
    ap.add_argument("--no-esc50", action="store_true",
                    help="do not use ESC-50 as extra no-drone audio (used automatically if dataset\\esc50\\ESC-50 exists)")
    ap.add_argument("--salford-db", type=float, default=20.0,
                    help="Salford windows within this many dB of the file's loudest window count as drone")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--trees", type=int, default=64)
    ap.add_argument("--depth", type=int, default=10)
    ap.add_argument("--fa", type=float, default=0.05, help="false-alarm rate for the saved thresholds")
    ap.add_argument("--out", default=os.path.join(ROOT, "models"))
    ap.add_argument("--cache", default=os.path.join(ROOT, "build", "feature_cache"))
    args = ap.parse_args()

    ex = FeatureExtractor(FeatureConfig())
    cache = FeatureCache(ex, args.cache)
    ws = WindowSet()
    t0 = time.time()
    print("Extracting features (cached after the first run) ...")
    if not os.path.isdir(args.dads_dev):
        sys.exit(f"{args.dads_dev} not found")
    add_dads(ws, cache, args.dads_dev)
    if not args.no_salford and os.path.isdir(args.salford):
        add_salford(ws, cache, args.salford, within_db=args.salford_db)
    if not args.no_esc50 and os.path.isdir(os.path.join(args.esc50, "audio")):
        add_esc50(ws, cache, args.esc50)
    X, y, g, src, kind, files, _ = ws.arrays()
    print(f"{len(y)} windows ({(y == 1).sum()} drone, {(y == 0).sum()} no-drone) from "
          f"{len(np.unique(g))} recordings, {X.shape[1]} features, {time.time() - t0:.0f} s")
    for s in np.unique(src):
        kinds = np.unique(kind[src == s])
        if len(kinds) > 6:                      # ESC-50: one line, not 50
            m = src == s
            print(f"    {s:<8} {len(kinds)} classes {m.sum():>6} windows  {len(np.unique(g[m])):>4} recordings")
            continue
        for k in kinds:
            m = (src == s) & (kind == k)
            print(f"    {s:<8} {k:<12} {m.sum():>6} windows  {len(np.unique(g[m])):>4} recordings")

    # ---------------------------------------------------------- grouped CV
    hi = harm_index(ex)
    s1 = X[:, hi]                                  # stage 1 score
    s2 = np.zeros(len(y))                          # stage 2 out-of-fold probability
    cv = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=0)
    for k, (tr, te) in enumerate(cv.split(X, y, g)):
        rf = make_rf(args, k).fit(X[tr], y[tr])
        s2[te] = rf.predict_proba(X[te])[:, 1]
        print(f"  fold {k + 1}/{args.folds}: train {len(tr)}, test {len(te)} windows")

    print("\nRecording-grouped cross-validation (out-of-fold, all windows):")
    rep = {"stage1_harmonicity": metrics.summary(y, s1), "stage2_random_forest": metrics.summary(y, s2)}
    print(metrics.fmt("baseline: harmonicity only", rep["stage1_harmonicity"]))
    print(metrics.fmt("DETECTOR: random forest", rep["stage2_random_forest"]))

    # detection rate per drone source at the threshold for the chosen false-alarm rate
    th1 = metrics.threshold_at_fa(y, s1, args.fa)
    th2 = metrics.threshold_at_fa(y, s2, args.fa)
    print(f"\nDetection rate per source at {100 * args.fa:.0f} % false alarms "
          f"(thresholds: baseline {th1:.2f} dB, detector {th2:.3f}):")
    per = {}
    for s in np.unique(src):
        for kk in np.unique(kind[(src == s) & (y == 1)]):
            m = (src == s) & (kind == kk) & (y == 1)
            per[f"{s}/{kk}"] = {"windows": int(m.sum()), "stage1": float((s1[m] > th1).mean()),
                                "stage2": float((s2[m] > th2).mean())}
            print(f"  {s + '/' + kk:<22} {m.sum():>6} windows   baseline {per[f'{s}/{kk}']['stage1']:.3f}"
                  f"   detector {per[f'{s}/{kk}']['stage2']:.3f}")
    rep["per_source_detection_rate"] = per
    rep["fa_target"] = args.fa

    if (src == "Salford").any():
        m = src == "DADS"
        rep["stage2_dads_only"] = metrics.summary(y[m], s2[m])
        print("\nDADS windows only (checks that Salford does not carry the result):")
        print(metrics.fmt("DETECTOR, DADS windows only", rep["stage2_dads_only"]))

    # ---------------------------------------------------------- final model
    rf = make_rf(args).fit(X, y)
    nodes, depth, nbytes = forest_size(rf)
    names = ex.window_names()
    imp = sorted(zip(rf.feature_importances_, names), reverse=True)[:15]
    print(f"\nFinal forest: {args.trees} trees, max depth {depth}, {nodes} nodes "
          f"(~{nbytes / 1024:.0f} KB as fixed-point tables)")
    print("Most important features: " + ", ".join(f"{n} ({v:.3f})" for v, n in imp[:10]))

    os.makedirs(args.out, exist_ok=True)
    model_path = os.path.join(args.out, "detector_rf.joblib")
    joblib.dump({"model": rf, "feature_config": ex.cfg.to_dict(), "feature_names": names,
                 "stage1_index": hi, "stage1_threshold_db": th1, "stage2_threshold": th2,
                 "fa_target": args.fa}, model_path)
    rep.update({"windows": int(len(y)), "recordings": int(len(np.unique(g))),
                "forest": {"trees": args.trees, "max_depth": depth, "nodes": nodes, "bytes_est": nbytes},
                "top_features": [[n, float(v)] for v, n in imp], "feature_config": ex.cfg.to_dict()})
    np.savez_compressed(os.path.join(args.out, "detector_oof.npz"), y=y, s1=s1, s2=s2, src=src, kind=kind,
                        group=g, th1=th1, th2=th2, fa=args.fa)
    with open(os.path.join(args.out, "detector_report.json"), "w") as f:
        json.dump(rep, f, indent=2)
    print(f"\nSaved {model_path}\n      {os.path.join(args.out, 'detector_report.json')}")


if __name__ == "__main__":
    main()
