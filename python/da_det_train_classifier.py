r"""
da_det_train_classifier.py - drone-type classification on the Salford recordings (first experiment).

Four classes: DJI Mini 3 Pro (3p), DJI FPV (Fp), DJI Matrice 300 (M3), Yuneec H520E (Yn).
Same features as the detector, random forest, cross-validated by *event*: all
nine microphones of one flight event stay together, so the test events are
flights the model has never heard.

The data are small (4 drones, 3-7 events each, one site, one day), so treat the
result as a feasibility check, not a performance claim.

Usage (from D:\GitHub\ADL):
    python python\da_det_train_classifier.py
    python python\da_det_train_classifier.py --mics 5         # centre microphone only
Output: models\classifier_rf.joblib, models\classifier_report.json
"""

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from da_det_data import SALFORD_DRONES, FeatureCache, WindowSet, add_salford  # noqa: E402
from da_det_features import FeatureConfig, FeatureExtractor  # noqa: E402

try:
    import joblib
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import classification_report, confusion_matrix, f1_score
    from sklearn.model_selection import StratifiedGroupKFold
except ImportError:
    sys.exit("Run:  python -m pip install -U numpy scipy scikit-learn joblib")


def main():
    ap = argparse.ArgumentParser(description="Salford drone-type classifier")
    ap.add_argument("--salford", default=os.path.join(ROOT, "dataset", "salford", "wav"))
    ap.add_argument("--salford-db", type=float, default=20.0)
    ap.add_argument("--mics", type=int, nargs="*", help="microphones to use (default all 9)")
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--trees", type=int, default=64)
    ap.add_argument("--depth", type=int, default=10)
    ap.add_argument("--out", default=os.path.join(ROOT, "models"))
    ap.add_argument("--cache", default=os.path.join(ROOT, "build", "feature_cache"))
    args = ap.parse_args()

    ex = FeatureExtractor(FeatureConfig())
    ws = WindowSet()
    add_salford(ws, FeatureCache(ex, args.cache), args.salford, within_db=args.salford_db, mics=args.mics)
    X, _, g, _, kind, _, _ = ws.arrays()
    classes = sorted(np.unique(kind))
    y = np.array([classes.index(k) for k in kind])
    print(f"{len(y)} windows from {len(np.unique(g))} events")
    for c in classes:
        m = kind == c
        print(f"  {c} {SALFORD_DRONES[c]:<22} {m.sum():>5} windows  {len(np.unique(g[m]))} events")

    pred = np.zeros(len(y), int)
    cv = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=0)
    for k, (tr, te) in enumerate(cv.split(X, y, g)):
        rf = RandomForestClassifier(n_estimators=args.trees, max_depth=args.depth, min_samples_leaf=5,
                                    class_weight="balanced_subsample", n_jobs=-1, random_state=k)
        pred[te] = rf.fit(X[tr], y[tr]).predict(X[te])

    names = [f"{c} {SALFORD_DRONES[c]}" for c in classes]
    print("\nEvent-grouped cross-validation (window level):")
    print(classification_report(y, pred, target_names=names, digits=3, zero_division=0))
    cm = confusion_matrix(y, pred)
    print("Confusion matrix (rows = true, columns = predicted):")
    print("        " + "  ".join(f"{c:>5}" for c in classes))
    for c, row in zip(classes, cm):
        print(f"  {c:>4}  " + "  ".join(f"{v:>5}" for v in row))

    # event-level vote: majority of the windows of each event
    ev_true, ev_pred = [], []
    for e in np.unique(g):
        m = g == e
        ev_true.append(y[m][0])
        ev_pred.append(np.bincount(pred[m], minlength=len(classes)).argmax())
    ev_acc = float(np.mean(np.array(ev_true) == np.array(ev_pred)))
    print(f"\nEvent-level accuracy (majority vote over each event's windows): {ev_acc:.3f} "
          f"({sum(np.array(ev_true) == np.array(ev_pred))}/{len(ev_true)} events)")

    rf = RandomForestClassifier(n_estimators=args.trees, max_depth=args.depth, min_samples_leaf=5,
                                class_weight="balanced_subsample", n_jobs=-1, random_state=0).fit(X, y)
    os.makedirs(args.out, exist_ok=True)
    joblib.dump({"model": rf, "classes": classes, "class_names": SALFORD_DRONES,
                 "feature_config": ex.cfg.to_dict(), "feature_names": ex.window_names()},
                os.path.join(args.out, "classifier_rf.joblib"))
    np.savez_compressed(os.path.join(args.out, "classifier_oof.npz"), y=y, pred=pred, group=g,
                        classes=np.array(classes))
    with open(os.path.join(args.out, "classifier_report.json"), "w") as f:
        json.dump({"classes": classes, "macro_f1": float(f1_score(y, pred, average="macro")),
                   "window_accuracy": float(np.mean(pred == y)), "event_accuracy": ev_acc,
                   "confusion": cm.tolist(), "events": int(len(np.unique(g))), "windows": int(len(y))},
                  f, indent=2)
    print(f"Saved {os.path.join(args.out, 'classifier_rf.joblib')}")


if __name__ == "__main__":
    main()
