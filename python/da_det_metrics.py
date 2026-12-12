"""Detection metrics: ROC-AUC and probability of detection at fixed false-alarm rates."""

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def pd_at_fa(y, score, fa):
    fpr, tpr, _ = roc_curve(y, score)
    return float(np.interp(fa, fpr, tpr))


def threshold_at_fa(y, score, fa):
    """Score threshold whose false-alarm rate on the negatives is about `fa`."""
    neg = np.sort(score[y == 0])
    if len(neg) == 0:
        return float("inf")
    return float(np.quantile(neg, 1.0 - fa))


def summary(y, score):
    if len(np.unique(y)) < 2:
        return {"n": int(len(y))}
    return {"n": int(len(y)), "auc": float(roc_auc_score(y, score)),
            "pd@1%": pd_at_fa(y, score, 0.01), "pd@5%": pd_at_fa(y, score, 0.05),
            "pd@10%": pd_at_fa(y, score, 0.10)}


def fmt(name, s):
    if "auc" not in s:
        return f"  {name:<34} n={s['n']}"
    return (f"  {name:<34} n={s['n']:>6}  AUC {s['auc']:.3f}  "
            f"Pd@1%FA {s['pd@1%']:.3f}  Pd@5%FA {s['pd@5%']:.3f}  Pd@10%FA {s['pd@10%']:.3f}")
