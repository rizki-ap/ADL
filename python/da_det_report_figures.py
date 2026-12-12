r"""
da_det_report_figures.py - draw the figures used in python\report.md.

Run after da_det_train.py and da_det_train_classifier.py (they save the out-of-fold
scores in models\). Usage, from D:\GitHub\ADL:
    python python\da_det_report_figures.py
    python python\da_det_report_figures.py --out python\report_fig
"""

import argparse
import os
import sys

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BLUE, ORANGE, GREY, GREEN = "#2a6fdb", "#e8833a", "#8a8f98", "#3a9d5d"


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25, lw=0.6)


def roc(out, d):
    y, s1, s2, src = d["y"], d["s1"], d["s2"], d["src"]
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    curves = [("stage 2  random forest", y, s2, BLUE, "-"),
              ("stage 1  harmonicity", y, s1, ORANGE, "-")]
    if (src == "Salford").any():
        m = src == "DADS"
        curves.insert(1, ("stage 2, DADS windows only", y[m], s2[m], BLUE, "--"))
    for name, yy, ss, col, ls in curves:
        fa, pd, _ = roc_curve(yy, ss)
        ax.plot(np.maximum(fa, 1e-4), pd, color=col, ls=ls, lw=1.8, label=name)
    ax.axvline(float(d["fa"]), color=GREY, lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.set_xlim(1e-3, 1)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("false-alarm rate (no-drone windows flagged)")
    ax.set_ylabel("detection rate Pd")
    ax.set_title("Detector ROC, recording-grouped cross-validation", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "roc.png"), dpi=130)
    plt.close(fig)


def per_source(out, d):
    y, s1, s2, src, kind = d["y"], d["s1"], d["s2"], d["src"], d["kind"]
    th1, th2 = float(d["th1"]), float(d["th2"])
    labels, r1, r2 = [], [], []
    for s in np.unique(src):
        for k in np.unique(kind[(src == s) & (y == 1)]):
            m = (src == s) & (kind == k) & (y == 1)
            labels.append(f"{s}\n{k}")
            r1.append((s1[m] > th1).mean())
            r2.append((s2[m] > th2).mean())
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.bar(x - 0.2, r1, 0.4, color=ORANGE, label="stage 1")
    ax.bar(x + 0.2, r2, 0.4, color=BLUE, label="stage 2")
    for xi, v in zip(x, r2):
        ax.text(xi + 0.2, v + 0.01, f"{v:.2f}", ha="center", fontsize=7)
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylim(0, 1.2)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_ylabel("detection rate")
    ax.set_title(f"Detection rate per drone source at {100 * float(d['fa']):.0f} % false alarms", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
    style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "per_source.png"), dpi=130)
    plt.close(fig)


def harm_hist(out, d):
    y, s1 = d["y"], d["s1"]
    bins = np.linspace(np.percentile(s1, 0.5), np.percentile(s1, 99.5), 50)
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.hist(s1[y == 0], bins, density=True, color=GREY, alpha=0.7, label="no drone")
    ax.hist(s1[y == 1], bins, density=True, color=ORANGE, alpha=0.6, label="drone")
    ax.axvline(float(d["th1"]), color="k", lw=0.8, ls="--", label=f"5 % FA threshold {float(d['th1']):.1f} dB")
    ax.set_xlabel("window harmonicity (dB above local spectral floor)")
    ax.set_ylabel("density")
    ax.set_title("Stage 1 score distribution", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "harmonicity_hist.png"), dpi=130)
    plt.close(fig)


def importance(out, model_path):
    m = joblib.load(model_path)
    imp = m["model"].feature_importances_
    names = np.array(m["feature_names"])
    o = np.argsort(imp)[::-1][:15][::-1]
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.barh(names[o], imp[o], color=BLUE)
    ax.set_xlabel("importance (mean decrease in impurity)")
    ax.set_title("Stage 2: 15 most important window features", fontsize=10)
    ax.tick_params(axis="y", labelsize=8)
    style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "feature_importance.png"), dpi=130)
    plt.close(fig)


def confusion(out, c):
    y, pred, classes = c["y"], c["pred"], list(c["classes"])
    n = len(classes)
    cm = np.zeros((n, n), int)
    for a, b in zip(y, pred):
        cm[a, b] += 1
    rate = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    ax.imshow(rate, cmap="Blues", vmin=0, vmax=1)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{rate[i, j]:.2f}\n({cm[i, j]})", ha="center", va="center", fontsize=8,
                    color="white" if rate[i, j] > 0.6 else "black")
    ax.set_xticks(range(n), classes)
    ax.set_yticks(range(n), classes)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Drone type, event-grouped CV (window level)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "confusion.png"), dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Draw the report figures")
    ap.add_argument("--models", default=os.path.join(ROOT, "models"))
    ap.add_argument("--out", default=os.path.join(ROOT, "python", "report_fig"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    det = os.path.join(a.models, "detector_oof.npz")
    if not os.path.exists(det):
        sys.exit(f"{det} not found - run python\\da_det_train.py first")
    d = np.load(det, allow_pickle=False)
    roc(a.out, d)
    per_source(a.out, d)
    harm_hist(a.out, d)
    importance(a.out, os.path.join(a.models, "detector_rf.joblib"))
    cls = os.path.join(a.models, "classifier_oof.npz")
    if os.path.exists(cls):
        confusion(a.out, np.load(cls, allow_pickle=False))
    print(f"Figures saved in {a.out}")


if __name__ == "__main__":
    main()
