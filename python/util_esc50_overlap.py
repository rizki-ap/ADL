r"""
util_esc50_overlap.py - are any DADS no-drone clips copies of ESC-50 clips?

DADS's no-drone part is a mix of older datasets. If ESC-50 is used as extra or
test no-drone audio, a clip that is in both would sit on both sides of a
cross-dataset test. For every DADS no-drone clip (>= 1 s) this script
  1. finds the 5 most similar ESC-50 clips by a spectral fingerprint
     (24 log bands, 100 ms frames, Pearson correlation at the best offset), then
  2. confirms with the waveform: maximum normalised cross-correlation at 16 kHz.
A copy gives ~1.0; unrelated sounds give < 0.3 (median ~0.07).

Usage (from D:\GitHub\ADL; ~1 min):
    python python\util_esc50_overlap.py [--dads dataset\DADS\dev] [--esc50 dataset\esc50\ESC-50] [--min 0.9]
Matches are printed; add their ESC-50 src_file to ESC50_IN_DADS in da_det_data.py.
"""
import argparse
import csv
import os
import sys

import numpy as np
from scipy.signal import fftconvolve

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from da_det_audio import load  # noqa: E402

EDGES = np.geomspace(4, 800, 25).astype(int)          # FFT bins of 1600-point frames (10 Hz/bin)


def fingerprint(x):
    n = len(x) // 1600
    if n < 5:
        return None
    F = np.abs(np.fft.rfft(x[:n * 1600].reshape(n, 1600) * np.hanning(1600), axis=1)) ** 2
    return np.log(np.stack([F[:, a:b].sum(1) for a, b in zip(EDGES[:-1], EDGES[1:])], 1) + 1e-9)


def best_corr(a, B):
    """Best Pearson correlation of fingerprint a (n, 24) against each of B (k, m, 24)
    over all offsets of the shorter one inside the longer one."""
    n, m = len(a), B.shape[1]
    best = np.full(len(B), -1.0)
    if n <= m:
        av = (a - a.mean()).ravel()
        an = np.sqrt(av @ av) + 1e-12
        for o in range(m - n + 1):
            W = B[:, o:o + n].reshape(len(B), -1)
            W = W - W.mean(axis=1, keepdims=True)
            best = np.maximum(best, (W @ av) / (np.sqrt((W * W).sum(axis=1)) * an))
    else:
        W = B.reshape(len(B), -1)
        W = W - W.mean(axis=1, keepdims=True)
        wn = np.sqrt((W * W).sum(axis=1)) + 1e-12
        for o in range(n - m + 1):
            av = a[o:o + m].ravel()
            av = av - av.mean()
            best = np.maximum(best, (W @ av) / (wn * (np.sqrt(av @ av) + 1e-12)))
    return best


def wave_xcorr(a, b):
    if len(a) > len(b):
        a, b = b, a
    a = a[:4 * 16000] - a[:4 * 16000].mean()
    c = fftconvolve(b, a[::-1], "valid")
    cs = np.concatenate([[0.0], np.cumsum(b * b)])
    e2 = np.maximum(cs[len(a):] - cs[:-len(a)], 0.0)                  # energy of each b window
    ok = e2 > 1e-3 * np.median(e2) + 1e-12                            # skip (near-)silent windows
    if not ok.any():
        return 0.0
    na = np.sqrt((a * a).sum())
    r = np.where(ok, np.abs(c) / (na * np.sqrt(e2) + 1e-12), 0.0)
    best = 0.0
    for i in np.argsort(r)[-5:]:                  # recompute the best few exactly (the running
        w = b[i:i + len(a)]                        # sum loses precision in quiet stretches)
        best = max(best, abs(float(w @ a)) / (na * np.sqrt(float(w @ w)) + 1e-12))
    return best


def main():
    ap = argparse.ArgumentParser(description="Find DADS no-drone clips that are copies of ESC-50 clips")
    ap.add_argument("--dads", default=os.path.join(ROOT, "dataset", "DADS", "dev"))
    ap.add_argument("--esc50", default=os.path.join(ROOT, "dataset", "esc50", "ESC-50"))
    ap.add_argument("--min", type=float, default=0.9, help="waveform correlation that counts as a copy")
    a = ap.parse_args()
    meta = list(csv.DictReader(open(os.path.join(a.esc50, "meta", "esc50.csv"), newline="")))
    print(f"Loading {len(meta)} ESC-50 clips ...")
    wav = [load(os.path.join(a.esc50, "audio", r["filename"]))[0] for r in meta]
    fps = [fingerprint(x) for x in wav]
    m = min(len(f) for f in fps if f is not None)
    ok = [i for i, f in enumerate(fps) if f is not None]
    B = np.stack([fps[i][:m] for i in ok])
    rows = [r for r in csv.DictReader(open(os.path.join(a.dads, "dev_metadata.csv"), newline="")) if r["label"] == "0"]
    print(f"Comparing {len(rows)} DADS no-drone clips ...")
    res = []
    for r in rows:
        x, _ = load(os.path.join(a.dads, r["file"]))
        f = fingerprint(x)
        if f is None or len(x) < 16000:
            continue
        cand = np.argsort(best_corr(f, B))[::-1][:5]
        w, j = max((wave_xcorr(x, wav[ok[c]]), ok[c]) for c in cand)
        res.append((w, r["file"], meta[j]))
    res.sort(key=lambda v: -v[0])
    c = np.array([v[0] for v in res])
    print(f"\n{len(res)} clips checked; waveform correlation median {np.median(c):.3f}")
    print(f"copies (>= {a.min}): {(c >= a.min).sum()}")
    for w, fn, mr in res[:8]:
        flag = "COPY" if w >= a.min else ""
        print(f"  {w:.3f}  {fn:28s} {mr['filename']:22s} {mr['category']:16s} src_file {mr['src_file']}  {flag}")


if __name__ == "__main__":
    main()
