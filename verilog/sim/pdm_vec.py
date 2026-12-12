#!/usr/bin/env python3
"""pdm_vec.py - live-path test vectors (two PDM microphones) and the check.

    python3 pdm_vec.py make  <wav0> <wav1> <seconds> <mic> <prefix>
        -> <prefix>_pdm0.hex, _pdm1.hex (one bit per line, 3.072 MHz)
    python3 pdm_vec.py check <prefix> <mic>
        compares <prefix>_dec.txt (decimated samples from the RTL) with the model,
        then the records <prefix>_rtl.txt with the model run on the same samples.
The bit streams come from a 2nd-order sigma-delta modulator (test stimulus).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "model"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
import adl_model as M  # noqa: E402


def mix(a, b, mic):
    return a if mic == 0 else b if mic == 1 else (a + b) >> 1


def make(w0, w1, seconds, mic, prefix):
    from da_det_audio import load
    n = int(float(seconds) * 16000)
    sig = []
    for w, g in ((w0, 0.25), (w1, 0.25)):
        x, _ = load(w)
        x = np.resize(x, n)
        sig.append(g * x / (np.abs(x).max() + 1e-12))
    for ch, x in enumerate(sig):
        bits = M.pdm_bits(x, seed=ch)
        with open(f"{prefix}_pdm{ch}.hex", "w") as f:
            f.write("\n".join(str(int(b)) for b in bits) + "\n")
    print(f"{prefix}: {len(bits)} PDM bits per channel ({seconds} s)")


def check(prefix, mic):
    b = [np.loadtxt(f"{prefix}_pdm{ch}.hex", dtype=np.int64) for ch in (0, 1)]
    d = [M.pdm_decimate(x) for x in b]
    rtl = np.loadtxt(f"{prefix}_dec.txt", dtype=str, ndmin=2)
    r = np.array([[int(v, 16) for v in row] for row in rtl], np.int64)
    r = np.where(r >= 32768, r - 65536, r)
    n = len(r)
    bad = int((r[:, 0] != d[0][:n]).sum() + (r[:, 1] != d[1][:n]).sum())
    print(f"decimator: {n} RTL samples per channel, {bad} differ from the model")
    ref = d[0][:n].astype(float)
    print(f"  ch0 level {20 * np.log10(np.sqrt(np.mean(ref ** 2)) / 32768 + 1e-12):.1f} dBFS")
    x = mix(d[0][:n], d[1][:n], int(mic))
    exp = M.feat_records(M.dcblock(x))
    got = M.read_dump(prefix + "_rtl.txt")
    ok = M.compare(exp, got, os.path.basename(prefix) + " records") and bad == 0
    print("PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(*sys.argv[2:7])
    else:
        sys.exit(0 if check(sys.argv[2], sys.argv[3]) else 1)
