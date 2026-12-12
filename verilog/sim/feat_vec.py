#!/usr/bin/env python3
"""feat_vec.py - test vectors for tb_adl_feat / tb_adl_mm and the RTL check.

    python3 feat_vec.py make  <wav> <seconds> <prefix>   -> <prefix>_in.hex, <prefix>_exp.txt
    python3 feat_vec.py synth <prefix>                    -> edge cases (silence, 1 LSB, full scale, clipping)
    python3 feat_vec.py check <prefix>                     -> compares <prefix>_rtl.txt with _exp.txt
The WAV is loaded like the Python reference (python/da_det_audio.py: mono, DC
removed, 16 kHz) and rounded to s16; the expected records come from the
bit-true model (dcblock + feat_records).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "model"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
import adl_model as M  # noqa: E402


def make(wav, seconds, prefix):
    from da_det_audio import load
    x, _ = load(wav)
    x = x[: int(float(seconds) * 16000)]
    s = np.clip(np.round(x * 32768), -32768, 32767).astype(np.int64)
    with open(prefix + "_in.hex", "w") as f:
        for v in s:
            f.write(f"{int(v) & 0xFFFF:04x}\n")
    rec = M.feat_records(M.dcblock(s))
    with open(prefix + "_exp.txt", "w") as f:
        for r in rec:
            f.write(" ".join(f"{int(v) & 0xFFFFFFFF:08x}" for v in r) + "\n")
    print(f"{prefix}: {len(s)} samples, {len(rec)} expected records")
    return len(s)


def synth(prefix):
    """Edge cases: silence, a tiny signal, full-scale square + tone, clipping."""
    fs = 16000
    t = np.arange(int(0.4 * fs)) / fs
    parts = [np.zeros(int(0.2 * fs)),
             np.round(1.5 * np.sin(2 * np.pi * 120 * t)),                     # +-1 LSB
             32767 * np.sign(np.sin(2 * np.pi * 97 * t)),                      # full-scale square
             40000 * np.sin(2 * np.pi * 180 * t) + 3000 * np.random.default_rng(0).standard_normal(len(t))]
    s = np.clip(np.concatenate(parts), -32768, 32767).astype(np.int64)
    s[100] = -32768
    with open(prefix + "_in.hex", "w") as f:
        for v in s:
            f.write(f"{int(v) & 0xFFFF:04x}\n")
    rec = M.feat_records(M.dcblock(s))
    with open(prefix + "_exp.txt", "w") as f:
        for r in rec:
            f.write(" ".join(f"{int(v) & 0xFFFFFFFF:08x}" for v in r) + "\n")
    print(f"{prefix}: {len(s)} samples, {len(rec)} expected records")


def check(prefix):
    exp = M.read_dump(prefix + "_exp.txt")
    rtl = M.read_dump(prefix + "_rtl.txt")
    ok = M.compare(exp, rtl, os.path.basename(prefix))
    print("PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(*sys.argv[2:5])
    elif sys.argv[1] == "synth":
        synth(sys.argv[2])
    else:
        sys.exit(0 if check(sys.argv[2]) else 1)
