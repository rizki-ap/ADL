#!/usr/bin/env python3
"""hps_check.py - the HPS program (software/adl_hps.c, --sim mode) against Python.

    python3 hps_check.py <adl_hps binary> <models dir> <wav> [<wav> ...]
For each WAV: bit-true model records -> (a) adl_hps --sim -> p(drone) per window,
(b) Python: records_to_frames -> da_det_features.py summarise -> the same forest.
Reports the largest probability difference and decision agreement.
"""
import os
import subprocess
import sys
import tempfile

import joblib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "model"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
import adl_model as M  # noqa: E402
from da_det_audio import load  # noqa: E402
from da_det_features import FeatureExtractor  # noqa: E402

exe, models = sys.argv[1], sys.argv[2]
det = joblib.load(os.path.join(models, "detector_rf.joblib"))
rf, th = det["model"], det["stage2_threshold"]
ex = FeatureExtractor()
allc, allp = [], []
for wav in sys.argv[3:]:
    x, _ = load(wav)
    s = np.clip(np.round(x * 32768), -32768, 32767).astype(np.int64)
    rec = M.feat_records(M.dcblock(s))
    with tempfile.TemporaryDirectory() as td:
        rf_txt, csv = os.path.join(td, "r.txt"), os.path.join(td, "o.csv")
        with open(rf_txt, "w") as f:
            for r in rec:
                f.write(" ".join(f"{int(v) & 0xFFFFFFFF:08x}" for v in r) + "\n")
        subprocess.run([exe, "--sim", rf_txt, "--csv", csv, "--quiet"], check=True, capture_output=True)
        pc = np.loadtxt(csv, delimiter=",", skiprows=1, ndmin=2)[:, 2]
    F = M.records_to_frames(rec)
    st, per = ex.window_starts(len(F))
    V = np.stack([ex.summarise(F[a:a + per]) for a in st])
    pp = rf.predict_proba(V)[:, 1]
    allc.append(pc); allp.append(pp)
    print(f"{os.path.basename(wav)}: {len(pc)} windows (Python {len(pp)}), max |dp| {np.abs(pc - pp).max():.2e}")
c, p = np.concatenate(allc), np.concatenate(allp)
print(f"all: {len(c)} windows, max |dp| {np.abs(c - p).max():.2e}, decision agreement {np.mean((c > th) == (p > th)) * 100:.2f} %")
