"""Build window-level training data from the datasets in the ADL repo.

Sources
  * DADS dev set (dataset/DADS/dev + dev_metadata.csv): drone and no-drone clips.
  * Salford DroneNoise (dataset/salford/wav): outdoor flyovers/hovers of four drones,
    9 microphones. Only windows within `salford_db` dB of the loudest window of a
    file are labelled "drone" (the quiet start/end of a flyover is ambiguous and
    is skipped). Calibration files and the number-prefixed duplicates are skipped.

Every window gets a *group* = the recording it came from. Evaluation must keep
whole groups together in train or test (recording-level split), otherwise slices
of the same recording leak into both sides and the scores are too optimistic.
"""

import csv
import hashlib
import json
import os
import re

import numpy as np

from da_det_audio import load

SALFORD_DRONES = {"3p": "DJI Mini 3 Pro", "Fp": "DJI FPV", "M3": "DJI Matrice 300 RTK", "Yn": "Yuneec H520E"}
_SALFORD_RE = re.compile(r"^Ed_(?P<drone>3p|Fp|M3|Yn)_(?P<rest>.+)_ev(?P<ev>\d+)_M(?P<mic>\d)\.wav$")


class WindowSet:
    """Feature windows with labels and metadata (one row per window)."""

    def __init__(self):
        self.X, self.y, self.group, self.source, self.kind, self.file, self.t = [], [], [], [], [], [], []

    def add(self, V, t, label, group, source, kind, path):
        n = len(V)
        self.X.append(V)
        self.y += [label] * n
        self.group += [group] * n
        self.source += [source] * n
        self.kind += [kind] * n
        self.file += [path] * n
        self.t += list(t)

    def arrays(self):
        X = np.concatenate(self.X) if self.X else np.zeros((0, 0), np.float32)
        return (X, np.array(self.y), np.array(self.group), np.array(self.source),
                np.array(self.kind), np.array(self.file), np.array(self.t, np.float32))


class FeatureCache:
    """Caches window features per file (keyed by path, size, mtime and config)."""

    def __init__(self, extractor, cache_dir):
        self.ex = extractor
        self.dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        self.tag = hashlib.md5(json.dumps(extractor.cfg.to_dict(), sort_keys=True).encode()).hexdigest()[:8]

    def get(self, path, channel=None):
        st = os.stat(path)
        key = hashlib.md5(f"{os.path.abspath(path)}|{st.st_size}|{st.st_mtime_ns}|{channel}|{self.tag}".encode()).hexdigest()
        cpath = os.path.join(self.dir, key + ".npz")
        if os.path.exists(cpath):
            d = np.load(cpath)
            return d["V"], d["t"], d["lev"]
        x, _ = load(path, channel)
        V, t, lev = self.ex.windows(x)
        np.savez_compressed(cpath, V=V, t=t, lev=lev)
        return V, t, lev


def add_dads(ws, cache, dev_dir, progress=print):
    meta = os.path.join(dev_dir, "dev_metadata.csv")
    with open(meta, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    n = 0
    for r in rows:
        path = os.path.join(dev_dir, r["file"])
        if not os.path.exists(path):
            continue
        V, t, _ = cache.get(path)
        shard, row = r["shard"], int(r["row"])
        kind = r.get("group") or ("drone" if r["label"] == "1" else "no_drone")
        # long recordings are their own group; short clips from neighbouring rows
        # usually come from the same source recording, so group them in blocks
        group = f"dads_{shard}_{row}" if kind == "drone_long" else f"dads_{shard}_{row // 100}"
        ws.add(V, t, int(r["label"]), group, "DADS", kind, path)
        n += 1
        if n % 50 == 0:
            progress(f"  DADS: {n}/{len(rows)} files")
    progress(f"  DADS: {n} files")


def salford_files(wav_dir):
    out = []
    for name in sorted(os.listdir(wav_dir)):
        m = _SALFORD_RE.match(name)
        if m:
            out.append((os.path.join(wav_dir, name), m.group("drone"),
                        f"salford_{m.group('drone')}_{m.group('rest')}_ev{m.group('ev')}", int(m.group("mic"))))
    return out


def add_salford(ws, cache, wav_dir, within_db=20.0, mics=None, progress=print):
    files = salford_files(wav_dir)
    n = 0
    for path, drone, event, mic in files:
        if mics and mic not in mics:
            continue
        V, t, lev = cache.get(path)
        keep = lev >= lev.max() - within_db
        ws.add(V[keep], t[keep], 1, event, "Salford", drone, path)
        n += 1
        if n % 40 == 0:
            progress(f"  Salford: {n} files")
    progress(f"  Salford: {n} files")


# ESC-50 (K. J. Piczak, 2015): 2,000 five-second clips, 50 classes, licence CC BY-NC 3.0.
# Used only as NO-DRONE audio (hard negatives: helicopter, airplane, engine, chainsaw,
# wind, rain, insects, ...). Download: git clone https://github.com/karolpiczak/ESC-50
# into dataset/esc50/ESC-50 (see dataset/esc50/readme.md). Clips cut from the same Freesound
# recording share src_file; ESC-50's own folds keep them together, so the group is the
# source file and the fold is kept for a fixed train/test split.
def esc50_rows(root):
    meta = os.path.join(root, "meta", "esc50.csv")
    with open(meta, newline="", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if os.path.exists(os.path.join(root, "audio", r["filename"]))]


# ESC-50 source recordings that also occur in the DADS no-drone set (found by
# python/util_esc50_overlap.py on the 192 dev clips): excluded so that no audio
# is on both sides of a cross-dataset test.
ESC50_IN_DADS = {"186940"}


def add_esc50(ws, cache, root, folds=None, progress=print):
    rows = esc50_rows(root)
    n = 0
    for r in rows:
        if folds and int(r["fold"]) not in folds:
            continue
        if r["src_file"] in ESC50_IN_DADS:
            continue
        V, t, _ = cache.get(os.path.join(root, "audio", r["filename"]))
        ws.add(V, t, 0, f"esc_{r['src_file']}", "ESC-50", r["category"], os.path.join(root, "audio", r["filename"]))
        n += 1
        if n % 500 == 0:
            progress(f"  ESC-50: {n} clips")
    progress(f"  ESC-50: {n} clips")
