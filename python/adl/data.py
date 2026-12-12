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

from .audio import load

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
        key = hashlib.md5(f"{os.path.abspath(path)}|{st.st_size}|{int(st.st_mtime)}|{channel}|{self.tag}".encode()).hexdigest()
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
