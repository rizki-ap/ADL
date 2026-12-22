r"""
util_ddl_index.py - index the DDL (Surrey) dataset and condense it for analysis.

DDL comes as 36 session folders of 0.1 s clips (8 channels, 96 kHz, 32-bit), labelled in the
file name: drone, bearing, range, altitude, temperature, session, sequence number
(see dataset/DDL-surrey/readme.md). This script reads every clip once and writes, to
dataset/DDL-surrey/derived/:

  ddl_index.csv       one row per clip: session, sequence, drone, bearing, range, altitude, ...
  ddl_sessions.json   per session: clips, drone(s), range / altitude / bearing spread, duration
  ddl_blocks.npz      per 1 s block (10 consecutive clips of one session): power spectrum averaged
                      over the 8 channels (16 kHz, 4096-point Welch, 3.9 Hz bins) + median labels;
                      ~10 MB, enough to check the generator against range and elevation
  joined/*.wav        (only with --join) consecutive clips joined, 16 kHz, 8 channels, float32

Usage (from D:\GitHub\ADL; ~10-30 min, reads the whole 12.6 GB once):
    python python\util_ddl_index.py
    python python\util_ddl_index.py --join          (also write the joined recordings, ~1.5 GB)
    python python\util_ddl_index.py --sessions 290321-T004,310321-T010   (a few sessions only)
Then tell Claude: it reads ddl_sessions.json and ddl_blocks.npz.
Git: commit ddl_sessions.json only; the rest of derived/ is data (add it to .gitignore).
"""
import argparse
import csv
import json
import os
import re
import sys
import time

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly, welch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
NAME = re.compile(r"(\d{14})(MINI|PRO4|XXXX)(\d{3})(\d{3})(\d{3})(\d{4})([RS])(\d{6})-(T\d{3})-(\d{6})\.wav$", re.I)
FS_OUT = 16000
NPER = 4096
BLOCK = 10                                  # clips per block (10 x 0.1 s = 1 s)


def parse(fn):
    m = NAME.search(fn)
    if not m:
        return None
    ts, drone, brg, rng, alt, temp, rs, day, test, seq = m.groups()
    return {"file": fn, "time": ts, "drone": drone.upper(), "bearing_deg": int(brg), "range_m": int(rng),
            "altitude_m": int(alt), "temp_k": int(temp) / 10, "real": rs.upper() == "R",
            "session": f"{day}-{test}", "seq": int(seq)}


def runs(rows):
    """Split a session's clips (sorted by seq) into runs of consecutive sequence numbers."""
    out, cur = [], []
    for r in rows:
        if cur and r["seq"] != cur[-1]["seq"] + 1:
            out.append(cur)
            cur = []
        cur.append(r)
    if cur:
        out.append(cur)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--data", default=os.path.join(ROOT, "dataset", "DDL-surrey", "real_data"))
    ap.add_argument("--out", default=os.path.join(ROOT, "dataset", "DDL-surrey", "derived"))
    ap.add_argument("--sessions", default="", help="comma-separated session folders (default: all)")
    ap.add_argument("--join", action="store_true", help="also write joined 16 kHz recordings")
    a = ap.parse_args()
    if not os.path.isdir(a.data):
        sys.exit(f"not found: {a.data}")
    os.makedirs(a.out, exist_ok=True)
    folders = sorted(d for d in os.listdir(a.data) if os.path.isdir(os.path.join(a.data, d)))
    if a.sessions:
        want = set(a.sessions.split(","))
        folders = [d for d in folders if d in want]

    index, sessions = [], {}
    blk_psd, blk_lab = [], []
    t0 = time.time()
    for fi, folder in enumerate(folders):
        rows, bad = [], 0
        for fn in os.listdir(os.path.join(a.data, folder)):
            if fn.lower().endswith(".wav"):
                p = parse(fn)
                if p:
                    p["folder"] = folder
                    rows.append(p)
                else:
                    bad += 1
        rows.sort(key=lambda r: r["seq"])
        index += rows
        rr = runs(rows)
        info = {"clips": len(rows), "unparsed": bad, "runs": len(rr),
                "longest_run_s": max((len(r) for r in rr), default=0) * 0.1,
                "drones": sorted({r["drone"] for r in rows})}
        for key in ("range_m", "altitude_m", "bearing_deg", "temp_k"):
            v = [r[key] for r in rows]
            info[key] = [min(v), max(v)] if v else None
        if rows:
            el = [np.degrees(np.arctan2(r["altitude_m"], max(np.sqrt(max(r["range_m"] ** 2 - r["altitude_m"] ** 2, 0)), 0.1)))
                  for r in rows if r["drone"] != "XXXX"]
            info["elevation_deg_if_range_is_slant"] = [float(min(el)), float(max(el))] if el else None
        fs_in = None
        for ri, run in enumerate(rr):
            audio = []
            for r in run:
                x, fs = sf.read(os.path.join(a.data, folder, r["file"]), dtype="float32", always_2d=True)
                fs_in = fs
                audio.append(x)
            x = np.concatenate(audio).T                                   # (channels, samples)
            y = resample_poly(x, FS_OUT, fs_in, axis=1).astype(np.float32)
            if a.join and y.shape[1] >= FS_OUT:
                jd = os.path.join(a.out, "joined")
                os.makedirs(jd, exist_ok=True)
                sf.write(os.path.join(jd, f"ddl_{folder}_run{ri:03d}_seq{run[0]['seq']:06d}.wav"), y.T, FS_OUT,
                         subtype="FLOAT")
            n_blk = len(run) // BLOCK
            for b in range(n_blk):
                seg = y[:, b * FS_OUT:(b + 1) * FS_OUT]
                if seg.shape[1] < FS_OUT:
                    break
                f, S = welch(seg, FS_OUT, nperseg=NPER, noverlap=NPER // 2, axis=1)
                blk_psd.append(S.mean(0).astype(np.float32))
                lab = run[b * BLOCK:(b + 1) * BLOCK]
                blk_lab.append((folder, lab[0]["seq"], lab[0]["drone"],
                                float(np.median([r["range_m"] for r in lab])),
                                float(np.median([r["altitude_m"] for r in lab])),
                                float(np.median([r["bearing_deg"] for r in lab])),
                                float(np.median([r["temp_k"] for r in lab])),
                                float(np.std([r["range_m"] for r in lab]))))
        info["fs_in"] = fs_in
        sessions[folder] = info
        print(f"[{fi + 1}/{len(folders)}] {folder}: {len(rows)} clips, {info['drones']}, range {info['range_m']} m, "
              f"altitude {info['altitude_m']} m, longest run {info['longest_run_s']:.1f} s  ({time.time() - t0:.0f} s)",
              flush=True)

    with open(os.path.join(a.out, "ddl_index.csv"), "w", newline="") as fo:
        keys = ["folder", "file", "session", "seq", "time", "drone", "bearing_deg", "range_m", "altitude_m", "temp_k", "real"]
        w = csv.DictWriter(fo, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(index)
    with open(os.path.join(a.out, "ddl_sessions.json"), "w") as fo:
        json.dump({"note": "DDL real_data, indexed by util_ddl_index.py", "clips": len(index), "sessions": sessions},
                  fo, indent=1)
    if blk_psd:
        lab = np.array(blk_lab, dtype=object)
        np.savez_compressed(os.path.join(a.out, "ddl_blocks.npz"), psd=np.array(blk_psd), f=f,
                            session=lab[:, 0].astype(str), seq=lab[:, 1].astype(int), drone=lab[:, 2].astype(str),
                            range_m=lab[:, 3].astype(float), altitude_m=lab[:, 4].astype(float),
                            bearing_deg=lab[:, 5].astype(float), temp_k=lab[:, 6].astype(float),
                            range_std_m=lab[:, 7].astype(float), fs=FS_OUT, nperseg=NPER,
                            note="PSD (V^2/Hz, uncalibrated) averaged over the 8 channels, 1 s blocks")
    print(f"\n{len(index)} clips in {len(sessions)} sessions, {len(blk_psd)} blocks of 1 s -> {a.out}")
    print("Tell Claude it is done: it reads derived/ddl_sessions.json and derived/ddl_blocks.npz.")


if __name__ == "__main__":
    main()
