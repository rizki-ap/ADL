r"""
dads_select_set.py - pick a compact development set from the extracted DADS clips
and rename (move) the chosen files to

    DADS_<label>_<shard>_<row>_<duration>s.wav     e.g. DADS_1_17_1011_316s.wav

label 0 = no drone, 1 = drone; shard = 2-digit shard number; row = 4-digit index in
the shard (0000-4623); duration in whole seconds, rounded up (0.5 s -> 1s). The exact duration
is kept in dev_metadata.csv.

What is kept: 100 files per label by default (--per-label 100)
  * drone (label 1): first every long recording (30 s or longer, --long-s 30),
    then short clips spread evenly over all drone shards to fill up to 100
  * no drone (label 0): clips of 1 s or longer (--min-nodrone-s 1), spread evenly
    over the shard(s)
Spreading evenly means the clips come from many different recordings, not one.
Clips are skipped if they are almost silent (RMS below --min-rms-db, default -50 dBFS)
or clipped (more than 0.1 % of samples at full scale).

All chosen files of both labels are MOVED from wav\ into one folder, dev\, with
dev\dev_metadata.csv listing them (the label is in each file name). Default paths
are relative to this script's own folder (dataset\DADS\), so it works from any
current directory.
Files that are not chosen stay where they are, so you can look at them or delete
them later.

Usage (PowerShell, from D:\GitHub\ADL\dataset\DADS):
    python dads_select_set.py                     # dry run: shows what would happen
    python dads_select_set.py --apply             # really move + rename
    python dads_select_set.py --per-label 500     # a bigger set
    python dads_select_set.py --out dev500 --per-label 500 --apply   # a second set elsewhere
    python dads_select_set.py --add --drone 35 --nodrone 100 --apply  # ADD to an existing dev\

--add keeps the files already in dev\, skips clips that are already there (same shard
and row) and appends the new ones to dev_metadata.csv. --drone / --nodrone set the
number per label separately (default: --per-label).
"""

import argparse
import csv
import math
import os
import shutil
import sys
import wave
from collections import defaultdict

try:
    import numpy as np
except ImportError:
    sys.exit("Run:  python -m pip install -U numpy")

LABEL_DIRS = {0: "0_no_drone", 1: "1_drone"}
HERE = os.path.dirname(os.path.abspath(__file__))


def quality(path):
    """(rms_dbfs, clipped_fraction, dc_offset) of a 16-bit wav, or None if unreadable."""
    try:
        with wave.open(path) as w:
            if w.getsampwidth() != 2:
                return None
            x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
            if w.getnchannels() > 1:
                x = x.reshape(-1, w.getnchannels())[:, 0]
    except Exception:
        return None
    if x.size == 0:
        return None
    xf = x.astype(np.float32) / 32768.0
    dc = float(xf.mean())
    rms = float(np.sqrt(np.mean((xf - dc) ** 2)))
    clipped = float(np.mean(np.abs(x) >= 32767))
    return 20 * np.log10(rms + 1e-12), clipped, dc


def evenly(items, n):
    """Pick n items spread evenly over the list (keeps order)."""
    if n <= 0 or len(items) <= n:
        return list(items)
    idx = np.linspace(0, len(items) - 1, n).round().astype(int)
    return [items[i] for i in sorted(set(idx))]


def new_name(rec):
    shard = int(rec["shard"].lstrip("s")) if rec["shard"].lstrip("s").isdigit() else rec["shard"]
    # duration rounded UP to whole seconds (0.5 s -> 1s, 315.82 s -> 316s); the small
    # rounding first stops 15.0000001 from becoming 16
    secs = max(1, math.ceil(round(float(rec["duration_s"]), 3)))
    row = int(rec["row"])
    if row > 9999:
        sys.exit(f"Row {row} does not fit the 4-digit naming (DADS shards have about 4,624 rows).")
    return f"DADS_{rec['label']}_{shard:02d}_{row:04d}_{secs}s.wav"


def main():
    ap = argparse.ArgumentParser(description="Select and rename a DADS development set")
    ap.add_argument("--wav-dir", default=os.path.join(HERE, "wav"))
    ap.add_argument("--out", default=os.path.join(HERE, "dev"))
    ap.add_argument("--per-label", type=int, default=100, help="files to keep per label")
    ap.add_argument("--long-s", type=float, default=30.0,
                    help="drone recordings this long are picked first")
    ap.add_argument("--min-nodrone-s", type=float, default=1.0)
    ap.add_argument("--min-rms-db", type=float, default=-50.0)
    ap.add_argument("--max-clip", type=float, default=0.001)
    ap.add_argument("--drone", type=int, help="drone files to pick (default: --per-label)")
    ap.add_argument("--nodrone", type=int, help="no-drone files to pick (default: --per-label)")
    ap.add_argument("--add", action="store_true", help="add to an existing dev set instead of refusing")
    ap.add_argument("--apply", action="store_true", help="really move and rename the files")
    args = ap.parse_args()

    existing = set()
    out_meta_path = os.path.join(args.out, "dev_metadata.csv")
    if os.path.exists(out_meta_path):
        if not args.add:
            sys.exit(f"{args.out} already holds a development set (dev_metadata.csv). Use --add to "
                     "add files to it, or delete/rename that folder to select again.")
        with open(out_meta_path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                existing.add((r["shard"], int(r["row"])))
        print(f"{len(existing)} files already in {args.out}; those clips are skipped")

    meta_path = os.path.join(args.wav_dir, "metadata.csv")
    if not os.path.exists(meta_path):
        sys.exit(f"{meta_path} not found. Run  python dads_extract.py --extract  first.")
    with open(meta_path, newline="", encoding="utf-8") as f:
        recs = [r for r in csv.DictReader(f)
                if r["duration_s"] and os.path.exists(os.path.join(args.wav_dir, r["file"]))]
    for r in recs:
        r["label"] = int(r["label"])
        r["row"] = int(r["row"])
        r["duration_s"] = float(r["duration_s"])
    before = len(recs)
    recs = [r for r in recs if (r["shard"], r["row"]) not in existing]
    print(f"{before} clips found in {args.wav_dir}"
          + (f", {before - len(recs)} of them already in {args.out}" if before > len(recs) else ""))

    # Candidate groups, in shard/row order
    recs.sort(key=lambda r: (r["shard"], r["row"]))
    long_drone = [r for r in recs if r["label"] == 1 and r["duration_s"] >= args.long_s]
    short_drone = [r for r in recs if r["label"] == 1 and r["duration_s"] < args.long_s]
    nodrone = [r for r in recs if r["label"] == 0 and r["duration_s"] >= args.min_nodrone_s]

    def good(r):
        q = quality(os.path.join(args.wav_dir, r["file"]))
        if q is None:
            return False
        r["rms_db"], r["clipped"], r["dc"] = q
        return q[0] >= args.min_rms_db and q[1] <= args.max_clip

    def pick(cands, n):
        """Evenly spaced picks; replace bad clips with their nearest good neighbours."""
        if n <= 0 or len(cands) <= n:
            return [r for r in cands if good(r)]
        chosen, used = [], set()
        for i in np.linspace(0, len(cands) - 1, n).round().astype(int):
            for off in range(0, 50):
                for j in (i + off, i - off):
                    if 0 <= j < len(cands) and j not in used:
                        used.add(j)
                        if good(cands[j]):
                            chosen.append(cands[j])
                            break
                else:
                    continue
                break
        return chosen

    n = args.per_label if args.drone is None else args.drone
    n0 = args.per_label if args.nodrone is None else args.nodrone
    sel = []
    # drone: long recordings first (evenly spread if there are more than n), then short clips
    sel_long = pick(long_drone, n)[:n]
    sel_short = pick(short_drone, n - len(sel_long)) if n > len(sel_long) else []
    sel += sel_long + sel_short
    by_shard = defaultdict(int)
    for r in sel_short:
        by_shard[r["shard"]] += 1
    print(f"  drone (label 1)   : {len(sel_long) + len(sel_short)} = {len(sel_long)} long "
          f"(>= {args.long_s:g} s, of {len(long_drone)}) + {len(sel_short)} short "
          f"(of {len(short_drone)}; " + ", ".join(f"{k}: {v}" for k, v in sorted(by_shard.items())) + ")")
    s = pick(nodrone, n0)
    sel += s
    print(f"  no drone (label 0): {len(s)} (of {len(nodrone)} clips >= {args.min_nodrone_s:g} s)")

    hours = defaultdict(float)
    for r in sel:
        hours[r["label"]] += r["duration_s"] / 3600
    print(f"\nSelected {len(sel)} files: drone {hours[1]:.2f} h, no-drone {hours[0]:.2f} h")
    dc_list = [r for r in sel if abs(r.get("dc", 0)) > 0.02]
    if dc_list:
        print(f"  note: {len(dc_list)} selected clips have a DC offset > 0.02; "
              "remove it (subtract the mean / high-pass) before processing")

    print("\nExamples of new names:")
    for r in sel[:3] + sel[-2:]:
        print(f"  {r['file']}  ->  {os.path.join(args.out, new_name(r))}")

    if not args.apply:
        print("\nDry run only. Add --apply to move and rename these files.")
        return

    out_meta = out_meta_path
    os.makedirs(args.out, exist_ok=True)
    moved = 0
    appending = os.path.exists(out_meta)
    with open(out_meta, "a" if appending else "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if not appending:
            w.writerow(["file", "label", "shard", "row", "duration_s", "rms_dbfs",
                        "dc_offset", "original_name", "group"])
        for r in sel:
            dst = os.path.join(args.out, new_name(r))
            src = os.path.join(args.wav_dir, r["file"])
            if not os.path.exists(dst):
                shutil.move(src, dst)
                moved += 1
            group = ("drone_long" if r["label"] == 1 and r["duration_s"] >= args.long_s
                     else "drone_short" if r["label"] == 1 else "no_drone")
            w.writerow([os.path.relpath(dst, args.out).replace("\\", "/"), r["label"], r["shard"],
                        r["row"], f"{r['duration_s']:.4f}", f"{r['rms_db']:.1f}",
                        f"{r['dc']:.4f}", r["original_name"], group])
    print(f"\nMoved and renamed {moved} files into {args.out}")
    print(f"List of files: {out_meta}")
    print(f"The {len(recs) - len(sel)} clips not chosen are still in {args.wav_dir}.")


if __name__ == "__main__":
    main()
