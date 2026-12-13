r"""
util_uavirbase_flatten.py - flatten the UaVirBASE download into dataset/uavirbase/.

The Zenodo archive has one folder per recording, <YYYYMMDD_HHMMSS>/output.wav and
label.json. This moves (renames, no copying) them to

    dataset/uavirbase/uavirbase_<folder>.wav
    dataset/uavirbase/uavirbase_<folder>.json

and removes each folder once it is empty. Nothing is overwritten; a folder holding
anything else is left as it is and reported.

Usage (from D:\GitHub\ADL):
    python python\util_uavirbase_flatten.py --dry-run      # show what would happen
    python python\util_uavirbase_flatten.py
"""
import argparse
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = os.path.join(os.path.dirname(HERE), "dataset", "uavirbase")


def main():
    ap = argparse.ArgumentParser(description="Flatten UaVirBASE folders into uavirbase_<folder>.wav/.json")
    ap.add_argument("--root", default=DEFAULT)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    moved, skipped = 0, []
    for d in sorted(os.listdir(a.root)):
        src = os.path.join(a.root, d)
        if not (os.path.isdir(src) and re.fullmatch(r"\d{8}_\d{6}", d)):
            continue
        for old, ext in (("output.wav", ".wav"), ("label.json", ".json")):
            s = os.path.join(src, old)
            t = os.path.join(a.root, f"uavirbase_{d}{ext}")
            if not os.path.exists(s):
                skipped.append(f"{d}: no {old}")
                continue
            if os.path.exists(t):
                skipped.append(f"{d}: {os.path.basename(t)} already exists")
                continue
            print(("would move " if a.dry_run else "move ") + f"{d}/{old} -> {os.path.basename(t)}")
            if not a.dry_run:
                os.replace(s, t)
            moved += 1
        if not a.dry_run:
            left = os.listdir(src)
            if left:
                skipped.append(f"{d}: folder kept, still holds {left}")
            else:
                os.rmdir(src)
    print(f"{'would move' if a.dry_run else 'moved'} {moved} files")
    for s in skipped:
        print("  skipped:", s)


if __name__ == "__main__":
    main()
