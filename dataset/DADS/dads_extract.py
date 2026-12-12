r"""
dads_extract.py - inspect, plot and extract DADS parquet shards that are on disk.

DADS (gr1047/drone-audio-detection-samples) is split into 39 parquet shards
(train-000NN-of-00039.parquet). Put the shards you downloaded in the parquet\
folder next to this script. All default paths are relative to this script's own
folder, so it works from any current directory.

    dataset\DADS\
        dads_extract.py
        parquet\     <- downloaded shards (input)
        wav\         <- extracted clips (output of --extract)
        figures\     <- spectrograms (output of --plot)

Usage (PowerShell, from D:\GitHub\ADL\dataset\DADS):
    python -m pip install -U pyarrow numpy matplotlib tqdm

    python dads_extract.py                        # inspect every shard in parquet\
    python dads_extract.py --plot 4               # spectrograms of 4 clips per label
    python dads_extract.py --extract              # all clips -> wav\
    python dads_extract.py --extract --max-per-label 2000
    python dads_extract.py parquet\train-00017-of-00039.parquet --extract   # one shard

Output of --extract:
    wav\0_no_drone\s01_000123.wav
    wav\1_drone\s17_001011.wav
    wav\metadata.csv   (file, label, duration_s, sample_rate, shard, row, original_name)

Re-running is safe: existing .wav files are skipped.
"""

import argparse
import csv
import glob
import io
import os
import re
import sys
import wave
from collections import Counter, defaultdict

LABEL_DIRS = {0: "0_no_drone", 1: "1_drone"}
HERE = os.path.dirname(os.path.abspath(__file__))


def need(pkg):
    try:
        return __import__(pkg)
    except ImportError:
        sys.exit(f"Missing package '{pkg}'. Run:  python -m pip install -U {pkg}")


def wav_info(data):
    """(duration_s, sample_rate, channels) from wav bytes, or Nones if unreadable."""
    try:
        with wave.open(io.BytesIO(data)) as w:
            sr = w.getframerate()
            return w.getnframes() / float(sr), sr, w.getnchannels()
    except Exception:
        return None, None, None


def find_columns(schema):
    import pyarrow as pa
    audio_col = label_col = None
    for field in schema:
        t = field.type
        if pa.types.is_struct(t) and any(f.name == "bytes" for f in t):
            audio_col = audio_col or field.name
        elif pa.types.is_integer(t) and label_col is None:
            label_col = field.name
    if "audio" in schema.names:
        audio_col = "audio"
    if "label" in schema.names:
        label_col = "label"
    return audio_col, label_col


def shard_tag(path):
    m = re.search(r"-(\d+)-of-\d+", os.path.basename(path))
    return f"s{int(m.group(1)):02d}" if m else os.path.splitext(os.path.basename(path))[0]


def iter_rows(path, batch_size=1000):
    """Yield (row_index, label, wav_bytes, original_name) for one parquet file."""
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    audio_col, label_col = find_columns(pf.schema_arrow)
    if audio_col is None:
        print(f"  {os.path.basename(path)}: no audio column found, columns are {pf.schema_arrow.names}")
        return
    cols = [audio_col] + ([label_col] if label_col else [])
    row = 0
    for batch in pf.iter_batches(columns=cols, batch_size=batch_size):
        audio = batch.column(audio_col).to_pylist()
        labels = batch.column(label_col).to_pylist() if label_col else [-1] * len(audio)
        for a, lab in zip(audio, labels):
            a = a or {}
            yield row, lab, a.get("bytes"), a.get("path") or ""
            row += 1


def inspect(files, tqdm):
    import pyarrow.parquet as pq
    total = Counter()
    dur = defaultdict(list)
    rates = Counter()
    chans = Counter()
    for path in files:
        pf = pq.ParquetFile(path)
        print(f"\n{os.path.basename(path)}  ({os.path.getsize(path)/1e9:.2f} GB, "
              f"{pf.metadata.num_rows} rows, {pf.metadata.num_row_groups} row groups)")
        print(f"  columns: {pf.schema_arrow}")
        per = Counter()
        for _, lab, data, _ in tqdm(iter_rows(path), total=pf.metadata.num_rows, unit="clip", leave=False):
            per[lab] += 1
            if data:
                d, sr, ch = wav_info(data)
                if d is not None:
                    dur[lab].append(d)
                    rates[sr] += 1
                    chans[ch] += 1
        for lab in sorted(per):
            print(f"  label {lab} ({LABEL_DIRS.get(lab, '?')}): {per[lab]} clips")
        total.update(per)

    print("\n=== Summary over all files ===")
    for lab in sorted(total):
        ds = sorted(dur[lab])
        if ds:
            med = ds[len(ds) // 2]
            print(f"  label {lab} ({LABEL_DIRS.get(lab, '?')}): {total[lab]} clips, "
                  f"{sum(ds)/3600:.2f} h, duration min/median/max = "
                  f"{ds[0]:.2f} / {med:.2f} / {ds[-1]:.2f} s")
        else:
            print(f"  label {lab}: {total[lab]} clips (no readable wav)")
    print(f"  sample rates: {dict(rates)}")
    print(f"  channels    : {dict(chans)}")
    if len(total) == 1:
        print("  NOTE: this file holds only one label. Download other shards to get both classes.")


def extract(files, out, max_per_label, tqdm):
    os.makedirs(out, exist_ok=True)
    meta_path = os.path.join(out, "metadata.csv")
    new_file = not os.path.exists(meta_path)
    written = Counter()
    with open(meta_path, "a", newline="", encoding="utf-8") as mf:
        w = csv.writer(mf)
        if new_file:
            w.writerow(["file", "label", "duration_s", "sample_rate", "shard", "row", "original_name"])
        for path in files:
            tag = shard_tag(path)
            import pyarrow.parquet as pq
            n = pq.ParquetFile(path).metadata.num_rows
            for row, lab, data, orig in tqdm(iter_rows(path), total=n, desc=tag, unit="clip"):
                if not data:
                    continue
                if max_per_label and written[lab] >= max_per_label:
                    continue
                d = os.path.join(out, LABEL_DIRS.get(lab, str(lab)))
                os.makedirs(d, exist_ok=True)
                ext = os.path.splitext(orig)[1].lower() or ".wav"
                fpath = os.path.join(d, f"{tag}_{row:06d}{ext}")
                if not os.path.exists(fpath):
                    with open(fpath, "wb") as f:
                        f.write(data)
                    dur, sr, _ = wav_info(data)
                    rel = os.path.relpath(fpath, out).replace("\\", "/")
                    w.writerow([rel, lab, "" if dur is None else round(dur, 4), sr or "", tag, row, orig])
                written[lab] += 1
    print("\nExtracted:")
    for lab in sorted(written):
        print(f"  {LABEL_DIRS.get(lab, lab)}: {written[lab]} clips")
    print(f"  metadata: {meta_path}")


def plot(files, n, out_dir):
    np = need("numpy")
    need("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    picked = defaultdict(list)
    for path in files:
        for row, lab, data, orig in iter_rows(path):
            if data and len(picked[lab]) < n:
                picked[lab].append((shard_tag(path), row, data, orig))
            if picked and all(len(v) >= n for v in picked.values()) and len(picked) >= 2:
                break
    os.makedirs(out_dir, exist_ok=True)
    for lab, items in picked.items():
        fig, axes = plt.subplots(len(items), 1, figsize=(9, 2.6 * len(items)), squeeze=False)
        for ax, (tag, row, data, orig) in zip(axes[:, 0], items):
            with wave.open(io.BytesIO(data)) as wv:
                sr = wv.getframerate()
                raw = wv.readframes(wv.getnframes())
                x = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
                if wv.getnchannels() > 1:
                    x = x.reshape(-1, wv.getnchannels()).mean(axis=1)
            nfft = 1024 if len(x) >= 1024 else max(64, 2 ** int(np.log2(max(len(x), 64))))
            ax.specgram(x, NFFT=nfft, Fs=sr, noverlap=nfft // 2, cmap="magma")
            ax.set_ylim(0, min(sr / 2, 6000))
            ax.set_ylabel("Hz")
            ax.set_title(f"label {lab} | {tag} row {row} | {len(x)/sr:.2f} s | {orig}", fontsize=9)
        axes[-1, 0].set_xlabel("time (s)")
        fig.tight_layout()
        p = os.path.join(out_dir, f"spectrogram_label{lab}.png")
        fig.savefig(p, dpi=110)
        plt.close(fig)
        print(f"  saved {p}")
    if len(picked) < 2:
        print("  Only one label found in these files, so only one picture was made.")


def main():
    ap = argparse.ArgumentParser(description="Inspect / extract DADS parquet shards")
    ap.add_argument("files", nargs="*",
                    help="parquet file(s), wildcards work; default: every .parquet in parquet\\ and parquet\\data\\")
    ap.add_argument("--extract", nargs="?", const=os.path.join(HERE, "wav"), metavar="OUT_DIR",
                    help="write .wav files into OUT_DIR (default: wav\\ next to this script)")
    ap.add_argument("--max-per-label", type=int, default=0, help="limit clips per label when extracting")
    ap.add_argument("--plot", type=int, metavar="N", help="save spectrograms of N clips per label")
    ap.add_argument("--plot-dir", default=os.path.join(HERE, "figures"), help="folder for spectrogram pictures")
    args = ap.parse_args()

    need("pyarrow")
    tqdm = need("tqdm").tqdm
    patterns = args.files or [os.path.join(HERE, "parquet", "*.parquet"),
                              os.path.join(HERE, "parquet", "data", "*.parquet")]
    files = sorted({p for pat in patterns for p in glob.glob(pat)})
    if not files:
        sys.exit(f"No parquet files matched {patterns}. Download shards into the parquet folder first.")

    if args.plot:
        plot(files, args.plot, args.plot_dir)
    if args.extract:
        extract(files, args.extract, args.max_per_label, tqdm)
    if not args.plot and not args.extract:
        inspect(files, tqdm)


if __name__ == "__main__":
    main()
