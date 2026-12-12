# DADS: Drone Audio Detection Samples

Public drone / no-drone audio dataset used as the first training and test data for the Acoustic Drone Locator (ADL).

## Links

| What | Link |
|---|---|
| Dataset card (datasheet: description, sources, license) | https://huggingface.co/datasets/gr1047/drone-audio-detection-samples |
| Data files (39 parquet shards) | https://huggingface.co/datasets/gr1047/drone-audio-detection-samples/tree/main/data |
| Online viewer (listen to clips in the browser) | https://huggingface.co/datasets/gr1047/drone-audio-detection-samples/viewer |

- **License:** MIT
- **Content:** 180,320 clips, label `0` = no drone (16,729 clips, about 34 h) and label `1` = drone (163,591 clips, about 27 h)
- **Format:** 16 kHz, 16-bit, mono WAV, stored inside parquet files (column `audio` = wav bytes + original file name, column `label`)
- **Size:** 39 shards, about 7 GB in total
- DADS combines several older public recordings (for example the Al-Emadi Drone Audio Dataset and the University of Salford DroneNoise Database); the dataset card lists all sources. Cite the dataset card and its sources in publications.

## Which shard holds what

Each shard has about 4,624 clips, and the labels are sorted, so the shard number tells you the content. Shards 01, 04 and 17 were checked; the others are estimated from their file size.

| Shard | Size | Content | Clip length |
|---|---|---|---|
| 00000 – 00002 | 0.5 – 1.3 GB | no drone | mostly 2 – 16 s |
| 00003 | 577 MB | probably mixed: last no-drone clips, first drone clips | long |
| 00004 – 00015, 00018 – 00038 | 75 – 124 MB | drone | mostly 0.5 s |
| 00016 | 202 MB | drone | includes longer recordings |
| **00017** | 281 MB | drone | 4,585 clips of 0.5 s **plus 35 recordings of 30 – 316 s** |

Checked: shard 01 = 2,000+ no-drone clips (median 15 s), shard 04 = 4,624 drone clips (0.5 – 1 s), shard 17 = 4,624 drone clips including the 35 long flights.

## Folder layout

```
dataset\DADS\
    readme.md            this file
    dads_extract.py      inspect / plot / extract parquet shards
    dads_select_set.py   pick a small development set and rename it
    parquet\             downloaded shards            (not in git)
    wav\                 extracted clips              (not in git)
    figures\             spectrograms from --plot     (not in git)
    dev\                 selected development set     (only dev_metadata.csv in git)
```

All default paths in the two scripts are relative to this folder, so the scripts can be run from anywhere.

## 1. Download

Install the tools once (PowerShell):

```powershell
python -m pip install -U "huggingface_hub[cli]" pyarrow numpy matplotlib tqdm
cd D:\GitHub\ADL\dataset\DADS
```

**One shard in the browser:** open the link below (change the number), and save the file into `parquet\`:

```
https://huggingface.co/datasets/gr1047/drone-audio-detection-samples/resolve/main/data/train-00017-of-00039.parquet
```

**Chosen shards with the command line** (they land in `parquet\data\`; the scripts look there too):

```powershell
hf download gr1047/drone-audio-detection-samples --repo-type dataset --include "data/train-00001-of-00039.parquet" --local-dir parquet
hf download gr1047/drone-audio-detection-samples --repo-type dataset --include "data/train-00004-of-00039.parquet" --local-dir parquet
hf download gr1047/drone-audio-detection-samples --repo-type dataset --include "data/train-00017-of-00039.parquet" --local-dir parquet
```

**The whole dataset** (about 7 GB):

```powershell
hf download gr1047/drone-audio-detection-samples --repo-type dataset --local-dir parquet
```

A good starting combination is shard **01** (no drone, includes engine-like hard negatives), shard **04** (short drone clips) and shard **17** (long drone flights).

## 2. Inspect, plot and extract: `dads_extract.py`

```powershell
python dads_extract.py                    # summary of every shard in parquet\ (and parquet\data\): labels, hours, clip lengths, sample rates
python dads_extract.py --plot 4           # spectrograms of 4 clips per label -> figures\
python dads_extract.py --extract          # all clips -> wav\0_no_drone\ and wav\1_drone\
python dads_extract.py --extract --max-per-label 2000
python dads_extract.py parquet\data\train-00017-of-00039.parquet --extract     # one shard only
```

Put file names **before** `--extract`. Output: `wav\<label folder>\sNN_RRRRRR.wav` and `wav\metadata.csv` with columns `file, label, duration_s, sample_rate, shard, row, original_name`. Re-running skips files that already exist.

## 3. Select a development set: `dads_select_set.py`

```powershell
python dads_select_set.py                 # dry run: shows what would be picked, changes nothing
python dads_select_set.py --apply         # moves + renames the picked files into dev\
python dads_select_set.py --per-label 500 --out dev500 --apply    # a bigger set in another folder
python dads_select_set.py --add --drone 35 --nodrone 100 --apply   # add to the existing dev\ set
```

What it picks (default 100 files per label, `--per-label`):

- **drone:** every recording of 30 s or longer first (`--long-s 30`), then short clips spread evenly over all drone shards
- **no drone:** clips of 1 s or longer (`--min-nodrone-s 1`), spread evenly over the shard(s)
- skipped: almost silent clips (below -50 dBFS, `--min-rms-db`) and clipped clips (more than 0.1 % of samples at full scale)

Files are **moved** from `wav\` to `dev\`; clips not picked stay in `wav\`. If `dev\dev_metadata.csv` already exists, the script refuses to run unless you give `--add`: then it keeps the existing files, skips clips that are already in `dev\` (same shard and row) and appends the new ones to `dev_metadata.csv`. `--drone` and `--nodrone` set the number per label separately.

### File names in `dev\`

```
DADS_<label>_<shard>_<row>_<seconds>s.wav

DADS_1_17_1011_316s.wav    drone, shard 17, row 1011, 315.8 s
DADS_1_04_0094_1s.wav      drone, shard 04, row 94, 0.5 s
DADS_0_01_0035_16s.wav     no drone, shard 01, row 35, 15.9 s
```

- label: `0` = no drone, `1` = drone
- shard: 2 digits; row: 4 digits (position inside the shard, 0000 – 4623)
- seconds: duration rounded **up** to whole seconds; the exact value is in `dev_metadata.csv`

`dev\dev_metadata.csv` columns: `file, label, shard, row, duration_s, rms_dbfs, dc_offset, original_name, group` (group = `drone_long`, `drone_short` or `no_drone`).

### Current `dev\` set (12 Dec 2026)

192 files: 100 short drone clips (shards 04 and 17, 0.5 s each, about 0.8 min in total) and 92 no-drone clips (shard 01, about 21 min). It does **not** contain the 35 long drone recordings from shard 17; to add them, see "Known issues".

## 4. Look and listen

```powershell
python ..\..\python\plot_wav.py dev\DADS_1_04_0094_1s.wav --fmax 4000 --play
python ..\..\python\plot_wav.py "dev\DADS_0_01_*.wav" --max 4
```

`plot_wav.py` shows the waveform, the spectrogram and the average spectrum. Drone clips show evenly spaced harmonic peaks (blade-pass frequency and its multiples, typically 100 – 300 Hz apart).

## Notes for algorithm work

- **DC offset:** many drone clips (about 70 % in shard 04, 20 % in shard 17) have a DC offset. Subtract the mean or high-pass filter before analysis.
- **Hard negatives:** several no-drone clips in shard 01 contain steady harmonic lines below about 700 Hz (engines, machines). A detector must not rely on "there is a harmonic comb" alone.
- **Ground reflection:** the long flights in shard 17 show arch-shaped interference fringes in the spectrogram as the drone height and distance change.
- **Data leakage:** consecutive short clips (`drone-102897`, `drone-102898`, …) are often slices of the same recording. Split training and test data by shard or by blocks of rows, never at random clip by clip.
- **Balance by time, not by file count:** cut all audio into equal windows (for example 0.5 – 1 s) before training.

## Known issues

- The first `dev\` set (192 files) had no long drone recordings and 92 instead of 100 no-drone clips (some positions in shard 01 had no usable clip nearby). To add the long recordings and shard 02 no-drone clips: put shards 02 and 17 in `parquet\`, run `python dads_extract.py --extract`, then `python dads_select_set.py --add --drone 35 --nodrone 100 --apply`.
- The shard contents in the table above are verified only for shards 01, 04 and 17.
