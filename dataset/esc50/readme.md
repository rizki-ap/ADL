# ESC-50: environmental sounds used as no-drone audio

ESC-50 is used in ADL only as **no-drone (negative) audio**, mainly for the hard negatives: helicopter, airplane, engine, chainsaw, wind, rain, insects, crickets, train and vacuum cleaner. `python/da_det_validate.py` uses it to measure false alarms per class and in the cross-dataset tests.

| | |
|---|---|
| Source | K. J. Piczak, "ESC: Dataset for Environmental Sound Classification", ACM Multimedia 2015, doi:10.1145/2733373.2806390 |
| Repository | https://github.com/karolpiczak/ESC-50 |
| Content | 2,000 clips × 5 s, 44.1 kHz mono, 50 classes × 40 clips, 5 folds (clips from the same Freesound recording share a fold) |
| Size | about 600 MB of audio (1.4 GB with git history) |
| **Licence** | **CC BY-NC 3.0** (non-commercial). Do not commit the audio, and keep any commercial use separate. The ESC-10 subset is CC BY 3.0. |

## Download

From `D:\GitHub\ADL`:

```powershell
git clone --depth 1 https://github.com/karolpiczak/ESC-50 dataset\esc50\ESC-50
```

`.gitignore` excludes `dataset/esc50/ESC-50/` (the clone), not this readme. The loader (`python/da_det_data.py`, `add_esc50`) reads `meta/esc50.csv` and `audio/*.wav`. It groups clips by their Freesound source file, so clips cut from one recording never fall on both sides of a train/test split.

## Is ESC-50 already inside DADS?

DADS's no-drone part is a mix of earlier datasets, so I checked whether the 192 no-drone clips in our DADS dev set are copies of ESC-50 clips. Each DADS clip was compared with every ESC-50 clip, first by spectral fingerprint and then by waveform cross-correlation of the 5 best candidates. The result is in `python/validation_report.md`, section 2.
