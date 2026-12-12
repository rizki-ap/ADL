# ADL Python reference pipeline

This is a floating-point reference for drone detection and drone-type classification. Every feature is a multiply-add, a log lookup or a compare, so the same chain can be rebuilt in fixed point on the DE10-Standard. See `publication/fpga_algorithm_review.md`.

```
WAV ─► mono, DC removed, 16 kHz
    ─► STFT 2048 / hop 512 (same size as GSL fft_2048)
    ─► per frame: 40 log-mel (frame-mean normalised), 13 MFCC,
                  whitened harmonic comb → harmonicity (dB) + f0,
                  flatness, centroid, low-band ratio, level
    ─► per 1 s window (0.5 s hop): mean / std / p90 → 116 features
    ─► stage 1: harmonicity threshold         (FPGA fabric, ~free)
    ─► stage 2: random forest, 64 trees, depth 10  (fabric or ARM)
    ─► optional: drone-type random forest (Salford classes)
```

## Files

| File | What it does |
|---|---|
| `adl/audio.py` | WAV reader for any PCM or float format; `load()` mixes to mono, removes DC and resamples to 16 kHz |
| `adl/features.py` | `FeatureConfig` and `FeatureExtractor` (frame features and window summary) |
| `adl/data.py` | Builds labelled windows from the DADS dev set and Salford, and caches the features |
| `adl/metrics.py` | AUC, and Pd at a given false-alarm rate |
| `train_detector.py` | Grouped cross-validation of stage 1 and stage 2, then trains and saves the detector |
| `train_classifier.py` | Drone-type classifier on Salford, with event-grouped cross-validation |
| `detect.py` | Runs the saved models on any WAV file and can save a spectrogram plot |
| `report_figures.py` | Redraws the figures in `report_fig/` from the saved out-of-fold scores |
| `report.md` | Report: method, results, limitations and next steps |

## Usage (PowerShell, from `D:\GitHub\ADL`)

```powershell
python -m pip install -U numpy scipy scikit-learn joblib matplotlib

python python\train_detector.py                  # DADS dev + Salford
python python\train_detector.py --no-salford     # DADS dev only
python python\train_classifier.py                # drone type (Salford, 4 classes)

python python\detect.py dataset\salford\wav\Ed_M3_10_F15_N_E_dw_ev5_M5.wav --classify --plot figures
python python\detect.py dataset\DADS\dev\*.wav --quiet --max 400
```

The first run extracts features into `build\feature_cache\`, which takes about 15 s for the 327 DADS dev files. Later runs reuse the cache. If you change `FeatureConfig`, the cache is rebuilt automatically.

Models are saved in `models\`: `detector_rf.joblib`, `classifier_rf.joblib` and JSON reports. Both `models\` and `build\` are git-ignored.

### detect.py options

| Option | Meaning |
|---|---|
| `--classify` | Also estimates the drone type, averaged over the detected windows |
| `--plot DIR` | Saves a spectrogram with p(drone) and harmonicity curves |
| `--threshold P` | Stage-2 threshold. The default is the one saved at 5 % false alarms |
| `--channel N` | Uses only channel N instead of the mono mix |
| `--max-gap S` | Merges detections separated by up to S seconds (default 1) |
| `--quiet` | Prints one summary per file |
| `--max N` | Processes at most N files (default 20). Wildcards are expanded by the script, so they work in PowerShell |

## Labels

- **DADS dev:** each clip has the label from `dev_metadata.csv`.
- **Salford:** each 1 s window within 20 dB of the file's loudest window counts as drone; the quieter windows are dropped as uncertain. Use `--salford-db` to change the 20 dB.
- **Groups for cross-validation:**
  - each long DADS clip is its own group;
  - short DADS clips are grouped in blocks of 100 rows of the same shard;
  - each Salford event (all 9 microphones) is one group.

## First results

These come from 327 DADS dev files plus 55 of the 174 Salford files, about 17.7 k windows. Validation is 5-fold recording-grouped cross-validation.

| | AUC | Pd @ 1 % FA | Pd @ 5 % FA | Pd @ 10 % FA |
|---|---|---|---|---|
| Stage 1: harmonicity only | 0.83 | 0.14 | 0.38 | 0.57 |
| Stage 2: random forest | 0.99 | 0.71 | 0.96 | 0.99 |
| Stage 2, DADS windows only | 0.99 | 0.74 | 0.96 | 0.99 |

- **Drone type** (Salford, 4 classes, 20 events, 3-fold event-grouped CV): 90 % of windows correct; 19 of 20 events correct by majority vote. Most errors are Yuneec windows predicted as Matrice 300.
- **Stage 1 alone is a gate, not a detector.** Use a low threshold that keeps most drones and passes only a fraction of the noise on to stage 2.

## Caveats

- Salford only has drone recordings. A model could learn "Salford site" instead of "drone". The DADS-only row shows the result does not depend on Salford, but no-drone audio recorded at the same kind of site is still missing.
- DADS no-drone audio comes from two shards (01, 02). A real outdoor background could raise the false alarms. That background includes wind, traffic, insects and generators.
- The classifier has only 3–7 events per drone, so treat its numbers as a sanity check.
- Al-Emadi audio is not used. Its licence forbids security and surveillance use.

## Next steps

1. Record your own outdoor background, and drones if possible, with the target microphone.
2. Use PCEN instead of frame-mean normalisation, for stationary noise.
3. Train a small CNN (int8, about 70 k parameters) on log-mel patches and compare it with the forest.
4. Add a fixed-point model of the features to check the bit widths before writing Verilog.
5. Add multichannel processing (SRP-PHAT direction) using the Salford 9-microphone line array.
