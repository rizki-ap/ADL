# ADL Python: drone-sound generator and drone detector

This folder holds two independent pipelines plus analysis, tests and utilities, organised like the GSL repo (`gs_gen_*` / `gs_det_*`).

| Prefix | Pipeline | Reads | Writes |
|---|---|---|---|
| `da_gen_*` | **Generator**: physics-based drone sound | its own parameters; real noise WAVs | `<name>_clean.wav` / `_noisy.wav` (float32, Pa) + a `.json` with every parameter and the ground truth |
| `da_det_*` | **Detector**: features, random forest, validation | **WAV files only** (plus its own models and configs) | detections, models, reports |
| `ana_*` | Analysis: may use both pipelines and score the detector against the generator's ground truth | both | figures, tables |
| `test_*` | Checks (physics, separation) | — | PASS / FAIL |
| `util_*` | Dataset and plotting tools | — | — |

**Hard rule (as in GSL):** no `da_det_*` file imports a `da_gen_*` module or reads a generator `.json`. The detector only ever sees a `.wav`, exactly like a real system, so detection results on generated audio are honest. No `da_gen_*` file imports a `da_det_*` module. `python python\test_separation.py` checks this, including the FPGA model and simulation scripts in `verilog/`.

## Generator (`da_gen_*`)

| File | Role |
|---|---|
| `da_gen_physic.py` | Shared physics library, imported by every `da_gen_*` file. Covers air (speed of sound, density, ISO 9613-1 absorption), drone presets and rotor loads, the compact Ffowcs Williams–Hawkings solver (loading and thickness noise in retarded time), and the flight scene (trajectory, attitude, microphones, ground reflection). Details in `generator.md`. |
| `da_gen_clean_signal.py` | **Stage 1**, physics only: a drone hovers or flies past one or more microphones. Writes `<name>_clean.wav` (float32, actual pascals, one channel per microphone) and `<name>_clean.json` (all parameters and the ground truth: drone track, range and delay per microphone, rpm and BPF per rotor). |
| `da_gen_add_noise.py` | **Stage 2**, environment only. Adds any combination of noise layers: `real` (no-drone recordings, a separate segment per microphone), `pink`, `wind` (gusty, per microphone) and the microphone noise floor. The level is set by a target SNR or an absolute level. Writes `<name>_noisy.wav` and `<name>_noisy.json`. |

The run order is stage 1, then stage 2. A stage 3 for the microphone and ADC (PDM, sensitivity, clipping), like GSL's `gs_gen_apply_adc.py`, is not written yet.

```powershell
python python\da_gen_clean_signal.py --list                                     # drone presets
python python\da_gen_clean_signal.py --drone mavic --path flyover --height 10 --speed 15 --plot -o dataset\synth\mavic_fly
python python\da_gen_add_noise.py dataset\synth\mavic_fly_clean.wav --layers pink,wind --snr 0 --floor-db 25
python python\da_gen_clean_signal.py --drone m300 --path hover --height 30 --offset 80 --mics salford -o dataset\synth\m300_hover
```

**Noise and the detector:** if you use the `real` noise layer to test the detector, take noise the detector was **not** trained on. The DADS dev no-drone clips and ESC-50 are both in its training data now. The synthetic layers (`pink`, `wind`, floor) are safe.

## Detector (`da_det_*`)

**Target sensor:** the miniDSP UMA-8 (`device/mics/uma8.json`, see `device/mics/readme.md`). The detector uses its centre microphone; the locator uses all seven. Use `--array` to point at another device file.

```
WAV ─► mono, DC removed, 16 kHz, DC blocker ~5 Hz (same as the FPGA)
    ─► STFT 2048 / hop 512 (same size as GSL fft_2048)
    ─► per frame: 40 log-mel (frame-mean normalised), 13 MFCC,
                  whitened harmonic comb → harmonicity (dB) + f0,
                  flatness, centroid, low-band ratio, level
    ─► per 1 s window (0.5 s hop): mean / std / p90 → 116 features
    ─► detector: random forest, 64 trees, depth 10, p(drone) > threshold
                 (harmonicity is one of its features; a harmonicity-only
                  threshold is scored as a baseline, it is not a gate)
    ─► optional: drone-type random forest (Salford classes)
```

| File | Role |
|---|---|
| `da_det_audio.py` | WAV reader for any PCM or float format; `load()` takes the array's detector mic (UMA-8 centre) for files in the array layout, else mixes to mono; removes DC and resamples to 16 kHz |
| `da_det_array.py` | **The target microphone array** (default UMA-8, from `device/mics/uma8.json`): geometry, channel map, sensitivity (dBFS → Pa), TDOA limits; GCC-PHAT and SRP-PHAT direction of arrival (locator baseline). `python python\da_det_array.py rec.wav --doa` |
| `da_det_features.py` | `FeatureConfig` and `FeatureExtractor` (frame features and window summary) |
| `da_det_data.py` | Labelled windows from the DADS dev set, Salford and ESC-50, with a feature cache |
| `da_det_metrics.py` | AUC, and Pd at a given false-alarm rate |
| `da_det_train.py` | Grouped cross-validation of the detector and of the harmonicity-only baseline, then trains and saves the detector |
| `da_det_train_classifier.py` | Drone-type classifier on Salford, with event-grouped cross-validation |
| `da_det_detect.py` | Runs the saved models on WAV files; optional spectrogram plot |
| `da_det_validate.py` | Phase 1 validation: held-out test, cross-dataset, alarms per hour, detection vs SNR, mixed-drone training |
| `da_det_report_figures.py` | Redraws `report_fig/` from the saved out-of-fold scores |
| `report.md`, `validation_report.md` | Detector reports. Read `validation_report.md` before quoting `report.md`. |

```powershell
python -m pip install -r requirements.txt
git clone --depth 1 https://github.com/karolpiczak/ESC-50 dataset\esc50\ESC-50   # optional, no-drone audio
python python\da_det_train.py                    # DADS dev + Salford (+ ESC-50 if present)
python python\da_det_train_classifier.py         # drone type (Salford, 4 classes)
python python\da_det_validate.py                 # held-out / cross-dataset / alarms per hour / SNR
python python\da_det_detect.py dataset\salford\wav\Ed_M3_10_F15_N_E_dw_ev5_M5.wav --classify --plot figures
python python\da_det_detect.py dataset\DADS\dev\*.wav --quiet --max 400
```

- **Feature cache:** features are cached in `build\feature_cache\`. The cache is rebuilt when `FeatureConfig` changes.
- **Models:** saved in `models\`. Both folders are git-ignored.

`da_det_detect.py` options:

| Option | Meaning |
|---|---|
| `--classify` | Also estimates the drone type, averaged over the detected windows |
| `--plot DIR` | Saves a spectrogram with p(drone) and harmonicity curves |
| `--threshold P` | Detector threshold on p(drone). The default is the one saved at 5 % false alarms |
| `--channel N` | Uses only channel N instead of the mono mix |
| `--max-gap S` | Merges detections separated by up to S seconds (default 1) |
| `--quiet` | Prints one summary per file |
| `--max N` | At most N files (default 20). Wildcards work in PowerShell. |

**Labels and grouping:**

- **DADS:** labels come from `dev_metadata.csv`.
- **Salford:** a window counts as drone if it is within 20 dB of the file's loudest window.
- **Cross-validation groups:**
  - each long DADS clip is one group;
  - short DADS clips are grouped in blocks of 100 rows;
  - each Salford flight event is one group;
  - each ESC-50 source recording is one group.

## Analysis, tests, utilities

| File | Role |
|---|---|
| `test_gen_physics.py` | The generator against closed-form results: Gutin rotor noise, rotating-monopole thickness noise, Doppler, spreading, and the ISO 9613 absorption table. |
| `test_separation.py` | Checks the generator/detector rule. |
| `test_array.py` | The UMA-8 device file, channel map, GCC-PHAT / SRP-PHAT on far sources, and direction finding on generated drones (hover and flyover). |
| `ana_gen_fit_hover.py` | Fits each drone's periodic loading, rpm spread, turbulence and C_T to the Salford hovers. |
| `ana_gen_fluct.py` | Time fluctuation, real vs generated hovers (level drift, band and tone fluctuation, rpm jitter); `--fit` sets each drone's `load_mod`. |
| `ana_gen_vs_salford.py` | Generated vs real Salford flyovers (octave bands, spectrograms): the independent check. |
| `ana_gen_realism.py` | Can a classifier tell generated from real drone windows? Reports AUC and the giveaway features. |
| `ana_det_on_synth.py` | Generates flyovers at several distances, runs the detector on the WAV only, then scores it with the JSON. |
| `util_esc50_overlap.py` | Finds DADS no-drone clips that are copies of ESC-50 clips. |
| `util_plot_wav.py` | Plots any WAV, including float pascals (`--pa`). |
