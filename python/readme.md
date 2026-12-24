# ADL Python: drone-sound generator and drone detector

This folder holds two independent pipelines plus analysis, tests and utilities, organised like the GSL repo (`gs_gen_*` / `gs_det_*`).

| Prefix | Pipeline | Reads | Writes |
|---|---|---|---|
| `da_gen_*` | **Generator**: physics-based drone sound | its own parameters; real noise WAVs | `<name>_clean.wav` / `_noisy.wav` (float32, Pa) + a `.json` with every parameter and the ground truth |
| `da_det_*` | **Detector**: features, random forest, validation | **WAV files only** (plus its own models and configs) | detections, models, reports |
| `ana_*` | Analysis: may use both pipelines and score the detector against the generator's ground truth | both | figures, tables |
| `test_*` | Checks (physics, separation) | — | PASS / FAIL |
| `util_*` | Dataset and plotting tools | — | — |

**Hard rule (as in GSL):** no `da_det_*` file imports a `da_gen_*` module or reads a generator `.json`. The detector only ever sees a `.wav`, exactly like a real system, so detection results on generated audio are honest. No `da_gen_*` file imports a `da_det_*` module. The hardware model (`da_hw_*`) imports neither. `python python\test_separation.py` checks this, including the FPGA model and simulation scripts in `verilog/`.

## Generator (`da_gen_*`)

| File | Role |
|---|---|
| `da_gen_run.py` | **One run from a TOML config** (`da_gen_config.toml` + more files + `--set section.key=value` overrides; `--sweep key=v1,v2,...`). Writes `<name>_pa.wav` (drone + environment, float32 Pa, one channel per mic) and `<name>_pa.json` (ground truth + the fully resolved config). |
| `da_gen_config.py` / `da_gen_config.toml` | Config sections `run`, `drone`, `flight` (flyover, hover, circle, climb, waypoints), `sensor`, `air`, `ground` (constant or impedance, default grass), `atmosphere` (turbulence, refraction), `source`, `environment`; unknown keys are errors; `--print-config` shows the resolved config. |
| `da_gen_drone.py` + `gen_lib/drones.toml` | Drone library: `DroneSpec` and the presets (mini, mavic, mini2, air3, phantom4, fpv, h520e, m300) read from TOML. Add a drone type by adding a table. |
| `da_gen_kin.py` | Kinematics: paths (hover, flyover; v1.7 `Track` for any way-point path, `circle`, `climb`), flight physics along a Track (thrust vector → attitude, climb inflow → rotor speed, vortex ring), position wander, steady rotor loads, rotor speeds, blade-element positions and velocities. |
| `da_gen_src.py` | Source: unsteady blade loading (periodic distortion, high-order harmonics, turbulence, load drift, blade-to-blade differences → shaft-order tones) → forces on each blade element. |
| `da_gen_prop.py` | Propagation: air (speed of sound, density, ISO 9613-1 absorption), compact FW-H radiation in retarded time, ground image (constant or v1.7 impedance ground with the spherical-wave coefficient), turbulence (scintillation, coherence loss), refraction shadow zone, absorption filter, decimation. |
| `da_gen_array.py` | Sensor geometry from `device/mics/*.json` (default UMA-8) or simple layouts (`single`, `salford`, `lineN:d`). |
| `da_gen_env.py` | Environment: noise layers (`real`, `pink`, `diffuse`, `wind`, infrasound, capsule floor) and `environment()`, which mixes them to a target SNR or level. |
| `da_gen_scene.py` | `Options` and `simulate()`: runs kinematics → source → propagation for every blade element, drawing random numbers in a fixed order. |
| `da_gen_physic.py` | Compatibility front: re-exports the stage modules, so `import da_gen_physic as phys` (analysis scripts, `drone_catalog/`) keeps working. |
| `da_gen_util.py`, `da_gen_io.py` | Band-limited noise helpers, rotations; WAV / JSON writers. |
| `da_gen_clean_signal.py` | Two-step route, **stage 1**, physics only: a drone hovers or flies past one or more microphones. Writes `<name>_clean.wav` (float32, actual pascals, one channel per microphone) and `<name>_clean.json` (all parameters and the ground truth: drone track, range and delay per microphone, rpm and BPF per rotor). |
| `da_gen_add_noise.py` | Two-step route, **stage 2**, environment only (calls `da_gen_env.environment`). Adds any combination of noise layers: `real` (no-drone recordings, a separate segment per microphone), `pink`, `diffuse` (isotropic ambient field with the physical inter-mic coherence: use it for arrays and the locator), `wind` (gusty, per microphone), the infrasound layer (`--infra-db`) and the microphone noise floor (default: the UMA-8 capsule's self-noise). The level is set by a target SNR or an absolute level. Writes `<name>_noisy.wav` and `<name>_noisy.json`. |

| `da_hw_mic.py` | Hardware model, capsule: Pa → full scale (sensitivity, per-capsule tolerance, low-frequency roll-off, self-noise, clipping) from the device file. |
| `da_hw_adc.py` | Hardware model, converter: FPGA CIC4/48 + FIR response and rounding to 16 or 24 bit (`fast`), or the bit-true `verilog/model` path (`bitexact`). |
| `da_hw_run.py` | `<name>_pa.wav` → `<name>.wav` (counts) + `<name>_hw.json`; never reads the generator JSON. |

The stages, the hardware model (`da_hw_*`) and the detector stages are described in `architecture.md`.

The run order is stage 1, then stage 2. A stage 3 for the microphone and ADC (PDM, sensitivity, clipping), like GSL's `gs_gen_apply_adc.py`, is not written yet.

```powershell
python python\da_gen_run.py                                                    # python\da_gen_config.toml
python python\da_gen_run.py --set drone.type=m300 --set flight.height_m=50 --set environment.snr_db=0
python python\da_gen_run.py --sweep flight.offset_m=0,50,100,200 --set drone.type=m300
python python\da_gen_clean_signal.py --list                                     # drone presets
python python\da_gen_clean_signal.py --drone mavic --path flyover --height 10 --speed 15 --plot -o dataset\synth\mavic_fly
python python\da_gen_add_noise.py dataset\synth\mavic_fly_clean.wav --layers diffuse,wind --weights 0.8,0.2 --snr 10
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
| `da_det_narrowband.py` | Narrowband detector, stage 1: blade-pass harmonic series tracked over 5 s (work in progress, see `narrowband.md`) |
| `da_det_beam.py` | Beamformed narrowband detection: delay-and-sum beams (12 azimuths, 10° elevation) from the device geometry, a site-learned narrowband map per beam, random forest on the reference mic |
| `da_det_combined.py` | **Combined detector:** random forest (≥ 0.95) OR site-adaptive narrowband + stage 2; alarm on 6 of 8 decisions; learns the first minute after start-up |
| `da_det_adapt.py` | Site learning: the first minute after start-up is learned as background (per-BPF map + site threshold), then slow adaptation while quiet |
| `da_det_nb_train.py` | Narrowband stage 2: drone / not-drone classifier on the tracked series, trained on real audio with 5-fold CV |
| `da_det_locate.py` | **Locator**: detector-gated SRP-PHAT per window, gated tracking, optional background-map subtraction (`--bg`); writes `<wav>_loc.csv`; `--truth` compares with a flight-log truth CSV |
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

## Locator (`da_det_locate.py`, `da_det_array.py`)

Direction finding with the UMA-8 (azimuth and elevation, no range with one array). Per detector window: detection on the centre mic → SRP-PHAT map over 500–3900 Hz → peak → gated, smoothed track over the drone windows only.

```
python python\da_det_locate.py rec.wav                        # writes rec_loc.csv
python python\da_det_locate.py rec.wav --truth rec_truth.csv  # + error vs a flight log (util_align_flightlog.py)
```

On generated passes (`ana_loc_on_synth.py`: mavic ×2, mini, m300 and fpv passing at 15–80 m horizontally and 20–60 m up; SNR = loudest second, 50–4000 Hz; direction error = great-circle angle of the track):

| SNR (dB) | Windows detected | Median error, diffuse noise | 90 % error, diffuse noise | Median / 90 % error, common noise |
|---|---|---|---|---|
| 20 | 62 % | 5.1° | 10.9° | 4.8° / 8.8° |
| 10 | 41 % | 8.2° | 18.6° | 8.1° / 29.1° |
| 5 | 19 % | 9.8° | 24.4° | 14.5° / 44.8° |
| 0 | 6 % | 18.7° | 25.9° | 30.8° / 44.8° |
| -5 | 4 % | 21.6° | 41.5° | 45.1° / 52.6° |

- **At 10 dB and above the direction is good to 5–8° (median)**; the 90 % tail (11–19°) comes from the far ends of each pass, where the drone is just detected.
- **Detection, not direction, is the limit:** below 5 dB few windows are detected, so there is little to locate.
- **Noise model matters:** with the old `pink` layer (half of it identical on all mics = a source straight overhead) errors at low SNR are twice as large; the physical `diffuse` field does not pull the direction to the zenith. Real ambient noise is close to diffuse, plus discrete sources.
- **Background-map subtraction (`--bg`) is off by default:** the windows the detector calls drone-free still contain the faint drone, so its direction gets subtracted. Keep it for steady noise sources (a road, a generator) once real recordings show they matter.
- **First real test (UaVirBASE, 32 hover positions, 3.4 m array of 8 shotgun mics):** median direction error 7.7°, 90 % 12.3°, 94 % of 1 s blocks within 20°, with each mic pair weighted by the mics' pointing directions (without it: 9.9° / 51° / 73 %). See `dataset/uavirbase/readme.md`.
- **Western Sydney (24 mics, 1.3 m 3-D array, DJI Air 3, GPS truth):** median direction error 2.5° within 40 m and 6.4° at 40–80 m; beyond ~80 m the drone is lost. See `dataset/wsu/readme.md`.
- The table above is generated and noise-free in geometry: no wind on the array, no reflections other than the ground, perfect mic positions. Real recordings (DDL, Western Sydney, own UMA-8 flights) are the real test.

## Analysis, tests, utilities

| File | Role |
|---|---|
| `test_gen_physics.py` | The generator against closed-form results: Gutin rotor noise, rotating-monopole thickness noise, Doppler, spreading, and the ISO 9613 absorption table. |
| `test_separation.py` | Checks the generator / hardware-model / detector rule. |
| `test_gen_regression.py` | The split generator reproduces the outputs recorded before the split (`test_data/gen_reference.npz`); `--record` after an intended physics change. |
| `test_gen_config.py` | Config loading, errors on unknown keys and wrong types, overrides, `run()` = `simulate()`, resolved-config round trip. |
| `ana_gen_fit_hf.py` | Fits the high-order harmonics (above 2 kHz: roll-off, azimuth wander, level bursts) per drone on the Salford hovers → `gen_fig/hf_fit.json` |
| `ana_loc_uavirbase.py` | Locator direction finding on UaVirBASE (real, labelled): per-file and overall errors, signed errors per bearing and geometry → `loc_fig/uavirbase.*`; `--rotation Front` for 32 files |
| `ana_loc_wsu.py` | Locator on the Western Sydney 24-mic recordings vs the drone GPS log: aligns the 4 recorders, fits the array pose, errors by slant range → `loc_fig/WSU_*` |
| `ana_loc_on_synth.py` | Locator on generated UMA-8 passes at several SNRs, diffuse vs common noise → `gen_fig/loc_on_synth.json/.png` |
| `util_rec_uma8.py` | Records the UMA-8 (8 raw channels, 48 kHz, 24 bit) with a metadata JSON (site, GPS, array heading, drone, notes); level meter, clipping and silent-channel warnings |
| `util_ddl_index.py` | DDL: index all 62k clips from their file names and condense them to 1 s spectra (`dataset/DDL-surrey/derived/`); `--join` writes joined 16 kHz recordings |
| `util_uavirbase_flatten.py` | Renames the UaVirBASE download (`<folder>/output.wav`, `label.json`) to `dataset/uavirbase/uavirbase_<folder>.wav/.json`; `--dry-run` |
| `util_align_flightlog.py` | DJI / AirData flight log + recording JSON → `<rec>_truth.csv`: azimuth/elevation in the array frame and range per 0.1 s, with sound travel time; `--offset` for clock alignment |
| `test_array.py` | The UMA-8 device file, channel map, GCC-PHAT / SRP-PHAT on far sources, and direction finding on generated drones (hover and flyover). |
| `ana_gen_fit_hover.py` | Fits each drone's periodic loading, rpm spread, turbulence and C_T to the Salford hovers. |
| `ana_gen_fluct.py` | Time fluctuation, real vs generated hovers (level drift, band and tone fluctuation, rpm jitter); `--fit` sets each drone's `load_mod`. |
| `ana_gen_vs_salford.py` | Generated vs real Salford flyovers (octave bands, spectrograms): the independent check. |
| `ana_gen_realism.py` | Can a classifier tell generated from real drone windows? Reports AUC and the giveaway features. |
| `ana_gen_vs_salford_track.py` | Generator vs whole Salford flyovers (10–150 m, elevation down to ~4°, calibrated): tones and band level by elevation → `gen_fig/salford_track.*`; fits `inplane` |
| `ana_det_combined.py` | Combined detector end to end: Western Sydney, steady machine, DDL (stage 2 out of fold), new drone-free sounds after learning, `--range` generated drones 0–300 m → `gen_fig/combined*.json` |
| `ana_det_adapt.py` | Site-learning tests: Western Sydney (learn before take-off, then the flight) and a steady machine background with a real drone added → `gen_fig/adapt.json` |
| `ana_det_ddl.py` | Both detectors on real drones at 10–250 m (DDL joined recordings): random-forest detection and narrowband tracking by range → `gen_fig/ddl_detect.*` |
| `ana_gen_vs_ddl.py` | Generator vs DDL (Mini 2 to 150 m, Phantom 4 Pro to 250 m, 30 m altitude, down to 7°): visible blade-pass tones by elevation; v1.7 flies the labelled tracks (orbits), `--hover` = v1.6 → `gen_fig/ddl_compare.*` |
| `ana_det_beam.py` | Array gain and beamformed detection for uma8 / ring16 / twotier16 at 100–300 m (cached scenes) → `gen_fig/beam_<array>.json` |
| `ana_gen_vs_wsu.py` | Generator vs the Western Sydney GPS flight (Air 3, 8–130 m): harmonic levels, hidden-tone scoring, 1/3 octaves, blade-pass frequency vs climb rate; v1.7 flies the GPS track, `--straight` = v1.6 → `gen_fig/wsu_compare.*` |
| `ana_gen_validation.py` | **One validation table** for the paper: reads the Salford, WSU and DDL comparison results (no simulation), writes one per-window CSV with shared columns and the tables per data set × drone × elevation band (band level, tone visibility, fit / held-out), v14 vs v15 → `gen_fig/validation_*` |
| `ana_det_range.py` | Detection range: hovering drones at 0–200 m and 30–120 m height against 35/45/55 dBA synthetic backgrounds, detector on the WAV only → `gen_fig/det_range.json/.png` and range tables; drone signals cached in `dataset/synth/det_range` |
| `ana_det_on_synth.py` | Generates flyovers at several distances, runs the detector on the WAV only, then scores it with the JSON. |
| `util_esc50_overlap.py` | Finds DADS no-drone clips that are copies of ESC-50 clips. |
| `util_plot_wav.py` | Plots any WAV, including float pascals (`--pa`). |
