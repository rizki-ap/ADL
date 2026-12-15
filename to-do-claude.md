# To do: Claude

Work Claude does in this repo. Tick an item when it is done and add the date. Newest items go on top within each section.
Manual work (hardware, recordings, downloads, decisions) is in [to-do-edes.md](to-do-edes.md).

## Next

### Architecture refactor (`python/architecture.md`)
- [ ] **Hardware model `da_hw_*`:** `da_hw_mic.py` (sensitivity, self-noise, LFRO, clipping from the device file), `da_hw_adc.py` (PDM → CIC → FIR → counts, reusing the bit-exact model), `da_hw_run.py` (`_pa.wav` → counts WAV + `_hw.json`). Replaces the planned `da_gen_apply_adc.py`.
- [ ] **Detector split:** `da_det_prep` / `da_det_cls` / `da_det_loc` / `da_det_trk` with `da_det_config.py` + `da_det_config.toml`; a test that the hardware section matches `verilog/rtl/adl_cfg.vh`.
- [ ] Move the tests to pytest.

### Long range and array design (goal: 300 m for drones ≥ 2 kg; see `device/array_design.md`) — top priority
- [ ] **Range sweep on generated scenes:** drones (mini, mavic, fpv, h520e, m300) at 50–500 m, heights 30–120 m, backgrounds 35 / 45 / 55 dBA, through the current detector. This checks the estimated range table in `device/array_design.md`.
- [ ] **Device files for candidate arrays:** UMA-8 (exists), 16-mic flat ring, 16-mic spiral, 16-mic two-tier (12-mic ring r 0.75 m + 4-mic mast 0.6 m up). Add capsule entries for IM73D122, IM72D128 and IM69D130 (self-noise, sensitivity, LFRO).
- [ ] **Geometry comparison:** run the candidates through `ana_loc_on_synth.py`, extended to low elevations (0–25°) and 50–500 m. Compare detection range, direction error and elevation near the horizon; recommend one geometry.
- [ ] **Narrowband detector:** long FFTs that track the blade-pass harmonics over several seconds (expected 10–15 dB). Compare with the current 1 s random forest on Salford, UaVirBASE and generated long-range scenes.
- [ ] **Beamformed detection:** run the detector on the array's beam output toward the SRP peak instead of one mic (array gain for detection, not only direction).

### Generator (`python/da_gen_*`, see `python/generator.md` §8)
- [ ] **Spectral tilt in forward flight** (now the only realism give-away): real flyovers have ~1 dB more at 50–110 and 300–400 Hz and ~0.6 dB less at 3 kHz. Try in-plane periodic loading (fit on off-axis hover mics M1, M9) and a forward-flight harmonic slope. Target: centroid (real 359 Hz, generated 458 Hz), MFCC 3.
- [ ] M300: 2–4 kHz still 2 dB too bright on hovers (refit roll and wander jointly).
- [ ] Motor and ESC tones.
- [ ] Scintillation over long paths. Check against longer-range data (DDL, Western Sydney) once they are downloaded.
- [ ] Rerun the scoreboard after each step: realism AUC (now 0.994, v1.4), and the outdated ones: Pd vs SNR on generated drones (`ana_det_on_synth.py`, last v1.1), flyover octave levels (`ana_gen_vs_salford.py`, last v1.1).
- [ ] Stage 3 is now the hardware model `da_hw_*` (see Architecture refactor above).
- [ ] Only then: use generated audio in training, with a held-out real test set.

### Detector (`python/da_det_*`)
- [ ] Compute the `level` feature over 50–4000 Hz instead of all bins, so wind infrasound no longer drives `level_std`. Retrain, revalidate, and update the Verilog feature engine and model. Needs Edes's go-ahead (it changes the FPGA).
- [ ] Hard negatives (washing machine, chainsaw, engines): add more examples, and include Indonesian background noise once it is recorded.
- [ ] Cross-dataset gap (Salford+ESC → DADS AUC 0.81): domain augmentation; retrain with UMA-8 recordings once they exist.

### Locator
- [ ] Locator accuracy at the edges of detection: the 90 % error (11–19° at ≥ 10 dB) comes from just-detected far windows. Try confidence-weighted smoothing, a Kalman tracker in azimuth/elevation rate, and SRP with frequency weighting toward the drone's harmonics.
- [ ] Two-array triangulation (range and position), plus a sync tool for two UMA-8s (align the start and end impulses, fit the clock drift).
- [ ] **UaVirBASE locator, next:** the other 96 files (Back, Left, Right headings) — needs the laptop run or staging 12 GB; explain the bearing-dependent azimuth error (−7…+9°) and the 5° low elevation.
- [ ] UaVirBASE for the detector: the 4 ambient files as real negatives; drone files as positives at 10–28 m (high-pass first: 90 % of power < 100 Hz).
- [ ] Locator on real data: DDL (labels), Western Sydney (GPS), own UMA-8 flights (`util_align_flightlog.py` truth).
- [ ] Discrete noise sources (road, generator) in the generator, then revisit the background-map subtraction (`--bg`, off by default).

### Data
- [ ] DDL (Zenodo 6459183): download script, `dataset/ddl/readme.md`, a loader that reads labels from file names.
- [ ] DDL: find the 8-mic cube geometry (paper), write `device/mics/ddl.json`, a loader that joins 0.1 s clips by sequence ID, and run the locator against the file-name labels; review all 36 sessions.
- [ ] Western Sydney: narrowband tracking over many seconds to keep the Air 3 beyond 80 m; run the training sessions too if downloaded.
- [ ] DADS `--stream` option (read the parquet shards without a full download).

### FPGA (`verilog/`)
- [ ] Multichannel capture ring to the HPS (record with the deployed mics).
- [ ] 16-channel PDM front end (8 data lines, PDM clock 3.072 MHz for full mic SNR) for the chosen geometry, plus a direction-finder block (GCC-PHAT / SRP with sub-sample interpolation and mic weighting; reference: `da_det_array.py`). The UMA-8 7-channel layout is an intermediate step.
- [ ] Update the bit-exact model and testbench when the detector `level` feature changes.

## Done

### 2026-12-15
- [x] Architecture written (`python/architecture.md`): generator in Pa → hardware model `da_hw_*` → detector stages, file boundaries `_pa.wav`/`_pa.json` and counts WAV/`_hw.json`, FPGA partition, config rules.
- [x] Generator split into stages: `da_gen_drone` (+ `gen_lib/drones.toml`), `da_gen_kin`, `da_gen_src`, `da_gen_prop`, `da_gen_array`, `da_gen_env`, `da_gen_scene`, `da_gen_util`, `da_gen_io`; `da_gen_physic.py` is now a compatibility front. Outputs bit-identical to the old code (`test_gen_regression.py`, `test_data/gen_reference.npz`).
- [x] TOML config: `da_gen_config.py` + `da_gen_config.toml`, `da_gen_run.py` (`--set`, `--sweep`, `--print-config`, writes `_pa.wav` + `_pa.json` with the resolved config); `test_gen_config.py`; `test_separation.py` covers `da_hw_*`.

### 2026-12-14
- [x] Western Sydney test_1 (24 mics, GPS): channel order, sync and time base worked out; array pose fitted (8.5 m west of take-off, −1° vs authors' −5°). Direction error median 2.5° at 0–40 m, 6.4° at 40–80 m, lost beyond ~80 m (`ana_loc_wsu.py`, `python/loc_fig/WSU_*`).
- [x] DDL extracted and first look: 8 ch, 96 kHz, 0.1 s clips, labels in file names (`dataset/DDL-surrey/readme.md`); array geometry still missing.
- [x] Range and hardware study: 300 m SNR budget from calibrated Salford levels, microphone parameters and options (IM73D122, IM72D128, IM69D130, IM73A135, EM272), geometry options and a recommended 16-mic two-tier array → `device/array_design.md`.

### 2026-12-13 (night)
- [x] Locator: mic-direction weighting for directional mics (`da_det_array`, device `axis_az_deg`/`axis_el_deg`); UaVirBASE Front: median 9.9° → 7.7°, 90 % 51° → 12.3°, blocks within 20° 73 % → 94 %; low-elevation failures fixed. Ground-reflection steering and higher bands tried and dropped.
- [x] UaVirBASE locator run, Front heading (32 files): median direction error 9.9°, 73 % of 1 s blocks within 20°; azimuth unbiased (+3°), elevation 7° low, failures only at the lowest elevation (`ana_loc_uavirbase.py`, `python/loc_fig/`).
- [x] UaVirBASE reviewed: 132 labels checked (128 Mavic 3 Cine hovers = 32 positions × 4 headings, 4 ambient), `device/mics/uavirbase.json`, `dataset/uavirbase/readme.md`, flatten script `util_uavirbase_flatten.py`, `.gitignore`; first locator check finds the drone (13° azimuth bias).

### 2026-12-13 (evening)
- [x] Generator v1.4: high-order harmonics above 2 kHz (`harm_hf_roll`, `harm_hf_jitter`, `harm_hf_mod`) fitted per drone on hovers (`ana_gen_fit_hf.py`). The 3–4 kHz flicker give-away is gone; realism AUC 0.994 (spectral tilt left).
- [x] Diffuse ambient-noise layer (`da_gen_add_noise.py --layers diffuse`): physical inter-mic coherence, no false zenith source.
- [x] Locator `da_det_locate.py`: detector-gated SRP-PHAT, gated tracking, `--truth` errors, optional `--bg`.
- [x] `ana_loc_on_synth.py`: median direction error 5–8° at SNR ≥ 10 dB on generated UMA-8 passes; detection limits below 5 dB; background subtraction off by default (it removes the faint drone).
- [x] `util_rec_uma8.py` (UMA-8 recording + metadata JSON) and `util_align_flightlog.py` (flight log → array-frame truth with sound travel time).

### 2026-12-13
- [x] UMA-8 as the default sensor:
  - `device/mics/uma8.json`;
  - `python/da_det_array.py` (geometry, channel map, sensitivity, GCC-PHAT, SRP-PHAT);
  - detector uses the centre mic;
  - generator `--mics uma8` and self-noise floor;
  - `test_array.py`;
  - docs.
- [x] Generator v1.3:
  - infrasound layer (`da_gen_add_noise.py --infra-db`);
  - matched background and `--cache` in `ana_gen_realism.py`;
  - fpv `ct` from flyover tones;
  - m300 `turb_fwd`;
  - realism AUC 1.000 → 0.988.
- [x] Generator v1.2, time fluctuation:
  - `ana_gen_fluct.py`;
  - per-drone `load_mod` fitted on hovers;
  - attitude, wander and common-rpm options;
  - finding: real `level_std` is mostly wind infrasound.
- [x] Dataset docs:
  - `dataset/readme.md` rewritten (detector and locator candidates, setups, licences);
  - `dataset/wsu/readme.md`;
  - `util_wsu_download.py`;
  - `.gitignore` entry.

### Earlier
- [x] Generator v1.1: periodic loading, rpm spread and turbulence fitted to Salford hovers (`ana_gen_fit_hover.py`).
- [x] Physics generator `da_gen_physic.py` (BEM-lite and compact FW-H, ground reflection, ISO 9613 absorption), with stages 1 and 2 and `test_gen_physics.py`.
- [x] File naming and separation rule (`da_gen_*` / `da_det_*`, `test_separation.py`).
- [x] Phase 1 validation (`da_det_validate.py`, `validation_report.md`) and quick fixes from the external review.
- [x] Verilog for the DE10-Nano (PDM, CIC, FIR, feature engine with GSL `fft_2048`), bit-exact model, HPS C forest, `verilog/docs/adl_fpga.md`.
- [x] Python detector and classifier (features, random forest, grouped CV), `report.md`.
- [x] Dataset readmes (DADS, Salford, Al-Emadi, ESC-50) and the DADS dev set.
