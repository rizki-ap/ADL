# To do: Claude

Work Claude does in this repo. Tick an item when it is done and add the date. Newest items go on top within each section.
Manual work (hardware, recordings, downloads, decisions) is in [to-do-edes.md](to-do-edes.md).

## Next

### Architecture refactor (`python/architecture.md`)
- [ ] **Detector split:** `da_det_prep` / `da_det_cls` / `da_det_loc` / `da_det_trk` with `da_det_config.py` + `da_det_config.toml`; a test that the hardware section matches `verilog/rtl/adl_cfg.vh`.
- [ ] Move the tests to pytest.

### Long range and array design (goal: 300 m for drones ≥ 2 kg; see `device/array_design.md`) — top priority
- [ ] **Combined detector, next** (done 24 Dec: `da_det_combined.py`, see `python/narrowband.md`; rural range 2–3× the random forest: Matrice 300 191 m, H520E / FPV 161 m, Mavic 155 m):
  - 300 m: beamformed detection gave 8.6 dB and M300 to 200–250 m (24 Dec); 300 m needs more (longer integration, two nodes);
  - Mini 2 in suburban noise: the random forest helped (66–74 % at 30–100 m) but alarms on ~20 % of loud non-drone events → a stage 2 for the random forest, or per-site choice;
  - longer generated scenes (≥ 30 s, flyovers), so the persistence rule is tested in the range sweep too;
  - stage 2 rejects drones mixed into the synthetic background at low SNR: check the synthetic background.
- [ ] Range sweep with real background recordings (once Edes records the site) and with flyovers instead of hovers; the background spectrum moves the result by up to ~10 dB.
- [ ] Why the random forest is erratic within ±5 dB of its threshold (hit rate 0 ↔ 1 between neighbouring scenes): check ground-notch and absorption shape effects on the features.
- [ ] **Device files for candidate arrays:** UMA-8 (exists), 16-mic flat ring, 16-mic spiral, 16-mic two-tier (12-mic ring r 0.75 m + 4-mic mast 0.6 m up). Add capsule entries for IM73D122, IM72D128 and IM69D130 (self-noise, sensitivity, LFRO).
- [ ] **Geometry comparison:** run the candidates through `ana_loc_on_synth.py`, extended to low elevations (0–25°) and 50–500 m. Compare detection range, direction error and elevation near the horizon; recommend one geometry.
- [ ] **Narrowband detector, details:** long FFTs that track the blade-pass harmonics over several seconds (expected 10–15 dB). Compare with the current 1 s random forest on Salford, UaVirBASE and generated long-range scenes.

### Generator (`python/da_gen_*`, see `python/generator.md` §8)
- [ ] DDL array geometry for the locator (Edes: paper or authors).
- [ ] Edes: rerun `ana_gen_realism.py` with v1.7 (v1.5 gave AUC 0.998, v1.4 0.994).
- [ ] Generator: WSU tones too visible at 50–80 m (0.44–0.53 vs 0.22) and too faint at 80–140 m (0.11–0.14 vs 0.23); Salford tracks at 3–6° too visible for M300 / H520E / FPV. Check with turbulence on in the track script; site-dependent turbulence strength.
- [ ] Generator: downwash pseudo-noise on a ground mic near overhead (broadband < 90 Hz); only matters for close passes.
- [ ] FPGA front end word length: IM69D130 self-noise (−105 dBFS) is below the s16 rounding floor (−101 dBFS rms); shift the FIR output 2 bits less or carry 24 bits (`da_hw_adc.py` shows it). Needs Edes's go-ahead.
- [ ] Beamformed detection, next: longer scenes (≥ 30 s), more seeds, generator v1.7 scenes; range sweep with the beams; direction-aware stage 2.
- [ ] **Spectral tilt in forward flight** (now the only realism give-away): real flyovers have ~1 dB more at 50–110 and 300–400 Hz and ~0.6 dB less at 3 kHz. Try in-plane periodic loading (fit on off-axis hover mics M1, M9) and a forward-flight harmonic slope. Target: centroid (real 359 Hz, generated 458 Hz), MFCC 3.
- [ ] Motor and ESC tones.
- [ ] Rerun the scoreboard after each step: realism AUC (Edes), Pd vs SNR on generated drones (`ana_det_on_synth.py`, last v1.1). Flyover octaves, Salford tracks, WSU, DDL rerun for v1.7 (24 Dec).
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

### 2026-12-24 (later)
- [x] **Generator v1.7** (`python/generator.md` 3e):
  - Any flight path (`Track`, `circle`, `climb`, way-points; config `flight.path`), flown with thrust-vector attitude, climb inflow → rotor speed, vortex-ring loss in descent, and controller activity. WSU blade-pass frequency in climbs 206 real / 208 generated Hz (v1.6: 168), slow descent 174 / 173 Hz.
  - Impedance ground (Delany–Bazley, spherical wave), turbulence (scintillation, coherence loss) and a refraction shadow-zone option. Grass and turbulence are on in scene runs.
  - Shaft-order tones (`blade_var`), forward-flight HF factor (`harm_hf_fwd`), M300 roll-off refit.
  - `ana_gen_vs_wsu.py` flies the GPS track; `ana_gen_vs_ddl.py` flies the labelled orbits (DDL Phantom 4 tones within 1.7 dB to 160 m; visible beyond 65 m 0.20 real / 0.18 generated, v1.6 0.29).
  - Salford octaves rms 4.5 → 3.0 dB; Salford tracks unchanged (1.3 / 1.0 dB); FPV tones at 6–12° 0.75 vs 0.67 real (v1.6 0.96).
  - Regression reference re-recorded (plus a track case); new physics tests.
- [x] **Hardware model** `da_hw_mic.py`, `da_hw_adc.py`, `da_hw_run.py`: capsule from the device file, FPGA CIC + FIR response (fast, 16 / 24 bit) or bit-true through `verilog/model`; levels agree within 0.01 dB.
- [x] **Beamformed detection** (`da_det_beam.py`, `ana_det_beam.py`, `device/mics/ring16.json`, `twotier16.json`): array gain 8.6 dB (16-mic ring), 8.1 dB (two-tier), 2.2 dB (UMA-8). Rural 35 dBA: M300 to 200 m on the 16-mic beams (one mic ~150 m); 300 m not reached.

### 2026-12-24
- [x] Combined detector (`da_det_combined.py`): random forest (≥ 0.95) OR site-adaptive narrowband + stage 2 (0.8 after learning), alarm on 6 of 8 decisions. `ana_det_combined.py`: stage 2 out of fold; WSU 0 % false alarms, 89–100 % to 50 m; DDL Phantom 4 71 / 24 % at 130–160 / 160–210 m; new drone-free sounds after learning: 4–6 % of loud events alarm; generated drones in rural background: Matrice 300 191 m, H520E / FPV 161 m, Mavic 155 m (random forest alone 153 / 64 / < 30 / 64 m). `da_det_adapt.py` split into learn() / detect().

### 2026-12-18
- [x] Realism check of v1.5 (Edes's run): AUC 0.994 → 0.998, spectral tilt a little worse. Cause: `inplane` scaled the whole unsteady load. Generator v1.6: in-plane share only on blade-pass harmonics 1–4; refitted (Mini 0.2, M300 0.4, H520E 0.6, FPV 0.8, Phantom 4 0.2, Air 3 0.4). Salford tracks at 3–25° still 1.3 dB rms; DDL, WSU and the 0–300 m sweep rerun (within 1 dB). Regression reference re-recorded.

### 2026-12-17 (evening)
- [x] Site learning (`da_det_adapt.py`, Edes's idea): the first minute after start-up is learned as background (per-BPF map, site threshold, slow adaptation while quiet). Western Sydney: false alarms 100 % → 3 %, drone still detected to 50 m (69 % at 50–80 m); steady machine background: 0 % false alarms, Salford hover detected 32 / 84 / 96 % at −10 / −5 / 0 dB (`ana_det_adapt.py`).
- [x] Narrowband stage 2 trained (`da_det_nb_train.py`, gradient-boosted trees): DDL, Western Sydney and UaVirBASE added as drone data; mains-hum and fast-tracker features; hum-locked on-site decisions left out. Out of fold: Phantom 4 Pro 69 / 28 % at 130–160 / 160–210 m (random forest 14 / 5 %). DADS no-drone sets the threshold (3.3 % false alarms there, 0 % on ESC-50). Model in `models/narrowband_cls.joblib` (not in git), report `python/gen_fig/narrowband_cv.json`.
- [x] Narrowband detector stage 1 (`da_det_narrowband.py`) and stage-2 trainer (`da_det_nb_train.py`); real-drone check on DDL (`ana_det_ddl.py`, `gen_fig/ddl_detect.*`): Phantom 4 Pro tracked on its BPF in 99 % / 61 % / 41 % of decisions at 130–160 / 160–210 / 210–260 m (random forest 14 / 5 / 13 %). Status and next steps in `python/narrowband.md`.
- [x] Range sweep extended to 300 m (`gen_fig/det_range_300.*`, still air): gap at 300 m rural M300 ~11 dB, H520E / FPV ~19 dB, Mavic ~22 dB, Mini ~33 dB. Beyond 250 m extrapolated (no wind refraction, turbulence or grass-ground dip in the generator).
- [x] DDL indexed (`util_ddl_index.py`, run by Edes): 62,092 clips, 36 sessions; Mini 2 to 149 m, Phantom 4 Pro to 249 m, all at ~30 m altitude (elevation down to 7°).
- [x] Generator vs DDL (`ana_gen_vs_ddl.py`): presets `mini2`, `phantom4` added; Phantom 4 visible-tone share matches from 69° to 7° with `inplane` 0.15; Mini 2 too close to the DDL background to fit. No data set shows the generator too quiet at low elevation any more.

### 2026-12-17 (later)
- [x] Generator v1.5, long range and low elevation: whole Salford flyovers (10–150 m, down to 4°, calibrated; `ana_gen_vs_salford_track.py`) and the Western Sydney GPS flight (Air 3, 8–130 m; `ana_gen_vs_wsu.py`). New per-drone `inplane` (in-plane share of the unsteady load) and `harm_lo_cut`; new preset `air3`. Salford band level at 3–25°: 2.3 → 1.3 dB rms; WSU Air 3 spectrum 300 Hz–5 kHz within ~3 dB. Range decay itself was right. Regression reference re-recorded.
- [x] Range sweep limited to 0–200 m and rerun with v1.5 (`device/array_design.md` §1b): ranges unchanged (detector-limited); gap at 200 m rural: M300 ~9 dB, FPV ~13 dB, H520E ~15 dB.

### 2026-12-17
- [x] Range sweep on generated scenes (`python/ana_det_range.py`, `python/gen_fig/det_range.*`): 5 drones × 9 distances × 3 heights × 35/45/55 dBA. The detector needs ~+1 dB band SNR, no false alarms. Range today, rural: Matrice 300 ~105 m, H520E and Mavic ~65 m, FPV ~30 m, Mini < 30 m. Gap at 300 m rural: Matrice 300 ~11 dB, H520E ~22 dB, Mini ~34 dB → `device/array_design.md` §1b.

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
