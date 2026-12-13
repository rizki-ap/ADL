# To do: Claude

Work Claude does in this repo. Tick an item when it is done and add the date. Newest items go on top within each section.
Manual work (hardware, recordings, downloads, decisions) is in [to-do-edes.md](to-do-edes.md).

## Next

### Generator (`python/da_gen_*`, see `python/generator.md` §8)
- [ ] High-frequency fluctuation: intermittent broadband above 2 kHz (blade self-noise with a load-dependent level). Target: realism give-away mel35–39_std (real 0.40, generated 0.30).
- [ ] Spectral tilt in forward flight: stronger low-order harmonics, i.e. in-plane periodic loading. Fit on the off-axis hover mics (M1, M9). Target: centroid (real 359 Hz, generated 462 Hz), Yuneec low bands.
- [ ] Motor and ESC tones.
- [ ] Scintillation over long paths. Check against longer-range data (DDL, Western Sydney) once they are downloaded.
- [ ] Rerun the scoreboard after each step: realism AUC (now 0.988), Pd vs SNR on generated drones, octave levels.
- [ ] Stage 3, `da_gen_apply_adc.py`: UMA-8 capsule response, PDM bitstream, FPGA test vectors.
- [ ] Only then: use generated audio in training, with a held-out real test set.

### Detector (`python/da_det_*`)
- [ ] Compute the `level` feature over 50–4000 Hz instead of all bins, so wind infrasound no longer drives `level_std`. Retrain, revalidate, and update the Verilog feature engine and model. Needs Edes's go-ahead (it changes the FPGA).
- [ ] Hard negatives (washing machine, chainsaw, engines): add more examples, and include Indonesian background noise once it is recorded.
- [ ] Cross-dataset gap (Salford+ESC → DADS AUC 0.81): domain augmentation; retrain with UMA-8 recordings once they exist.

### Locator
- [ ] Multi-block tracking on top of `da_det_array.srp_phat` (smoothing, track gating, only when the detector says "drone").
- [ ] Two-array triangulation (range and position), plus a sync tool for two UMA-8s (align the start and end impulses, fit the clock drift).
- [ ] Locator validation script (`ana_loc_*`): direction error vs SNR on generated scenes, then on real data (DDL, Western Sydney, own UMA-8 flights with flight logs).
- [ ] Fix the zenith artefact: a background that is partly identical on all mics steers SRP-PHAT straight up when the drone is weak. Model realistic ambient-noise coherence in the generator, and in the locator suppress or flag that direction.

### Data
- [ ] `util_rec_uma8.py`: record 8 raw channels at 48 kHz, plus a JSON with the array position, heading, site and notes.
- [ ] `util_align_flightlog.py`: DJI / AirData CSV → per-second azimuth, elevation and range from the array (ground truth for own recordings).
- [ ] DDL (Zenodo 6459183): download script, `dataset/ddl/readme.md`, a loader that reads labels from file names.
- [ ] Western Sydney: retry the download once the server is back, then `ana_loc_wsu.py` (24-mic DOA vs GPS).
- [ ] DADS `--stream` option (read the parquet shards without a full download).

### FPGA (`verilog/`)
- [ ] Multichannel capture ring to the HPS (record with the deployed mics).
- [ ] 7-channel PDM front end in the UMA-8 layout, plus a direction-finder block (GCC-PHAT with sub-sample interpolation; reference: `da_det_array.py`).
- [ ] Update the bit-exact model and testbench when the detector `level` feature changes.

## Done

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
