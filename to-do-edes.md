# To do: Edes (manual)

Things only you can do: hardware, recordings, downloads, purchases and decisions. Tick an item when it is done and add the date. Claude's list is in [to-do-claude.md](to-do-claude.md).

## Decisions
- [ ] **Range goal:** confirm 300 m for drones ≥ 2 kg in rural areas and 100–150 m for 250 g drones (or set your own). See `device/array_design.md`.
- [ ] **Array plan:** stay with the UMA-8 for now, or go for the 16-mic two-tier PDM array? Decide after Claude's geometry simulation.
- [ ] **Detector `level` feature:** compute it over 50–4000 Hz instead of all bins? This makes the detector robust to wind, but needs a retrain and a Verilog change.
- [ ] **Locator scope:** direction only (one UMA-8), or range and position too (two or more UMA-8s several metres apart)?
- [ ] **Licences:** confirm the Salford DroneNoise licence before redistributing anything derived from it. Keep Al-Emadi-derived audio (inside DADS) out of defence or security use and out of git.

- [ ] **FPGA front-end word length:** the IM69D130's self-noise (−105 dBFS) sits below the FPGA's 16-bit rounding floor (−101 dBFS), so quiet backgrounds lose ~4 dB. Shift the FIR output 2 bits less (+12 dB gain; drones never get near the 130 dB overload) or carry 24 bits? (Found with the new hardware model, `python/da_hw_adc.py`.)

## UMA-8 setup
- [ ] Buy a foam windscreen (or a fur cover) for outdoor recording.
- [ ] Install the driver (ASIO on Windows) and set the board to **8-channel raw mode**, 48 kHz.
- [ ] **Measure the ring radius** (centre mic to an outer mic) with calipers. If it is not 43 mm, edit `xyz_m` in `device/mics/uma8.json`.
- [ ] **Tap test for the channel order:** follow `device/mics/readme.md`. Fix `ch` in `uma8.json` if the order differs.
- [ ] **Sign check:** play a sound from a known bearing 2–3 m away and run `python python\da_det_array.py rec.wav --doa`.
- [ ] Optional: a 94 dB / 1 kHz calibrator recording, for absolute levels.

## Recordings
- [ ] **No-drone background:** a few minutes at each site (urban, rural, near a road, windy day). This is needed for false-alarm rates.
- [ ] **Drone flights with ground truth:**
  - DJI flight log or AirData CSV;
  - GPS position of the array;
  - bearing of the array's x axis (mic R0);
  - time sync: clap or impulse at the start and end, and note the phone or GPS time.
- [ ] **Flight patterns:** hover at several distances and bearings, straight flyovers at 5 / 10 / 15 m/s, at heights of 10–50 m.
- [ ] Two UMA-8s at once, if range is wanted: a few metres apart, positions measured, impulse at the start and end.
- [ ] Put the recordings in `dataset/own/<date>_<site>/`, with a short notes file (drone model, weather, wind).

## Datasets
- [x] **DDL:** extract `dataset/DDL-surrey/MLSP_2022_Real_Data.zip` (done 2026-12-14; the zip can be deleted to free 12.6 GB) (12.6 GB) into `dataset/DDL-surrey/` — Claude cannot open a zip this large from here.
- [x] **Western Sydney test_1 (Oct 11, flight 5)** (done 2026-12-14; README not needed after all): device 1 is in `dataset/wsu/`. Also get devices 2–4 (`*_device_2..4_nosync*.wav`), the flight-log CSV, `alignment_params.json` and the README (it says which mic is on which device) for the same session.
- [x] **UaVirBASE** (done 2026-12-14): run `python python\util_uavirbase_flatten.py --dry-run`, then without `--dry-run` (renames to `uavirbase_<folder>.wav/.json`, removes the empty folders). The audio is git-ignored; the labels stay in git.
- [ ] **Western Sydney, more sessions (optional):** the training sessions (Nov 25, Mar 18) would add 50 min of flights; run `python python\util_wsu_download.py --list` again in a day or two. If it still returns 403, email j.rodrigueznino@westernsydney.edu.au and ask for a mirror.
- [x] **DDL (Zenodo 6459183):** downloaded and extracted to `dataset/DDL-surrey/real_data/`; indexed with `util_ddl_index.py` (done 2026-12-17).
- [ ] **Listen to 6 DADS "no-drone" clips** in `dataset/DADS/dev/`: `DADS_0_01_0005_9s.wav`, `DADS_0_01_0115_11s.wav`, `DADS_0_01_0163_15s.wav`, `DADS_0_01_0021_9s.wav`, `DADS_0_01_0061_16s.wav`, `DADS_0_01_0679_16s.wav`. They hold steady harmonic lines and set the narrowband detector's false-alarm threshold. Is there a drone in any of them (mislabelled), or a motor / generator / car? Tell Claude which.
- [ ] *(optional, replaced by site learning)* **Long recordings that start drone-free** and then have a drone appear (any place, phone or UMA-8): they test the first-minute learning on more real backgrounds. Not needed for a threshold any more: the detector learns each site at start-up.
- [ ] **DDL array geometry:** email the authors (S. Safavi / W. Wang, University of Surrey; paper `publication/pdf/ozkan_MLSP_2025.pdf`) and ask for the 8 microphone coordinates in the box (x, y, z in cm), which channel is which, the box's orientation relative to bearing 0°, the array height, and whether the two noise-only sessions can be shared. Put the answer in `dataset/DDL-surrey/readme.md` or send it to Claude; Claude writes `device/mics/ddl.json` and tests the locator to 250 m.
- [ ] Keep the ESC-50 clone in `dataset/esc50/ESC-50` (not in git).

## Long-range array hardware
- [ ] Check price and lead time of the IM73D122 (one distributor showed 39 weeks) and the IM72D128 at your suppliers.
- [ ] Order a prototype set: 16 × IM69D130 breakout boards (or IM72D128 if available), 16 windscreens, and cable for 8 PDM data lines + clock.
- [ ] Mechanical: a frame for the two-tier array (ring of about 0.75 m radius, 1 m above ground; mast 0.6 m higher). Wait for the geometry simulation before cutting anything.
- [ ] When built: measure every mic position to about 1 cm and send them; Claude writes the device file.

## Generator check
- [ ] Rerun `python python\ana_gen_realism.py` with generator v1.7 and send me the result (v1.5 gave AUC 0.998).

## FPGA (DE10-Nano)
- [ ] Quartus build of `verilog/` and the bring-up checks in `verilog/boards/de10_nano/readme.md`.
- [ ] Run the live test with 2 PDM mics (IM72D128 Flex kit or bare parts), and send Claude the results and logs.
- [ ] Later: PCB for 7 PDM capsules in the UMA-8 layout, or a 16-mic array.

## Repo housekeeping
- [ ] Commit and push the files Claude wrote to your laptop. Claude does not push.
- [ ] Save the files Claude could not write (for example the protected `Makefile`) by hand, when Claude sends them.
- [ ] Copyrighted PDFs, ESC-50 audio, Al-Emadi audio and downloaded datasets stay out of git (check `.gitignore`).
