# To do: Edes (manual)

Things only you can do: hardware, recordings, downloads, purchases and decisions. Tick an item when it is done and add the date. Claude's list is in [to-do-claude.md](to-do-claude.md).

## Decisions
- [ ] **Detector `level` feature:** compute it over 50–4000 Hz instead of all bins? This makes the detector robust to wind, but needs a retrain and a Verilog change.
- [ ] **Locator scope:** direction only (one UMA-8), or range and position too (two or more UMA-8s several metres apart)?
- [ ] **Licences:** confirm the Salford DroneNoise licence before redistributing anything derived from it. Keep Al-Emadi-derived audio (inside DADS) out of defence or security use and out of git.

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
- [ ] **Western Sydney:** run `python python\util_wsu_download.py --list` again in a day or two. If it still returns 403, email j.rodrigueznino@westernsydney.edu.au and ask for a mirror.
- [ ] **DDL (Zenodo 6459183):** download the real recordings (12.6 GB) into `dataset/ddl/`. Claude will add the script and readme.
- [ ] Keep the ESC-50 clone in `dataset/esc50/ESC-50` (not in git).

## FPGA (DE10-Nano)
- [ ] Quartus build of `verilog/` and the bring-up checks in `verilog/boards/de10_nano/readme.md`.
- [ ] Run the live test with 2 PDM mics (IM72D128 Flex kit or bare parts), and send Claude the results and logs.
- [ ] Later: PCB for 7 PDM capsules in the UMA-8 layout, or a 16-mic array.

## Repo housekeeping
- [ ] Commit and push the files Claude wrote to your laptop. Claude does not push.
- [ ] Save the files Claude could not write (for example the protected `Makefile`) by hand, when Claude sends them.
- [ ] Copyrighted PDFs, ESC-50 audio, Al-Emadi audio and downloaded datasets stay out of git (check `.gitignore`).
