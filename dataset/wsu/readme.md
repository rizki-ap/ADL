# Western Sydney UAV Acoustic Localization dataset

- **Record:** https://researchers.westernsydney.edu.au/en/datasets/uav-acoustic-localization-dataset-24-channel-beamformed-recording/
- **DOI:** 10.26183/07nm-4p35
- **Files:** https://rds.westernsydney.edu.au/Institutes/MARCS/ICNS/2026/Jahir_Rodriguez/ (official link from the [data record](https://research-data.westernsydney.edu.au/published/1f8cceb0801b11f189a547c836cf5bee/))
- **Licence:** CC BY-SA 4.0. Cite the IWAENC 2026 paper and arXiv 2508.00307.
- **Git:** audio is not committed (`dataset/.gitignore`).

## In this repo: test_1 session (11 Oct 2024, flight 5, Site 2)

| File | Content |
|---|---|
| `WSU_20241011_0349PM_f5_device_{1..4}_nosync.wav` | 4 recorders × 6 channels, 48 kHz, 32-bit, 246.6–246.8 s each, unsynchronised |
| `WSU_20241011_0349PM_f5_alignment_params.json` | `skip_seconds` 82, `corrections_samples` [0, −866, −626, −729], `start_index_csv` 39, `initial_azimuth_deg` −5, this session's mic geometry (heights 1.12–0.02 m, radii 0.10–0.63 m) |
| `WSU_20241011_0349PM_f5_Flight-Airdata.csv` | AirData log, 100 ms, 163 s: take-off, climb to 75 m, loops out to 117 m horizontal at ~65 m height, return, auto-landing |

**Audio:**
- Levels are low (about −80 dBFS), which is harmless at 32 bit. There is almost no low-frequency wind energy.
- The drone is clearly audible near the array, with tones at ~660 Hz and ~1318 Hz (DJI Air 3).
- Channel 6 of every recorder has a few full-scale spikes but otherwise behaves like a microphone; it is used as mic 6/12/18/24.

**How the channels are put together** (`python/ana_loc_wsu.py`; the public files do not document this, so it is inferred and confirmed by the result below):
- **Channel order:** device 1 ch 1–6, device 2 ch 1–6, … = mics 1–24, in the order of the authors' `initialize_beamforming_params`:
  - mics 1–18: six height rings × three legs at 0°, −120°, −240°;
  - mics 19–24: ring 2 at −40 … −320°.
- **Sync:** device k is read from sample `skip_seconds·48000 + corrections_samples[k]`. Measured cross-correlations confirm the sign: the drone sound reaches recorders 2–4 ~500–900 samples earlier in their files.
- **Time base:** recording time `skip_seconds` = flight-log row `start_index_csv`.
- **Array pose:** the array's position and rotation relative to the take-off point are not in the public files (the authors used a reference flight). They are fitted from the data: **8.5 m west of take-off, x axis rotated −1°**. The authors' own offset is −5°, a good cross-check. Because 3 numbers are fitted, the errors below are slightly optimistic.

## Locator results (24 mics, SRP-PHAT 200–4000 Hz, 1 s blocks, 1° grid)

| Slant range | Blocks | Median error | 90 % error | Within 10° |
|---|---|---|---|---|
| 0–40 m | 64 | **2.5°** | 5.5° | 95 % |
| 40–80 m | 40 | **6.4°** | 89° | 52 % |
| 80–160 m | 55 | 81° (lost) | 131° | 9 % |

The plot is in `python/loc_fig/WSU_20241011_0349PM_f5.png`.

- **Near the array** (take-off, climb, landing) the track follows the GPS closely in azimuth and elevation, including elevations from 0° to 85°.
- **At 40–80 m** about half the blocks are right. The rest jump to noise directions, mostly near the horizon.
- **Beyond ~80 m** the Air 3 (~0.7 kg) is lost against the background. This matches the range budget in `device/array_design.md` (about 100 m for a 6 kg drone in rural background with a broadband detector).
- **Tonal-only SRP** (only bins ≥ 6 dB above the local spectrum) and 4 s blocks: at 40–80 m the 90 % error drops from 89° to 49–54°, but they do not recover the far part. Narrowband *tracking* over many seconds is still to be tried.
- **Detector** (1 s random forest on one mic): fires mostly during the near passes, 13 % of windows on channel 1.

## Download

```
cd D:\GitHub\ADL\python
python util_wsu_download.py --list          # check what is on the server
python util_wsu_download.py --only test_1   # start with the smallest session (~1.1 GB)
python util_wsu_download.py                 # all audio, CSV, JSON and code (~27 GB, no video)
```

The script resumes partial downloads, so you can rerun it after a failure.

## Setup

- **Drone:** DJI Air 3 in open-field flights at two sites near Sydney.
- **Ground truth:** AirData GPS log at 100 ms (position, altitude, speed, heading). A reference flight calibrates the GPS-to-array frame.
- **Array:** 24 microphones at 48 kHz on 4 Zoom F6 recorders, 6 channels each. Files are named `*_device_{1..4}_nosync_part1.wav`.
- **Recorder sync:** a synthetic impulse at the array origin; per-device sample offsets are in `alignment_params.json`. Accurate to ±1 sample (about 7 mm).
- **Geometry:** 3 tripod legs with 6 microphones each (tetrahedral) plus a horizontal ring of 6. Spacing is 4 cm to 1.1 m; usable band is 200–4000 Hz.

| Mics | Radius (m) | Height (m) | Azimuths |
|---|---|---|---|
| 1–3 | 0.10 | 1.12 | 0, −120, −240° |
| 4–6 | 0.17 | 0.92 | 0, −120, −240° |
| 7–9 | 0.25 | 0.77 | 0, −120, −240° |
| 10–12 | 0.32 | 0.60 | 0, −120, −240° |
| 13–15 | 0.42 | 0.42 | 0, −120, −240° |
| 16–18 | 0.63 | 0.02 | 0, −120, −240° |
| 19–24 | 0.25 | 0.77 | −40, −80, −160, −200, −280, −320° |

## Sessions

| Folder | Role | Audio+CSV | Content |
|---|---|---|---|
| `test_1/Oct_11_2024/flight_5` | Test 1 (unseen site) | ~1.1 GB | 3 min drone, 1 min no-drone |
| `training/Nov_25_2024/flight_11` | Train | ~7.1 GB | 22 min drone |
| `training/Mar_18_2025/flight_1` | Train | ~8.1 GB | 30 min drone |
| `test_2/Mar_18_2025/flight_2` | Test 2 | ~11 GB | 20 min drone plus ~10 min ambient tail (the only no-drone audio) |

## Use in ADL

- **Locator (TDOA/SRP):** align the recorders using `alignment_params.json`, then compare the estimated direction with the GPS direction.
- **Resampling:** resample 48 → 16 kHz for the FPGA chain. Note that 16 kHz is above the array's usable band.
- **Detector cross-domain test:** a new drone (Air 3) at a new site.
