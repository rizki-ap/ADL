# Western Sydney UAV Acoustic Localization dataset

- **Record:** https://researchers.westernsydney.edu.au/en/datasets/uav-acoustic-localization-dataset-24-channel-beamformed-recording/
- **DOI:** 10.26183/07nm-4p35
- **Files:** https://rds.westernsydney.edu.au/Institutes/MARCS/ICNS/2026/Jahir_Rodriguez/ (official link from the [data record](https://research-data.westernsydney.edu.au/published/1f8cceb0801b11f189a547c836cf5bee/))
- **Licence:** CC BY-SA 4.0. Cite the IWAENC 2026 paper and arXiv 2508.00307.
- **Git:** audio is not committed (`dataset/.gitignore`).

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
