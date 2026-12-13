# UaVirBASE

UAV sound source localisation dataset: a hovering drone recorded at known positions around a fixed 8-microphone array.

- **Record:** https://zenodo.org/records/15391924 (`Microphone_array.zip`, 13.8 GB zipped)
- **Paper:** Jekateryńczuk, Szadkowski, Piotrowski, *UaVirBASE: A Public-Access Unmanned Aerial Vehicle Sound Source Localization Dataset*, Applied Sciences 15(10):5378, 2025. https://doi.org/10.3390/app15105378
- **Licence:** CC BY 4.0. Cite the paper.
- **Git:** the audio (~17 GB) is ignored; `uavirbase_*.json` labels and this readme are kept.

## Files

After `python python\util_uavirbase_flatten.py`:

```
dataset/uavirbase/uavirbase_<YYYYMMDD_HHMMSS>.wav    8 channels, 96 kHz, 32-bit PCM
dataset/uavirbase/uavirbase_<YYYYMMDD_HHMMSS>.json   label (was <folder>/label.json)
```

The name is the start of the recording (local time, 15 Nov 2024).

## Content (checked on all 132 labels)

| What | Count |
|---|---|
| Drone recordings | **128**, all DJI Mavic 3 Cine, all **static** (hover), 40 s each (one is 40.1 s) |
| Positions | 2 horizontal distances (10, 20 m) × 2 heights (10, 20 m) × 8 azimuths (0, 45 … 315°) = 32 |
| Drone heading per position | 4 (`rotation`: Front, Back, Left, Right) |
| Ambient noise (no drone) | **4**: `093128` (60 s), `103931` (40 s), `111723` (256 s), `124759` (60 s) |
| Weather (in each label) | 4.6–7.1 °C, 85–91 % RH, wind 0–2.7 m/s |

Every label has the same microphone array and the same interface (Behringer UMC1820). The free-text `additional_info` fields are empty.

## Array and conventions

See `device/mics/uavirbase.json`. Two rings of 4 Rode NTG-2 shotgun microphones, all 1.72 m from the centre horizontally:

| Channel | Compass azimuth | Height above ground |
|---|---|---|
| 1, 2, 3, 4 | 0 (N), 90 (E), 180 (S), 270 (W) | 1.49 m |
| 5, 6, 7, 8 | 45, 135, 225, 315 | 2.38 m |

- **Microphone azimuths are compass bearings:** 0 = north, 90 = east. This was checked against the GPS positions in the labels.
- **Drone label (`distance`, `height`, `azimuth`):** read as horizontal distance from the array centre, height above ground, and compass bearing. The first locator check (below) supports this reading.
- **Directional microphones:** the "elevation" 10° / 20° in the labels is read as each microphone's upward tilt, not a position angle. The NTG-2 is a supercardioid shotgun, so each channel favours its own direction. Levels differ strongly between channels, but the phases still give the time differences.
- **Truth in the ADL array frame** (x = east, y = north, z = up, origin at the centre of the lower ring):
  - azimuth = 90° − compass azimuth;
  - elevation = atan((height − 1.49) / distance).

## Audio checks (`uavirbase_20241115_093611`: drone at 20 m, 20 m high, bearing 0°, Front)

- **Format:** 8 channels, 96 kHz, 32-bit PCM, 40.0 s, as labelled.
- **Low-frequency energy:** 90 % of the power is below 100 Hz (37 % below 20 Hz) on channel 1. This is wind and handling on the shotgun mics. High-pass it before using level-based features.
- **Clipping:** channels 3 and 5 clip (4094 and 8520 samples), and channels 4 and 6 a little, out of 3.84 M. Check every file before trusting levels. The direction finder (phase transform) is barely affected.
- **Channels are independent:** the correlation between channels is about 0 broadband, as expected for 1.7–3.4 m spacing. There are no duplicated or dead channels.

## Locator results: 32 positions, drone facing "Front" (`ana_loc_uavirbase.py --rotation Front`)

SRP-PHAT, 300–3000 Hz, 1 s blocks, 1° grid. The plot is in `python/loc_fig/uavirbase.png`.

| Setting | Median error | 90 % error | Blocks within 10° / 20° | Elevation bias |
|---|---|---|---|---|
| First run: equal mic weights, elevation searched −30…90° | 9.9° | 51° | 53 % / 73 % | −7° |
| **Now (default): mic-direction weights, elevation 0…90°** | **7.7°** | **12.3°** | **69 % / 94 %** | −5° |

By geometry (true → estimated elevation; median direction error):

| Position | First run | Now |
|---|---|---|
| 10 m away, 20 m up | 62° → 60°, ~5° | 62° → 60° |
| 10 m away, 10 m up | 40° → 32°, ~6° | 40° → 34° |
| 20 m away, 20 m up | 43° → 34°, ~9° | 43° → 36° |
| 20 m away, 10 m up | 23° → 12°, 4 of 8 bearings fail | 23° → 24°, ~10°, none fail |

**What fixed it:** the microphones are shotguns pointing outward. Off their axis, both level and phase are unreliable, so a mic on the far side of the array corrupts every pair it is in. Each pair now counts by both mics' pattern toward the candidate direction, (0.5 (1 + cos θ))¹ each. The pointing directions are in `device/mics/uavirbase.json` (`axis_az_deg`, `axis_el_deg`). Searching only above the horizon also stops the ground image (at the mirrored elevation) from winning.

**Tried and dropped:**
- **Higher bands (1–6 kHz, 2–8 kHz):** elevation got worse.
- **Ground-reflection steering** (direct + mirrored wave, reflection coefficient 0.8, 1.0 or −0.8): worse on all 8 low-elevation files.

**Remaining:**
- **Azimuth:** errors are systematic by bearing (−7° to +9°). This could be the label or array orientation, or mic position error.
- **Elevation:** still about 5° low at 40–43°.
- **Coverage:** only one heading per position has been run; Back, Left and Right (96 more files) are next.

## Use in ADL

- **Locator:** the first real labelled test, with 32 directions × 4 headings, a 3.4 m 3-D aperture (very different from the 86 mm UMA-8), and hover only.
- **Detector:** the 4 ambient files (about 7 min) are real no-drone background with the same mics. The drone files are positives at 10–28 m.
- **Generator:** a second drone (Mavic 3) at known geometry, for a check beyond Salford.
- **Limits:** one drone model, one day, one site, hover only, directional microphones.
