# Salford DroneNoise Database

Calibrated outdoor recordings of four small drones flying over a 9-microphone line array, made by the Acoustics Research Centre, University of Salford (UK) in the EPSRC-funded **DroneNoise** project.

## Origin and links

| What | Link |
|---|---|
| Dataset page (figshare, download) | https://salford.figshare.com/articles/dataset/DroneNoise_Database/22133411 |
| DOI | https://doi.org/10.17866/rd.salford.22133411 |
| University repository record | https://salford-repository.worktribe.com/output/3626643/dronenoise-database |
| Main paper (preprint): measurement method and analysis | https://salford-repository.worktribe.com/OutputFile/1831523 |
| Conference paper: same campaign, listening tests | https://salford-repository.worktribe.com/OutputFile/1645907 |

- **Authors:** Carlos Ramos-Romero, Nathan Green, César Asensio, Antonio J. Torija Martinez
- **Recorded:** 17 August 2022, harvested farmland at Edzell, Angus, Scotland (file prefix `Ed`)
- **Published:** version 1 on 23 Feb 2023, version 2 on 11 Oct 2023 (the university record gives DOI version v3)
- **Funding:** EPSRC, "DroneNoise: Addressing Public Health and Wellbeing Harms for a Sustainable Drone Sector"
- **Licence:** not shown in the page copies we could read. Check the licence on the figshare page before redistributing any files.

### How to cite

> Ramos-Romero, C., Green, N., Asensio, C., & Torija Martinez, A. J. (2023). *DroneNoise Database* [Data set]. University of Salford. https://doi.org/10.17866/rd.salford.22133411

> Ramos-Romero, C., Green, N., Torija, A. J., & Asensio, C. (2023). *On-field noise measurements and acoustic characterisation of multi-rotor small unmanned aerial systems*. Preprint submitted to Aerospace Science and Technology.

## Drones

| Code | Drone | Mass | Rotors × blades | Propeller | Flyover speeds (fast / slow) |
|---|---|---|---|---|---|
| `M3` | DJI Matrice 300 RTK | 6,300 g (7,230 g with 930 g payload) | 4 × 2 | 0.53 m | 15.0 / 5.0 m/s |
| `Yn` | Yuneec H520E | 1,633 g (1,983 g with 350 g payload) | 6 × 2 | 0.24 m | 13.5 / 5.0 m/s |
| `Fp` | DJI FPV | 795 g | 4 × 3 | 0.13 m | 27.0 / 15.0 m/s |
| `3p` | DJI Mini 3 Pro | 249 g | 4 × 2 | 0.15 m | 15.0 / 5.0 m/s |

Source: Table 2 of the main paper.

## Measurement setup

- **Microphones:** nine 1/2-inch free-field microphones, mounted inverted just above metal ground plates (ground-plate method), all with windscreens.
- **Array:** one straight North-South line, perpendicular to the flight path. Lateral positions from the centre microphone, with the angle seen from the drone at 10 m height:

| Position | 0 m | 2.67 m | 5.77 m | 9.99 m | 17.32 m |
|---|---|---|---|---|---|
| Angle | 0° | ±15° | ±30° | ±45° | ±60° |

- `M5` is the centre microphone: it has the highest loudness in every flyover in the spreadsheet, and `M1` and `M9` the lowest. That fits `M1`…`M9` running in order along the line, but the paper copy we read does not say which end is North.
- **Flights:** constant speed and height (10 m above ground), straight over the centre microphone. Hover, take-off and landing were also recorded.
- **Recording:** all nine channels recorded simultaneously at 50 kHz.
- **Conditions:** 13–16 °C, wind mostly 0–6 m/s from the south-east, very quiet site (background about 35 dB LAeq, occasional road traffic and one aircraft).
- **Notes from the paper:** the ground plate raises the level by 6 dB (the paper subtracts 6 dB); the setup is valid below 10 kHz; no GPS track was logged, so drone positions come from the nominal flight plan.

## Files in this folder

```
dataset\salford\
    readme.md                   this file
    Salford_22133411.zip        original download from figshare, 742 MB   (not in git)
    wav\                        extracted audio, 174 files, about 0.7 GB  (not in git)
    DNM_SQM_FLYO_AESCT.xlsx     sound quality metrics of the flyovers
```

### Audio format (checked on our copies)

| Property | Value |
|---|---|
| Sample rate | 50,000 Hz |
| Format | WAV, mono, **32-bit float** |
| Units | **pascals**: the calibration files give 94.1 dB SPL at 1 kHz, so `20*log10(rms/20e-6)` gives dB SPL directly |
| Length | 20 s per file (Yuneec flyovers 30 s) |
| Levels | flyover peaks of about 73–84 dB SPL (1/8 s RMS) at the centre microphone; quiet parts 44–56 dB |

### File names

```
Ed_<drone>_<height>_<operation><speed>_<payload>_<start>_<wind>_ev<event>_M<mic>.wav

Ed_M3_10_F15_N_E_dw_ev3_M5.wav
│  │  │  │   │ │ │  │   └ microphone 1–9 (M5 = centre)
│  │  │  │   │ │ │  └ event (repeat) number
│  │  │  │   │ │ └ wind relative to the flight: dw = downwind, uw = upwind, nw = none (hover)
│  │  │  │   │ └ starting side: W = west, E = east, C = centre (hover)
│  │  │  │   └ payload: N = no, Y = yes
│  │  │  └ operation + speed: F15 = flyover at 15 m/s, H00 = hover
│  │  └ height above ground: 10 m
│  └ drone code (table above)
└ Edzell campaign
```

The field meanings come from the column headers of the spreadsheet (`sUAS, HAGL, Operation, Speed, Payload, Starting, Direction`). The wind direction letters are our interpretation.

### What is in `wav\`

| Drone | Operation | Payload | Events | Files | Length |
|---|---|---|---|---|---|
| DJI Mini 3 Pro (`3p`) | flyover 15 m/s, downwind | no | 3 × 9 mics | 27 | 20 s |
| DJI Mini 3 Pro (`3p`) | hover | no | 1 × 8 mics + 2 extra at M5 | 10 | 20 s |
| DJI FPV (`Fp`) | flyover 15 m/s, downwind | no | 3 × 9 mics | 27 | 20 s |
| DJI Matrice 300 (`M3`) | flyover 15 m/s, downwind | no | 5 × 9 mics | 45 | 20 s |
| DJI Matrice 300 (`M3`) | hover | no / yes | 1 × 9 mics each | 18 | 20 s |
| Yuneec H520E (`Yn`) | flyover 15 m/s, downwind | yes | 3 × 9 mics | 27 | 30 s |
| Yuneec H520E (`Yn`) | hover | yes | 1 × 9 mics | 9 | 20 s |
| Calibration | 94 dB, 1 kHz calibrator | | one per channel | 9 | 12–24 s |

There are also two files named `46212081_Ed_3p_10_H00_N_C_nw_ev1_M5.wav` and `46212195_…` (number prefix from the download). They are the missing `M5` channel of the Mini 3 Pro hover, event 1. Check which one to use before relying on them.

Total: about 1 hour of drone audio (165 files), all recorded at the same site and with the same microphones.

### `DNM_SQM_FLYO_AESCT.xlsx`

Sound quality metrics for each flyover and each microphone, from the paper. Values are the level exceeded 5 % of the time:

| Code | Metric | Unit |
|---|---|---|
| N5 | loudness | sone |
| S5 | sharpness | acum |
| R5 | roughness | asper |
| F5 | fluctuation strength | vacil |
| I5 | impulsiveness | iu |
| T5 | tonality | tu |

Sheets: `flyovers` (one row per flyover, with drone, speed, payload, start side, wind, gross weight and rotors, plus the 6 metrics × 9 mics), `BY_SQM_flyovers` (the same values regrouped by metric) and `AVRG_SQM` (averages over the repeats). Some IDs in the sheet end in `_uw` where the wav files of the same flyover end in `_dw` (3p and M3), so match on drone and event, not on the full ID.

## Using it in ADL

```python
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

x, fs = sf.read(r"dataset\salford\wav\Ed_M3_10_F15_N_E_dw_ev1_M5.wav")   # float, pascals, fs = 50000
spl_db = 20 * np.log10(np.sqrt(np.mean(x**2)) / 20e-6)                      # dB SPL
x16 = resample_poly(x, 8, 25)                                                # 50 kHz -> 16 kHz, like DADS
```

To look at a file in dB SPL: `python python\plot_wav.py dataset\salford\wav\Ed_M3_10_F15_N_E_dw_ev1_M5.wav --pa --fmax 4000`. `plot_wav.py` reads the 32-bit float format directly; `--pa` tells it the values are pascals.

Why this dataset is useful here, compared with DADS:

- **Real, calibrated levels:** you know the true sound pressure, so you can test detection range and microphone self-noise limits (for example the IM72D128 at 72 dB SNR) instead of guessing.
- **Known geometry:** drone at 10 m height, known speed and path, nine microphones at known positions. You can compute the true angle of arrival at every moment to test bearing estimation.
- **Multi-channel, same moment:** the nine channels were recorded together. If the files of one event are time-aligned (check this first, for example with GCC-PHAT between M4 and M5), they can test TDOA and beamforming over baselines of 2.7–34.6 m, like a set of distributed sensor nodes.
- **Clean harmonics and Doppler:** flyovers at constant speed show the blade-pass harmonics and their Doppler shift clearly; hovers give steady tonal signatures per drone type.
- **Labelled drone types:** four drones from 249 g to 7 kg, useful for drone-type classification.

Limits: one site, one day, quiet background, one height (10 m), and only four drones. Mix in your own background noise (traffic, motorbikes, wind) before using it to judge detector performance.

## Related Salford data

- **Multi-propeller Vehicle's Noise: supplementary material** (synthesised hover and flyover signals for the XAG P40, DJI Matrice 300 RTK, Yuneec H520E and DJI Mini 3 Pro): https://salford.figshare.com/articles/media/Multi-propeller_Vehicle_s_Noise_-_Supplementary_Material/27917541
- **Audio Stimuli** used in the listening experiment: https://salford.figshare.com/articles/dataset/Audio_Stimuli/24998573
- **Sound and Sound Quality Metric Data** for those stimuli: https://salford.figshare.com/articles/dataset/Sound_and_Sound_Quality_Metric_Data/24998678
