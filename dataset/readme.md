# Datasets for ADL (Acoustic Drone Locator)

ADL needs two kinds of data:

1. **Detection:** drone and no-drone audio from ground microphones. One channel is enough. This is used by `python/da_det_*`.
2. **Localisation:** synchronised multichannel recordings with the drone's true position (GPS, motion capture or a known flight plan). This is for TDOA / SRP-PHAT and the FPGA locator.

The audio is never committed to git; only the readmes and small metadata files are. Each subfolder's `readme.md` has the details.

## 1. In this repo

| Folder | Dataset | Use in ADL | Setup | Licence |
|---|---|---|---|---|
| `DADS/` | **DADS**, Drone Audio Detection Samples ([Hugging Face](https://huggingface.co/datasets/gr1047/drone-audio-detection-samples)) | **Main detector training set.** Dev set: 327 clips (`DADS/dev`) | 180,320 clips (163,591 drone, 16,729 no-drone), 16 kHz mono, 39 parquet shards (~7 GB). Compiled from older datasets, including Al-Emadi and Salford. Recording setups vary and are mostly unknown. | MIT (but see Al-Emadi below) |
| `salford/` | **Salford DroneNoise** ([figshare, DOI 10.17866/rd.salford.22133411](https://doi.org/10.17866/rd.salford.22133411)) | Detector training and testing, drone-type classes, **generator fitting** (hovers) and checks (flyovers). **First locator tests:** 9 synchronised channels. | 4 drones (Matrice 300, Yuneec H520E, DJI FPV, Mini 3 Pro). 9 ground-plate mics in a line across the track at 0, ±2.67, ±5.77, ±9.99, ±17.32 m. Flyovers at 10 m and 5–27 m/s, plus hovers. 50 kHz, float32 in pascals (calibrated). 174 files. **No GPS:** positions come from the flight plan. | Not stated: check before redistributing |
| `uavirbase/` | **UaVirBASE** ([Zenodo 15391924](https://zenodo.org/records/15391924), [paper](https://www.mdpi.com/2076-3417/15/10/5378)) | **First real locator test:** labelled direction (azimuth, height, distance); drone and ambient noise for the detector | DJI Mavic 3 Cine hovering at 32 positions (horizontal distance 10 / 20 m × height 10 / 20 m × 8 azimuths) × 4 drone headings = 128 recordings of 40 s, plus 4 ambient-noise recordings (60, 40, 256, 60 s). 8 Rode NTG-2 shotgun mics on two rings (1.72 m radius, 1.49 m and 2.38 m high), 96 kHz, 32-bit. Geometry: `device/mics/uavirbase.json`. | CC BY 4.0 |
| `esc50/` | **ESC-50** ([GitHub](https://github.com/karolpiczak/ESC-50)), cloned to `esc50/ESC-50` | No-drone audio and hard negatives (engines, chainsaw, aircraft, wind, insects); hard-negative false-alarm tests | 2,000 × 5 s clips, 50 classes, 44.1 kHz. One clip is also in DADS and is excluded (`python/util_esc50_overlap.py`). | CC BY-NC 3.0 (non-commercial) |
| `alemadi/` | **Al-Emadi Drone Audio Dataset** ([GitHub](https://github.com/saraalemadi/DroneAudioDataset)) | **Not used** | 1,332 one-second drone clips (Bebop, Mambo), 16 kHz, indoor | Forbids military, defence, security and surveillance use, and redistribution. It is also inside DADS, so that restriction carries over to DADS. |

## 2. Candidates for localisation (not downloaded)

| Dataset | Array and ground truth | Size, licence | Fit for ADL |
|---|---|---|---|
| **Western Sydney UAV Acoustic Localization** ([record](https://researchers.westernsydney.edu.au/en/datasets/uav-acoustic-localization-dataset-24-channel-beamformed-recording/), DOI 10.26183/07nm-4p35) | DJI Air 3 flying outdoors. 24 mics, 48 kHz: 4 Zoom F6 recorders, tetrahedral legs plus a ring, 4 cm–1.1 m spacing. GPS flight log every 100 ms; alignment files; no-drone segments. | Multi-session, two sites; CC BY-SA 4.0 | **Best for the 3D locator:** real GPS truth and a 3D array. Check the timing between the four recorders before trusting µs-level TDOA. |
| **DDL**, University of Surrey ([Zenodo 6459183](https://zenodo.org/record/6459183)) | DJI Mini 2 and Phantom 4 Pro outdoors. Each file is labelled with bearing, range and altitude. Also a synthetic version (Sound Particles). | 12.6 GB real + 4.6 GB synthetic; CC BY 4.0 | Direction and range estimation. Array details are in the paper. |
| **DREGON** ([dregon.inria.fr](http://dregon.inria.fr)) | 8-mic cube **on** the drone, indoor. Motion-capture positions, **rotor speeds** and IMU. | IROS 2018 | Not a ground locator. Useful for the **generator**: real rotor-speed behaviour next to the audio. |

## 3. Candidates for detection and classification (not downloaded)

| Dataset | What | Fit for ADL |
|---|---|---|
| **College of Charleston multiclass** ([arXiv 2509.04715](https://arxiv.org/abs/2509.04715)) | 32 drones (28 quads, a tricopter, hexacopters, a tail-sitter), 100 × 5 s clips each, indoor and outdoor | Drone-type classifier; more drone types for the generator check |
| **RWDA** ([IEEE DataPort](https://ieee-dataport.org/keywords/drone-acoustic-detection)) | Drone signals and natural noise recorded in open fields, built for robustness to domain shift | Cross-domain detector test (our weak point, see `python/validation_report.md`) |
| **DroneAudioSet** ([Hugging Face](https://huggingface.co/datasets/ahlab-drone-project/DroneAudioSet), MIT) | 23.5 h recorded with mics **on** the drone (ego-noise, search and rescue) | Low: wrong viewpoint for a ground detector |

## 4. Rules for our experiments

- **No leakage:** split by recording session or flight event, never by window. DADS short clips have no session ID, so they are grouped in blocks of 100 rows (an approximation).
- **Overlaps:** DADS contains Al-Emadi and Salford audio, and at least one ESC-50 clip. Never test on a set that is also inside the training set.
- **Held-out test:** keep a fixed test split (`python/da_det_validate.py`) and report **cross-dataset** results next to within-dataset results.
- **Negatives:** real backgrounds (ESC-50 and the no-drone segments of the localisation datasets) matter more than more drone clips. False alarms per hour are measured on them.
- **Locator:** needs synchronised channels plus position truth: Western Sydney (GPS), DDL (labels) or Salford (flight plan only). The FPGA design (`verilog/`) runs at 16 kHz, and Salford and Western Sydney resample cleanly to it.
- **Licences:** keep any CC BY-NC (ESC-50) and Al-Emadi-derived material out of commercial use and out of git. Cite every dataset used.
