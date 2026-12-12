# ADL — Phase 1 validation report

**Date:** 12 December 2026  
**Code:** `python/da_det_validate.py`, `python/util_esc50_overlap.py`  
**Results:** `models/validation/validation.json`, `models/validation/test_split.csv`  
**Figures:** `python/validation_fig/`

This report answers the questions an outside review raised about `python/report.md`. Are the cross-validation numbers trustworthy? How does the detector do on audio it has never seen, on another dataset, in noise, and per hour of monitoring?

## 1. Summary

- **Held-out test.** On recordings never used for training or threshold selection, the detector reaches AUC 0.990 and detects 94 % of drone windows at 4.3 % false alarms. The held-out test agrees with cross-validation on the training part (AUC 0.988), so the cross-validation numbers are not inflated by leakage between folds.
- **Cross-dataset.** Performance drops sharply across datasets:
  - Trained on DADS only, then tested on Salford drones and ESC-50 sounds: AUC 0.94, and only 54 % of drone windows detected at the DADS threshold.
  - Trained on Salford + ESC-50, then tested on DADS: AUC 0.81.

  **The within-dataset numbers do not transfer to a new recording setup.** This is the most important finding.
- **False alarms per hour.** At the 5 % window threshold, the held-out no-drone audio gives **85 alarm events per hour**. At most 10 alarms per hour costs detection: 56 % of drone windows.
- **SNR.** Held-out drones mixed into held-out noise are detected 83 % of the time at +20 dB, 46 % at 0 dB and 11 % at −10 dB.
- **Training with mixed drones helps everywhere.** Adding training drones mixed into training noise (−5 to +20 dB) raises these to 93 %, 63 % and 19 %. At 10 alarms per hour, detection rises from 56 % to 70 %. False alarms do not increase.
- **Hard negatives.** The sounds most often taken for a drone are washing machine (48 % of windows), chainsaw (38 %), engine (31 %), car horn, airplane and train. Machines with a steady motor tone are the main false-alarm source.
- **Harmonicity alone** is a weak detector: AUC 0.83, and it does not survive noise.
- **DADS contains ESC-50 audio.** One of the 192 DADS no-drone clips in the dev set is an ESC-50 clip (engine, `4-186940-A-44`). That source recording is now excluded from ESC-50 in every experiment.

## 2. Data

| Source | Use | Windows (1 s, 0.5 s hop) | Recording groups |
|---|---|---|---|
| DADS dev set | drone and no-drone | 15,598 (12,724 drone) | 192 |
| Salford DroneNoise (55 of 174 files, all 20 flight events) | drone | 2,080 | 20 events |
| ESC-50 (new), 1,999 clips (1 source recording that is also in DADS removed) | no-drone, incl. hard negatives | 15,992 | 1,523 source recordings |

- **ESC-50.** K. J. Piczak, 2015, CC BY-NC 3.0. It is cloned from GitHub into `dataset/esc50/ESC-50`; see `dataset/esc50/readme.md`. Clips cut from one Freesound recording form one group.
- **ESC-50 inside DADS.** `util_esc50_overlap.py` compared every DADS no-drone clip with every ESC-50 clip:
  1. a spectral fingerprint picks the 5 most similar ESC-50 clips;
  2. the waveform cross-correlation of those candidates decides.

  One clip is a copy (correlation 0.996: `DADS_0_02_1488_4s.wav` = ESC-50 `4-186940-A-44`, engine). The next best match is 0.40, and the median is 0.07. Its source recording is listed in `ESC50_IN_DADS` (`da_det_data.py`) and skipped. The full DADS no-drone set (all shards) probably contains more ESC-50 clips; run the check again after adding DADS clips.
- **Salford microphones.** More Salford microphones of the same flights add windows, not independent events. All four drones and all 20 events are already in this data.

## 3. Method

**Held-out split.** The split is fixed and deterministic, and is written to `test_split.csv`:

| Source | Held out |
|---|---|
| Salford | The last event of each drone (4 of 20): 3p hover ev3, FPV flyover ev3, M3 hover ev1, Yuneec hover ev1, with all their microphones |
| DADS and ESC-50 | Groups with MD5(group) mod 5 = 0, about 20 % |

In this run the test part had 6,405 windows in 322 groups; the training part had 27,265 windows.

**Model.** The same random forest as `da_det_train.py`: 64 trees, depth 10, balanced class weights.

- **Threshold:** chosen on out-of-fold scores of 5-fold grouped cross-validation on the training part, at 5 % false alarms. The test part is never used for anything but the final scoring.

**Cross-dataset.** Train on one source, test on the others, with the threshold chosen by grouped CV on the training source.

- DADS → Salford + ESC-50.
- Salford + ESC-50 → DADS. Salford has no no-drone audio, so ESC-50 supplies the negatives.

**False alarms per hour.** Windows above the threshold are merged into events with the same rule as `da_det_detect.py` (gaps up to 1 s). The events are counted per hour of held-out no-drone audio: 35.4 minutes in 405 files.

- **Resolution:** with this little audio, one event equals 1.7 per hour, so rates below about 2 per hour cannot be measured.
- **Audio type:** the ESC-50 clips are short, sound-dense events rather than continuous background. That makes this a rate during such sounds, likely pessimistic for a quiet site and optimistic for a site next to machines.

**Pd vs SNR.**

- **Drone audio:** 1.09 s segments (one window) at each held-out Salford recording's closest approach, within 6 dB of its loudest window. That gave 238 segments.
- **Noise:** 1,856 segments of held-out no-drone audio.
- **Mixing:** each drone segment is mixed with 3 random noise segments at SNR +20 to −20 dB. SNR is the ratio of 50–4000 Hz band powers.
- **Scoring:** the detection rate is the fraction of mixtures above the training threshold; noise alone is scored the same way.
- **Caveat:** the Salford segments already contain their own outdoor background, so +20 dB is not a clean drone.

**SNR augmentation (experiment 5).** From the training part only:

- **Drone segments:** up to 40 closest-approach segments per training drone recording, from Salford and from the long DADS drone recordings.
- **Mixing:** each segment is mixed twice into random training noise at a random SNR between −5 and +20 dB, giving 3,256 windows.
- **Training:** the mixtures keep their recording's group; the same cross-validation, threshold and test follow.

## 4. Results

### 4.1 Held-out test

| | AUC | Pd @ 1 % FA | Pd @ 5 % FA | Pd @ 10 % FA |
|---|---|---|---|---|
| Cross-validation on the training part | 0.988 | 0.718 | 0.945 | 0.980 |
| **Held-out test** | **0.990** | **0.813** | **0.953** | **0.985** |
| Held-out, harmonicity baseline | 0.834 | 0.001 | 0.182 | 0.518 |
| Held-out, trained with mixed drones | 0.990 | 0.796 | 0.967 | 0.990 |

At the threshold fixed on training data (0.586):

| Held-out part | Windows | Flagged as drone |
|---|---|---|
| DADS drone | 2,282 | 95.1 % |
| Salford drone (4 events) | 360 | 89.7 % |
| DADS no-drone | 867 | **8.2 %** |
| ESC-50 no-drone | 2,896 | 3.1 % |

The overall false-alarm rate (4.3 %) is close to the 5 % target. DADS no-drone audio, however, is flagged at twice that.

### 4.2 Cross-dataset

| Trained on | Tested on | AUC | Pd @ 5 % FA | At the training threshold |
|---|---|---|---|---|
| DADS | Salford drones + ESC-50 | 0.942 | 0.612 | Pd 0.540, FA 0.035 |
| Salford + ESC-50 | DADS | 0.810 | 0.197 | Pd 0.775, FA **0.274** |

These numbers are far below the within-pool results. The first row shows that DADS alone does not teach the model what Salford drones sound like at a 10 m altitude with a different microphone. The second shows that four drones from one site plus ESC-50 do not cover DADS's drones and backgrounds.

**Training data from several sources, devices and sites matters more than the classifier.** It is also why a held-out test drawn from the same datasets (4.1) looks better than real deployment will.

### 4.3 False alarms per hour

![Alarms per hour](validation_fig/alarms_per_hour.png)

| Operating point | Alarm events per hour | Held-out drone windows detected |
|---|---|---|
| Training threshold (5 % window FA) | 85 | 0.944 |
| ≤ 60 per hour | ≤ 60 | 0.913 |
| ≤ 10 per hour | ≤ 10 | 0.561 |
| Trained with mixed drones, its threshold | 69 | 0.949 |
| Trained with mixed drones, ≤ 10 per hour | ≤ 10 | 0.704 |

A 5 % window false-alarm rate is not a usable alarm rate. **Requiring the drone in several consecutive windows** (for example 3 of 4 = 2 s), and later confirming with a direction estimate, are the next steps to bring the rate down without losing a drone that stays for seconds. Both are cheap on the ARM.

![Hard negatives](validation_fig/hard_negatives.png)

**Hard negatives, by share of held-out windows flagged:**

| Sound | Flagged |
|---|---|
| Washing machine | 48 % |
| Chainsaw | 38 % |
| Engine | 31 % |
| Car horn | 12 % |
| Airplane | 9 % |
| Train | 8 % |
| Helicopter | under 2 % |
| Wind, rain, insects | under 2 % |

### 4.4 Detection vs SNR

![Pd vs SNR](validation_fig/pd_vs_snr.png)

| SNR (dB) | +20 | +10 | +5 | 0 | −5 | −10 | −15 | −20 |
|---|---|---|---|---|---|---|---|---|
| Detector | 0.83 | 0.78 | 0.70 | 0.46 | 0.27 | 0.11 | 0.07 | 0.05 |
| Trained with mixed drones | **0.93** | **0.89** | **0.79** | **0.63** | **0.37** | **0.19** | **0.13** | **0.09** |
| Harmonicity baseline | 0.18 | 0.08 | 0.04 | 0.04 | 0.03 | 0.02 | 0.03 | 0.04 |
| Noise alone flagged | 0.042 (detector), 0.037 (mixed drones), 0.032 (baseline) | | | | | | | |

- **0 dB:** the detector loses half of the drones at 0 dB band SNR. A drone whose band power equals the background is still clearly audible to a person, because its energy sits in a few harmonics. The forest relies on overall spectral shape (mel bands) more than on those harmonics.
- **Augmentation:** training with mixed drones moves the curve up by 10–17 points without more false alarms. It should become the default in `da_det_train.py`.
- **Harmonicity baseline:** at its 5 % threshold it misses most drones even at +20 dB. Its threshold is set by tonal no-drone sounds, and the Salford drones' closest-approach windows are often broadband (wind on the microphone, distance). This confirms it should stay a feature, not a gate.

## 5. What changes

**Done in this round:**

1. `da_det_validate.py` and its held-out split, `util_esc50_overlap.py`, and ESC-50 support.
2. `da_det_train.py` now uses ESC-50 as extra no-drone audio when `dataset/esc50/ESC-50` exists (`--no-esc50` to switch off).
3. **The final detector was retrained on all data, including ESC-50.** Grouped cross-validation gives AUC 0.990 and Pd 0.953 at 5 % false alarms.
   - **DADS windows alone:** Pd at 5 % false alarms drops from 0.94 to 0.87. The 5 % threshold is now set by a harder no-drone pool: ESC-50 is 85 % of the negatives.
   - **FPGA export:** this model has 36,184 nodes (about 177 KB). `verilog/boards/de10_nano/software/adl_forest.h` was regenerated from it and still matches Python (266 windows, max |Δp| 5 × 10⁻⁷).
4. The docs now describe the detector as one random forest with harmonicity as a feature. `da_det_detect.py` never used a harmonicity gate.

**Recommended next:**

1. **Mixed-drone augmentation in `da_det_train.py`** (experiment 5), as the default.
2. **Persistence rule** before an alarm (k of n windows), reported as alarms per hour. Add it to `da_det_detect.py` and `adl_hps.c`.
3. **More no-drone audio from DADS:**

   ```powershell
   python dataset\DADS\dads_select_set.py --add --nodrone 1000 --apply
   ```

   Then rerun `util_esc50_overlap.py`, because the full DADS no-drone set probably contains more ESC-50 clips.
4. **Hard negatives in training:** more machine-tone sounds (washing machine, chainsaw, engines). ESC-50 has only 40 clips per class; FSD50K (CC BY) has thousands.
5. **Distance:** Pd against horizontal distance from the Salford microphone line (needs the flight logs or the time of closest approach).
6. **Reporting:** report cross-dataset results next to within-dataset results in any paper. They are the honest measure of generalisation.

## 6. Reproduce

From `D:\GitHub\ADL`:

```powershell
git clone --depth 1 https://github.com/karolpiczak/ESC-50 dataset\esc50\ESC-50
python python\util_esc50_overlap.py         # ~1 min; prints copies of ESC-50 clips in DADS
python python\da_det_validate.py                    # ~5 min after the feature cache exists
python python\da_det_train.py              # final model on all data, now with ESC-50
```

**Expected differences on your laptop:** the laptop has all 174 Salford files rather than the 55 used here, so the held-out Salford part will have more windows. The flight events are the same 20, so the conclusions should hold.
