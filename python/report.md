# ADL — Python reference detector and classifier: first report

**Date:** 12 December 2026  
**Code:** `python/da_det_audio.py`, `da_det_features.py`, `da_det_data.py`, `da_det_metrics.py`, `da_det_train.py`, `da_det_train_classifier.py`, `da_det_detect.py`, `da_det_report_figures.py`  
**Status:** first working version, evaluated on public datasets only

> **Read `validation_report.md` (12 December) before quoting these numbers.** On a held-out test the detector holds up (AUC 0.990), but across datasets it does not: AUC 0.94 from DADS to Salford + ESC-50, and 0.81 in the other direction. The 5 % window false-alarm rate is about 85 alarm events per hour of no-drone audio.

## 1. Summary

- **What it is:** an acoustic drone detector (one random forest on 116 window features, decision p(drone) > threshold), plus an optional drone-type classifier, written in Python. Every step is designed to map onto a Cyclone V SoC FPGA (now the DE10-Nano, see `verilog/`).
- **Detector:** under recording-grouped cross-validation it reaches **AUC 0.99**. It detects **96 % of drone windows at 5 % false alarms** (1 s windows).
- **Classifier:** on the four Salford drones, it identifies **90 % of windows** and **19 of 20 flights** (majority vote).
- **Harmonicity-only baseline:** a single dB threshold, AUC 0.83. It is the forest's most important feature, but as a gate it would only remove about a third of the noise windows, so the detector does not use it as a separate stage. (Earlier versions of this report called it "stage 1" and the forest "stage 2"; the tables keep those labels.)
- **Main limitation:** the no-drone data is narrow (two DADS shards, 27 minutes). False alarms in a real outdoor scene are not yet measured.

## 2. Data

| Source | Use | Files / events | 1 s windows | Label |
|---|---|---|---|---|
| DADS dev, `drone_long` (shard 17) | drone | 35 recordings, 82–316 s | 12,624 | clip label |
| DADS dev, `drone_short` (shards 04, 17) | drone | 100 clips, 0.5 s | 100 | clip label |
| DADS dev, `no_drone` (shards 01, 02) | no drone | 192 clips | 2,874 | clip label |
| Salford DroneNoise, 4 drones | drone; drone type | 55 of 174 files, 20 events | 2,097 | weak: within 20 dB of the file's loudest window |

**Total:** 17,695 windows (14,821 drone, 2,874 no drone) from 212 recording groups.

**Not used:** Al-Emadi, because its licence forbids security and surveillance use.

**Salford files:** this run used the 55 files copied to the test workspace. A run on the laptop uses all 174.

## 3. Method

### 3.1 Pre-processing

1. Read any PCM or float WAV and mix it to mono.
2. Remove DC. Many DADS clips carry a DC offset: 72 % of shard 04 and 21 % of shard 17.
3. Resample to 16 kHz.
4. Apply a one-pole DC blocker (about 5 Hz, `dc_k = 9`), the same filter as the FPGA input (`verilog/rtl/adl_dcblock.v`). This was added on 12 December for the FPGA version; see the note in section 4.

### 3.2 Frame features

Frames are a 2048-point FFT with a 512-sample hop, which is 128 ms frames every 32 ms. The FFT size is the same as GSL `fft_2048`. Each frame gives:

| Feature | Definition | FPGA cost |
|---|---|---|
| Log-mel, 40 bands, 50–4000 Hz | Minus the frame mean, so the level drops out | MAC + log LUT |
| MFCC 0–12 | DCT of the log-mel | MAC |
| **Harmonicity** and f0 | Whitened harmonic comb (below) | adds, compares |
| Flatness, centroid, low-band ratio (< 1.5 kHz), level | Standard definitions | MAC + divide |

**Whitened harmonic comb (stage 1):**

1. Compute L = 10·log10(P).
2. Subtract the local floor, a moving mean over 17 bins (±62 Hz), and clip the result to 0–30 dB.
3. Allow ±1 bin tolerance by taking a 3-bin running max.
4. For each candidate blade-pass f0 from 60 to 500 Hz, average the first 4 harmonics.
5. Harmonicity is the maximum of these averages, and its argmax gives f0.

Compared with a plain log-domain harmonic product spectrum, this raised stage-1 AUC from 0.64 to 0.83. That is because broadband and low-frequency noise no longer score as harmonic.

### 3.3 Window features

Windows are 1 s long with a 0.5 s hop. Each window has 116 features:

- the mean and std of each log-mel band and MFCC 1–12;
- harmonicity mean, std and 90th percentile;
- median f0, median f0 step and the fraction of steady-f0 frames;
- flatness mean and std, centroid mean and std, low-band mean;
- level std.

### 3.4 Models

| Stage | Model | Size |
|---|---|---|
| 1 | Threshold on `harm_mean` | 1 compare |
| 2 | Random forest, 64 trees, max depth 10, min leaf 5, balanced class weights | 23,036 nodes, about 112 KB as 5-byte fixed-point nodes |
| Type | Random forest, same settings, 4 classes | similar |

### 3.5 Validation

- **Detector:** 5-fold `StratifiedGroupKFold`. All windows of one recording stay in the same fold. Each long DADS clip is its own group, short DADS clips are grouped in blocks of 100 shard rows, and each Salford event (all its microphones) is one group.
- **Classifier:** 3-fold, grouped by flight event.
- **Why grouped:** random window splits put near-identical slices in both training and test. This inflates scores, the data-leakage problem reported for EchoHawk.
- **Thresholds:** they are set on the out-of-fold scores for a 5 % false-alarm rate.

## 4. Results

> **Note (12 December, FPGA version):** the tables below come from the run before the DC blocker was added to the features. After retraining with it, on the same data:
>
> - **Detector, stage 2:** AUC 0.988, Pd 0.711 at 1 % FA and 0.941 at 5 % FA (it was 0.989, 0.712 and 0.955).
> - **Drone type:** 91.1 % of windows and 19 of 20 events correct.
>
> Re-run the scripts in section 7 to refresh the tables and figures. The FPGA design and its checks are in `verilog/` (`verilog/docs/adl_fpga.md`).

### 4.1 Detector

![ROC](report_fig/roc.png)

| | AUC | Pd @ 1 % FA | Pd @ 5 % FA | Pd @ 10 % FA |
|---|---|---|---|---|
| Stage 1: harmonicity threshold | 0.830 | 0.136 | 0.376 | 0.574 |
| Stage 2: random forest | 0.989 | 0.712 | 0.955 | 0.988 |
| Stage 2, DADS windows only | 0.990 | 0.738 | 0.957 | 0.988 |
| Stage 2, trained on DADS only (`--no-salford`) | 0.991 | 0.778 | 0.955 | 0.982 |

Removing Salford windows from the test, or from the training, hardly changes the result. So the Salford recordings, which contain only drones, do not carry the score by acting as a "site = drone" shortcut.

![Detection rate per source](report_fig/per_source.png)

**At 5 % false alarms,** stage 2 detects 91–99 % of the windows of every drone source:

- Lowest: DJI FPV, 0.91.
- Highest: Yuneec H520E, 0.99.

**Short DADS clips** are easy for stage 1 (0.99), because these 0.5 s clips are close, loud and strongly tonal.

![Harmonicity distribution](report_fig/harmonicity_hist.png)

**Stage 1 as a gate:** cascading a permissive stage 1 with stage 2 gives:

| Stage-1 gate keeps | Threshold | Noise passed to stage 2 | Cascade Pd | Cascade FA |
|---|---|---|---|---|
| 99 % of drones | 7.0 dB | 72 % | 0.948 | 0.049 |
| 95 % of drones | 7.4 dB | 66 % | 0.912 | 0.049 |
| 90 % of drones | 7.8 dB | 57 % | 0.869 | 0.046 |

- **Workload:** the gate saves only 30–40 % of stage-2 work.
- **Why so little:** there are two reasons. Far drones (DADS long clips, Salford flyovers) have weak harmonics. And the DADS noise is bimodal: one cluster near 7 dB and one near 8.5 dB.
- **Conclusion:** on the FPGA, stage 1 is better used as a feature, and as a trigger for direction finding, than as the only gate.

![Feature importance](report_fig/feature_importance.png)

**Most important features:**

1. `harm_mean` (0.079)
2. `f0_step_median` (0.047), which measures how steady the blade-pass frequency is
3. `harm_p90` (0.046)
4. The upper mel bands, 3–4 kHz
5. `level_std`

The physical cues (harmonicity, a stable f0) rank above generic spectral shape.

### 4.2 Drone-type classifier (Salford)

![Confusion matrix](report_fig/confusion.png)

| Class | Precision | Recall | F1 | Windows | Events |
|---|---|---|---|---|---|
| 3p, DJI Mini 3 Pro | 0.921 | 0.909 | 0.915 | 473 | 6 |
| Fp, DJI FPV | 1.000 | 0.979 | 0.989 | 333 | 3 |
| M3, DJI Matrice 300 RTK | 0.836 | 0.973 | 0.900 | 667 | 7 |
| Yn, Yuneec H520E | 0.926 | 0.784 | 0.849 | 624 | 4 |
| **Window accuracy** | | | **0.903** | 2,097 | 20 |
| **Event accuracy (majority vote)** | | | **0.95 (19/20)** | | |

The main confusion is Yuneec windows predicted as Matrice 300 (18 % of Yuneec windows). Both are larger multirotors with low blade-pass frequencies.

### 4.3 Example

![Example detection](report_fig/example_detection.png)

This is `da_det_detect.py` on a Matrice 300 flyover (Salford, mic 5, event 5).

- **Detection:** 1.5–17.4 s and 18.4–19.4 s.
- **Type:** M3, probability 0.93.
- **Caveat:** this file was in the training set, so it only demonstrates the output.

### 4.4 Speed

On one CPU core in Python, 104 s of audio takes 0.21 s for features and 0.01 s for the forest, about 500× real time. The forest is cheap. Most of the hardware cost is the FFT and the per-frame features, which the GSL FFT core already covers.

## 5. Limitations

1. **No-drone variety:** there are only 192 clips (27 minutes) from DADS shards 01 and 02. Wind, rain, insects, traffic, generators, aircraft and helicopters are under-represented, so the 5 % false-alarm figure is for this data only.
2. **Weak labels:** Salford windows are labelled by level (20 dB rule), not by hand. Quiet approach and departure windows are excluded, so the hardest far-range cases are missing.
3. **Few events for the type classifier:** there are 3–7 events per drone and one site. The results are a sanity check, not a general claim about drone-type identification.
4. **Single channel:** direction finding (SRP-PHAT, the 9-microphone Salford array) is not in this version.
5. **No distance or SNR curve:** detection range is not yet estimated.

## 6. Next steps (dataset-only)

1. **More no-drone data:** add about 1,000 clips from DADS shards 00–03 with `dads_select_set.py --add --nodrone 1000 --apply`.
2. **Cross-dataset test:** train on DADS and test on Salford, then the reverse.
3. **SNR mixing:** mix Salford drones into DADS and public outdoor noise (DEMAND, ESC-50 wind, rain, engine and helicopter clips) at +10 to −15 dB. Report Pd against SNR, which gives an equivalent-range curve.
4. **Hard negatives:** test false alarms separately on helicopter, engine, insect and wind clips.
5. **PCEN:** replace frame-mean normalisation with PCEN, for stationary noise.
6. **Small CNN:** train an int8 CNN (about 70 k parameters) on log-mel patches and compare it with the forest at equal false-alarm rate.
7. **Fixed point:** build a fixed-point model of the front end to choose bit widths before writing Verilog.
8. **Direction finding:** add SRP-PHAT on the Salford line array.

## 7. Reproduce

From `D:\GitHub\ADL`:

```powershell
python -m pip install -U numpy scipy scikit-learn joblib matplotlib
python python\da_det_train.py            # writes models\detector_*.{joblib,json,npz}
python python\da_det_train_classifier.py          # writes models\classifier_*.{joblib,json,npz}
python python\da_det_report_figures.py            # redraws python\report_fig\*.png
python python\da_det_detect.py dataset\salford\wav\Ed_M3_10_F15_N_E_dw_ev5_M5.wav --classify --plot figures
```

The numbers in this report come from the run described in section 2. A run with all 174 Salford files will give slightly different values. Re-run the commands above and update the tables.
