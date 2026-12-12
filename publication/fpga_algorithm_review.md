# FPGA fit of acoustic drone detection and localization algorithms

Review of the 16 papers in `publication\pdf\` (12 Dec 2026), focused on which algorithms suit an FPGA implementation on the **DE10-Standard (Cyclone V SX SoC: FPGA fabric + dual ARM Cortex-A9)**.

None of the 16 papers implements its method on an FPGA. Compute and memory figures marked *(est.)* are our own rough estimates, not numbers from the papers.

Fit legend: ✅✅ very good · ✅ good · ⚠️ possible with effort or partly on the ARM · ❌ poor fit

## 1. Front-end (features)

| Algorithm | Papers | Fit | Notes |
|---|---|---|---|
| STFT / FFT, 1024–2048 points at 16 kHz | all | ✅ | Already implemented in GSL (`fft_2048`) |
| Log-mel spectrum, 40–128 bands | Jeon 2017, Casabianca 2021, Shulman 2026 (EchoHawk), Marcoux 2026 | ✅ | Sparse multiply-adds plus a log lookup table (GSL has `det_log.hex`) |
| MFCC, about 20 coefficients | Jeon, EchoHawk, Wang 2025 | ✅ | One small DCT (matrix multiply) per frame |
| Harmonic Product Spectrum (HPS): blade-pass frequency estimate | EchoHawk | ✅✅ | Becomes additions in the log domain. Estimated 109 Hz for a 110 Hz synthetic drone. The cheapest drone-specific feature |
| Spectral flatness / centroid / spread | EchoHawk | ✅ | Low flatness = tonal sound; good first-stage check |
| PCEN (per-channel energy normalization) | Vilhurin 2026 | ✅ | One first-order filter per band plus log/exp lookups (GSL has both). Improved robustness to background changes and microphone differences |
| Bispectrum (BPF modulation analysis) | Baars 2021 | ❌ | Offline analysis tool, cost grows with N² |
| Spherical-harmonic directivity | Alkmim 2022 | ❌ | Characterization method for a lab array, not real-time detection |

## 2. Detection (drone / no drone)

| Algorithm | Reported result | Fit | Notes |
|---|---|---|---|
| GMM on MFCC (13 components, 20 MFCC, diagonal covariance) | Jeon: F-score 0.52 on a real street test | ✅ | About 1,000 multiply-adds per frame *(est.)*; weakest accuracy |
| Random forest on MFCC statistics + spectral shape + HPS | EchoHawk: AUC 0.966, detection 0.72 at 1 % false alarms, 0.875 at 5 % (session-grouped evaluation) | ✅✅ | Trees are comparators that evaluate in parallel in a few clock cycles; very small memory |
| Small CNN on 1 s log-mel | EchoHawk "DroneCNN": AUC 0.991, detection 0.94 at 1 % false alarms. Al-Emadi 2021: CNN ≈ 69.6k parameters (RNN 78.5k, CRNN 75.4k) | ✅ | ≈ 70 KB as int8, fits in on-chip memory. About 10 M multiply-adds per inference *(est.)*: a few ms in fabric, about 20 ms on the ARM *(est.)* |
| Larger CNN (3×3 convs up to 256 channels, 7680→1024 dense layer) | Jeon: F-score 0.64 | ⚠️ | About 8 M weights *(est.)*; would need external DDR memory |
| Bidirectional LSTM, 3 layers × 300 | Jeon: F-score 0.80 with 240 ms input (best in that paper) | ⚠️ | About 4 M weights *(est.)*; each step waits for the previous one; bidirectional needs the whole clip |
| CRNN, 4 conv blocks + 2 × 3 bidirectional GRU, multitask (activity + BPF) | Marcoux: BPF error 16 Hz under 150 m, activity accuracy 97 %; 3 s input, 128 mel | ❌ | 16,384-wide input to the recurrent layers: millions of weights. Get the BPF with HPS instead |
| ConvNeXt-Tiny + attention pooling, PCEN input | Vilhurin: F1 raised from 55.4 % to 78.6 % on frontline data | ❌ | Tens of millions of parameters, far beyond a Cyclone V |
| Ensemble of CNN/RNN/CRNN with weighted soft voting | Casabianca: 94.7 % accuracy | ⚠️ | Multiplies cost for a few percent gain |

## 3. Localization (direction of arrival)

Results from EchoHawk, synthetic 8-microphone circular array (radius 10 cm), RMS bearing error:

| Algorithm | −10 dB | 0 dB | +10 dB | Fit | Notes |
|---|---|---|---|---|---|
| Delay-and-sum (Bartlett) | 4.0° | 0.6° | 0.3° | ✅ | Multiply-adds per bin × direction × microphone |
| MVDR (Capon) | 1.6° | 0.8° | 0.3° | ⚠️ | Accumulate the covariance in fabric; invert the small (8 × 8) matrix on the ARM, only at harmonic bins |
| MUSIC | 2.3° | 0.9° | 0.3° | ❌ in fabric | Needs eigendecomposition; not better than MVDR here |
| GCC-PHAT / SRP-PHAT | robust bearing map; several nodes triangulate a position | | | ✅✅ | Already implemented in GSL (`xc_engine`, GCC-PHAT selectable) |
| Kalman / α-β tracker on bearings | error 5.7° → 1.9° on a moving source | | | ✅ | ARM, negligible cost |

Marcoux used a 16-MEMS ground array at 16 kHz; BPF error from the array (31 Hz) was worse than from the onboard microphone (6 Hz), showing how much distance and background noise cost.

## 4. Recommended pipeline for the DE10-Standard

1. **Fabric, always on:** microphone capture → decimation to 16 kHz → FFT (reuse GSL) → log-mel (+ PCEN), HPS blade-pass frequency and spectral flatness → cross-spectra at harmonic bins → SRP-PHAT (reuse GSL `xc_engine`).
2. **Stage-1 detector (fabric):** harmonicity score from HPS + flatness with an adaptive (CFAR-style) threshold. Nearly free; gates the rest.
3. **Stage-2 classifier:** random forest on the fabric features first; then a small int8 CNN (≈ 70k parameters) on 1 s log-mel. Run the CNN on the ARM first and move it to fabric only if the ARM is needed for other work.
4. **ARM:** MVDR at low SNR (optional), Kalman tracking, communication.

New FPGA blocks compared with GSL: log-mel/PCEN front-end, HPS, and a random-forest or small-CNN engine. This combination is not in any of the reviewed papers.

## 5. Lessons to carry over

- **Evaluate by recording, not by clip (EchoHawk).** Clip-level splits put slices of the same recording in train and test; correcting it lowered the random forest's detection at 5 % false alarms from 0.937 to 0.875. Applies to DADS and Al-Emadi.
- **Use the low harmonics for range (Jeon, EchoHawk).** Jeon kept only content below 1.5 kHz; higher harmonics are absorbed first.
- **Expected range (Preprint 2026, model only):** roughly 80 m to over 200 m depending on rotor speed and background (thresholds 35 / 45 / 55 dB(A) for rural / semi-urban / urban).
- **Domain shift matters more than model choice (Vilhurin).** Different microphones and seasons broke the baseline; PCEN and augmentation helped. Record your own site and hardware.
- **Signature facts for feature design:** BPF, shaft rate and their harmonics dominate up to about 6 kHz (Intaratep 2016); larger drones are more broadband, smaller ones more tonal (Yupa Villanueva 2024); rotor-speed control in gusty wind produces frequency and amplitude modulation (Ko 2023, not downloaded).

## Papers used

All in `publication\pdf\`. Most useful for this review: Shulman 2026 (EchoHawk), Jeon 2017, Al-Emadi 2021, Casabianca 2021, Marcoux 2026, Vilhurin 2026, and the 2026 reduced-order preprint. Physics background: Intaratep 2016, Yupa Villanueva 2024, Baars 2021, Alkmim 2022. Reviews (Seidaliyeva 2023, Rahman 2024, Samaras 2019) cover acoustic detection only briefly and mention no FPGA work.
