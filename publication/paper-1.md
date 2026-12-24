<!-- WORKING NOTES: delete this block before submission -->
> **Status:** draft v1, 24 Dec 2026. **Target:** *Applied Acoustics* (Elsevier; Q1 in SJR 2025, Acoustics and Ultrasonics). Every number below comes from a file in the repository or from a run made on 24 Dec.
>
> **Must be fixed before submission**
> 1. **Thresholds were chosen on the test recordings.** The stage-2 threshold, random-forest floor and 6-of-8 rule were swept on the same DDL, Western Sydney and machine-noise data reported here. Freeze them, then test on data never used.
> 2. **The false-alarm test is in-sample.** `test_events()` in `ana_det_combined.py` loads the final stage-2 model, which was trained on the same ESC-50 and DADS clips. Use the fold models.
> 3. **Independent test at range:** the Fraunhofer IDMT Berne 2022 recordings (Zenodo 17525811; three drones, GPS, up to 430 m). This solves item 1 and allows a direct comparison with ref. [8].
> 4. **Real drone-free hours.** The DDL paper describes two 10-minute sessions of environment noise only; check whether your download has them (code `XXXX` in the file names). The Western Sydney set also lists no-drone background.
> 5. **A deep-learning baseline** (pretrained CNN) next to the random forest. Reviewers will ask.
> 6. Leave-one-drone-out and leave-one-site-out training for stage 2.
>
> **Smaller:** authors, affiliations, funding; licences of all recordings; reference details marked †; check the journal's current guide for abstract and highlight limits.
<!-- END WORKING NOTES -->

# Tracking blade-pass harmonics over seconds for single-microphone drone detection: gain, limits and a site-learned background

**Authors:** [to be completed]

## Highlights

- Tracking blade-pass harmonics for 5 s lowers the required SNR by 8 dB
- The tracker alone reaches −16 dB; the drone/non-drone classifier costs half of that
- A Phantom 4 Pro is in alarm 71 % of the time at 130–160 m with one microphone
- One minute of learned background removes steady machine tones
- Beyond 160 m a line near 99 Hz, probably mains hum, often captures the track

## Abstract

Acoustic drone detectors usually classify about one second of sound from its broadband spectral shape, and they fail once the drone is no louder than the background. The blade-pass harmonics of a multirotor remain in narrow frequency bands for much longer. We describe a single-microphone detector that scores harmonic series in whitened spectra, follows the best series over 5 s by dynamic programming, standardises it against a background learned in the first minute at the site, and passes the track to a small classifier. On 405 simulated scenes the complete system reaches 50 % detection at a band signal-to-noise ratio of −8.2 dB, against 0.1 dB for a one-second random forest: a gain of 8.3 dB (95 % interval 6.7–10.3 dB). The tracker alone reaches −15.8 dB at 1 % false alarms, so rejecting other harmonic sounds costs about half of the available gain. In public recordings of a Phantom 4 Pro at a rural site, the system is in alarm for 71 % and 24 % of decisions at 130–160 m and 160–210 m; the random forest detects 14 % and 5 %; these figures rest on one or two flights per distance, with thresholds chosen on the same recordings. For a Mini 2 at a suburban site the tracker has no stable tone to follow beyond about 30 m, and the random forest detects more. We quantify the gain against integration time and identify mains hum and the second-stage classifier as the next limits.

**Keywords:** drone detection; blade-pass frequency; harmonic tracking; track-before-detect; background adaptation; passive acoustics

## 1. Introduction

Microphones are cheap, passive, and work in darkness and without a radio link, which makes them a useful layer in drone surveillance. Range is their weakness. Published single-sensor results mostly end between 100 and 150 m. Jeon et al. [1] tested deep networks up to 150 m. A recent harmonic-feature method reports 78 % recognition accuracy for a Phantom 4 Pro at 120 m [2]. A convolutional network pretrained on a large audio corpus detects 52–58 % of one-second segments at 100–150 m at a 1 % false-positive rate, and almost none beyond 200 m [8].

Microphone arrays reach farther. The Stevens system found the direction of a Phantom 4 at up to 360 m in quiet conditions [3], and a ten-microphone array tracked one to about 340 m [4]. Those results combine array gain with processing gain. How much can be obtained from processing alone, with one microphone, is less clear.

Most detectors classify a short window by its overall spectral shape. A distant multirotor offers little there: its broadband sound sinks into the background, while a few harmonics of the blade-pass frequency (BPF) stand out in narrow bands for many seconds. Exploiting them is an old idea in passive sonar, where frequency lines are tracked before a detection is declared [5]. In drone acoustics, harmonic methods have served mainly to estimate the BPF or to select bands for direction finding; Itare et al. [6], for example, estimate the BPF reliably down to −14 to −16 dB in simulation. An estimate of frequency is not yet a detection, because many ordinary sounds are harmonic too.

This paper asks three questions:

1. How much signal-to-noise ratio (SNR) does tracking the harmonics over seconds gain over a one-second classifier?
2. How much of that gain survives once other harmonic sounds must be rejected?
3. Can the detector learn the steady tones of a site by itself?

Our contributions are a complete, low-cost detector; a measurement of its gain against integration time; a breakdown showing where the gain is lost; and tests on public recordings only, including the cases where the method fails.

## 2. Method

Figure 1 shows the processing. The input is one channel sampled at 16 kHz.

![Figure 1](fig/p1_fig1_pipeline.png)

**Figure 1.** Processing chain. The harmonic route (blue) and the one-second random forest (orange) feed one decision.

### 2.1 Harmonic score

Frames of 4096 samples (0.256 s, 3.9 Hz bins) with 50 % overlap are Hann-windowed and transformed. The power spectrum $P(f)$ is divided by its running median over ±100 Hz, scaled so that noise has unit mean. The excess is

$$E(f) = \min\!\left(\frac{P(f)\,\ln 2}{\mathrm{med}_{\pm100\,\mathrm{Hz}} P},\; 20\right) - 1 .$$

The cap stops a single loud tone from dominating.

For each candidate BPF $f_0$ between 90 and 700 Hz, in steps of 0.25 %, the excess is summed over the bins $\mathcal{B}_k$ within ±1.5 % of harmonics $k f_0$, $k = 1 \dots 8$, and divided by the square root of the number of bins:

$$Z(f_0) = \frac{\sum_{k=1}^{8}\sum_{f\in\mathcal{B}_k(f_0)} E(f)}{\sqrt{\sum_k |\mathcal{B}_k(f_0)|}} .$$

The ±1.5 % band holds the slightly different speeds of the four to six rotors. $Z$ is then standardised across all candidates of the frame using the median and the median absolute deviation. This step makes the score respond to harmonicity: a spectrum that is peaky everywhere, such as speech or birdsong, raises all candidates together.

### 2.2 Tracking

Scores are combined in steps of 0.51 s and capped at 6, so that a short loud event cannot outscore a weak tone that persists. Over the last $T = 5$ s, dynamic programming finds the path $f_0(n)$ with the largest summed score, under the constraint that $f_0$ changes by at most 0.5 % per step. That limit covers the Doppler change of a distant drone and slow speed changes. The decision statistic is

$$s = \frac{1}{\sqrt{N}} \max_{\text{paths}} \sum_{n=1}^{N} Z_n\big(f_0(n)\big),$$

updated every 0.5 s.

### 2.3 Background learned at the site

Steady machines and mains hum are harmonic as well, and no training set contains the ones present at a particular site. The detector therefore treats the first 60 s after start-up as drone-free. For every candidate $f_0$ it stores the mean and spread of the step score, and later steps are standardised against this map. A constant tone thus cancels, while a new or changing one remains. The site threshold is the largest score seen during learning plus 1.5, and never less than 6.5. The map continues to adapt with a 10-minute time constant, only while the score stays below half the threshold.

A drone that is already present during the first minute would be learned as background. It becomes visible again when its speed or Doppler shift changes. This is a known weakness and has not been measured here.

### 2.4 Second stage: is the track a drone?

Twenty-two features describe the track: its score, frequency, jitter, drift and persistence; the distribution of energy over harmonics; the odd/even balance; line splitting; a subharmonic ratio; the distance to multiples of 50 and 60 Hz; and the gain from a tracker allowed to drift four times faster. Gradient-boosted trees turn them into a probability. Training used real recordings only: drones from Salford [9], DADS [10], UaVirBASE [11], DDL [7] and Western Sydney [12], and non-drone sounds from DADS and ESC-50 [13]. Decisions on distant drones whose track lay on a mains line were removed from training, because there the track follows the hum and not the drone.

### 2.5 Baseline and combined decision

The baseline is a random forest (64 trees) on 116 features of one-second windows: mel-band levels, cepstral coefficients, harmonicity and spectral shape. In grouped cross-validation it reaches an area under the curve of 0.99. That figure falls to 0.94 and 0.81 when training and test come from different datasets.

In the combined system a decision counts as a *hit* if the forest probability exceeds 0.95, or if the track score exceeds the site threshold and the second stage exceeds 0.8 (0.9 without site learning). An *alarm* requires 6 hits among the last 8 decisions, i.e. 4 s.

## 3. Data and evaluation

**Table 1.** Recordings used for testing.

| Data | Drone and setting | Range | Second-stage model | Used for |
|---|---|---|---|---|
| DDL [7] | Phantom 4 Pro, rural; Mini 2, suburban; 30 m altitude | 12–249 m | trained without the tested session | detection by range |
| Western Sydney [12] | Air 3, one flight with GPS | 8–130 m | trained without this drone or site | site learning, detection |
| Salford [9] + machine clips | three drone types, hovering | 10 m, mixed at set SNR | trained without the tested recording | steady-tone background |
| ESC-50 [13], DADS [10] | 592 non-drone events | – | **final model (saw these clips)** | false alarms |
| Simulated scenes | five drones, hovering | 0–300 m | final model (never saw simulated sound) | SNR gain |

**Simulated scenes.** A physics-based generator computes the sound of a hovering multirotor from its blade loads, including ground reflection and air absorption (companion paper). Five drones at 30, 60 and 120 m height and 0–300 m horizontal distance were combined with a synthetic background of 35, 45 or 55 dB(A), giving 405 scenes. Results are expressed against band SNR (50–4000 Hz), which depends less on the generator's absolute levels than range does.

**Real recordings at range.** In DDL the drone hovers at a fixed bearing at the larger distances. Each distance therefore comes from one or two flights, and the decisions within a flight overlap in time. We report shares of decisions together with the number of flights, and give no confidence intervals for them, because decision counts would overstate the evidence.

**Track correctness.** For the Phantom 4 Pro we also check, without any classifier, whether the track lies within ±6 % of its blade-pass tone (176 Hz). A random track would do so 5.8 % of the time. The Mini 2 recordings, which contain no such tone, serve as a control.

**Selection of thresholds.** The operating point was chosen from a sweep on the DDL, Western Sydney, machine-noise and event tests reported below. The corresponding results are therefore optimistic. The tracker-only results and the integration-time experiment do not depend on that choice, although the tracker settings were tuned on earlier simulated scenes.

## 4. Results

### 4.1 Gain in SNR

![Figure 2](fig/p1_fig2_snr.png)

**Figure 2.** Share of decisions detected against band SNR on simulated drones. Full system and random forest: 405 scenes, markers are 4 dB bins, lines are logistic fits. Tracker alone: 5 s integration, threshold at 1 % false alarms on 40 min of synthetic background.

The random forest needs 0.1 dB for 50 % detection (95 % bootstrap interval −1.4 to 1.9 dB) and the full system −8.2 dB (−9.3 to −7.0 dB). The gain is 8.3 dB (6.7 to 10.3 dB). By drone it ranges from 4.2 dB (Mini) to 11.6 dB (Mavic). Neither detector gave a false hit on the synthetic background.

The tracker alone, with its threshold at 1 % false alarms per decision, needs only −15.8 dB. The remaining 7.6 dB is lost to the second stage and to the stricter site threshold. The two curves use different scene sets and false-alarm settings, so this split is approximate, but it is large enough to identify the classifier as the main limit.

### 4.2 Integration time

![Figure 3](fig/p1_fig3_integration.png)

**Figure 3.** SNR for 50 % detection by the tracker alone against integration time, at 1 % false alarms. Grey: single drones.

**Table 2.** Tracker alone: SNR for 50 % detection (dB).

| Integration time | 1 s | 2 s | 5 s | 10 s |
|---|---|---|---|---|
| Mean of five drones | −11.7 | −13.6 | −15.8 | −17.6 |
| Incoherent sum, −5 log₁₀ T | −11.7 | −13.2 | −15.2 | −16.7 |

Ten seconds gain 5.9 dB over one second, slightly more than the 5 dB expected from incoherent summation. Using four harmonics in place of eight changes the result by only 0.1 dB, which means that the first four carry nearly all of the usable tonal energy. These tests used steady hovering; manoeuvres will reduce the benefit of long integration.

### 4.3 Real drones at range

![Figure 4](fig/p1_fig4_real.png)

**Figure 4.** Public DDL recordings. Flights contributing fewer than 20 decisions to a range bin are not counted in the labels.

**Phantom 4 Pro, rural.** Up to 130 m the full system is in alarm for 95–98 % of decisions. At 130–160 m it is in alarm for 71 % and the random forest detects 14 %; at 160–210 m the figures are 24 % and 5 %. At 210–260 m neither detector is useful (4 % and 13 %).

The tracks confirm that the drone itself is being followed. They lie on its blade-pass tone in 99 %, 61 % and 41 % of decisions at 130–160, 160–210 and 210–260 m. Chance is 5.8 %, and the Mini 2 control gives 3.5 %. The drone is therefore still traceable at distances where the second stage rejects it.

Many of the lost tracks share one cause: 38 % of all tracks beyond 160 m sit on a line near 99 Hz, probably mains hum, rising to 53 % in the farthest flight. DDL recordings contain no labelled drone-free start, so site learning could not be applied to them.

**Mini 2, suburban.** The full system is in alarm for 82 % of decisions below 30 m, 34 % at 30–60 m, and 8–9 % at 60–130 m. The random forest detects 33–65 % between 60 and 130 m. It does so at a threshold that also reacts to about 20 % of loud non-drone events, so the two are not at equal false-alarm rates. Even so, harmonic tracking does not help here: this small drone shows no stable tone above the suburban background.

### 4.4 Learning the site

**Table 3.** Western Sydney flight, first 60 s learned. The drone, site and recorder were all absent from second-stage training.

| Range | 0–25 m | 25–50 m | 50–80 m | 80–140 m |
|---|---|---|---|---|
| Decisions | 97 | 31 | 70 | 109 |
| Tracker with site learning | 99 % | 100 % | 63 % | 2 % |
| Full system, alarm | 89 % | 100 % | 39 % | 2 % |

With a fixed threshold the tracker is above threshold in every drone-free decision at this site, because of a steady line near 99 Hz. After learning, 1 of 11 drone-free decisions exceeds the threshold for the tracker, and none does for the full system. Eleven overlapping decisions are too few to estimate a false-alarm rate; they only show that the steady line no longer triggers the detector.

A second test looped three machine-like clips over a 35 dB(A) background and added real hovers after learning. The fixed threshold again fired continuously. After learning there were no false alarms, and the full system was in alarm for 5 %, 31 % and 70 % of decisions at −10, −5 and 0 dB. Because the looped clips repeat exactly, real machines will be harder.

### 4.5 False alarms from new sounds

After one minute of learning, 592 loud drone-free events (ESC-50 and DADS) were played over synthetic backgrounds, 3 s apart. They produced 25–35 alarms per run, equal to 4.2–5.9 % of events. Between 36 % and 59 % of them came from DADS clips with steady harmonic lines; aircraft and helicopters were the next largest group. The second stage had been trained on these clips, so the rate for unseen sounds will be higher. At its own threshold of 0.58 the random forest raised alarms on about 20 % of events.

### 4.6 What this means for range

**Table 4.** Simulated detection range (m) in a 35 dB(A) background: largest slant distance before the share of hits falls below one half, for drone heights of 30 / 60 / 120 m. "–": not detected at the nearest point.

| Drone | Random forest | Full system |
|---|---|---|
| Mini | – / – / – | – / 59 / – |
| Mavic | 29 / 64 / – | 104 / 64 / 155 |
| FPV | – / – / – | 153 / 161 / 140 |
| H520E | 58 / 64 / – | 104 / 161 / 121 |
| Matrice 300 | 153 / 64 / – | 104 / 116 / 191 |

The full system reaches farther in most cases, though not in all: the Matrice 300 at 30 m height is heard to 153 m by the random forest and to 104 m by the full system. Range depends strongly on height, because ground reflection shifts the spectral notches. Each entry rests on short scenes with two noise realisations and should be read as an indication only. At 45 dB(A) the longest range is 119 m, and at 55 dB(A) it is 38 m.

## 5. Discussion

**The tracker is ahead of the classifier.** Tracking recovers the harmonics of a drone at −16 dB, but the system as a whole detects at −8 dB. The DDL recordings show the same pattern: at 160–210 m the track is on the drone in 61 % of decisions and an alarm is raised in 24 %. Effort is better spent on the second stage, above all on training examples at low SNR, than on further tracking gain.

**Mains hum is a specific, removable limit.** A line near 99 Hz captures a large share of far tracks. Site learning is designed for this case, and tracking several candidates in parallel would let the drone survive as the second-best track.

**Comparison with other work.** Reuter et al. [8] report 52–58 % detection at 100–150 m at 1 % false positives per one-second segment with a pretrained network. Our 98 % at 100–130 m and 71 % at 130–160 m come from other recordings, a different drone mix, 5 s of integration plus a 4 s alarm rule, and an uncontrolled false-alarm rate at that site. The numbers cannot be ranked against each other. Both methods lose the drone near 200 m.

**Cost of latency.** Integration and persistence add several seconds. A drone approaching at 15 m/s covers about 75 m during 5 s of tracking, which offsets part of the extra range for fast targets.

**Limitations.**

- Each real range bin beyond 130 m rests on one or two flights of one drone at one site.
- Thresholds were selected on the reported recordings, and the false-alarm test includes training clips.
- The second stage was tested on unseen sessions, but for DDL not on an unseen site or drone.
- No long drone-free recording was available, so no false-alarm rate per day can be given.
- Simulated scenes contain hovering drones only and no wind refraction or atmospheric turbulence.
- We made no flights of our own.

## 6. Conclusions

Following blade-pass harmonics for 5 s lets a single microphone detect simulated multirotors at 8 dB lower SNR than a one-second classifier. In public recordings it raises detection of a Phantom 4 Pro at 130–160 m from 14 % to 71 % of decisions. The tracker could gain a further 7–8 dB if other harmonic sounds could be rejected as reliably at low SNR. One minute of learned background removes steady tones that otherwise trigger the detector continuously. The method needs a stable tone, and gives no benefit for a very small drone in suburban noise.

## Declarations

**Data availability.** All recordings are public [7, 9–13]. Code: [repository and version to be added].

**Generative AI.** [Elsevier asks authors to declare this. Generative AI tools helped write the analysis code and this draft; describe the use and confirm that the authors reviewed the content and take responsibility for it.]

**Funding, competing interests, author contributions:** [to be completed]

## References

† = details not checked against the source on 24 Dec; verify before submission.

1. S. Jeon et al., "Empirical study of drone sound detection in real-life environment with deep neural networks," *EUSIPCO*, 2017. doi:10.23919/EUSIPCO.2017.8081531
2. [authors†], "Research on sound recognition of long-distance UAV based on harmonic features," *Drones* 10(1), 25, 2026. doi:10.3390/drones10010025
3. A. Sedunov et al., "Stevens drone detection acoustic system and experiments in acoustics UAV tracking," *IEEE HST*, 2019. doi:10.1109/HST47167.2019.9032916
4. N. Itare, J.-H. Thomas, K. Raoof, "Genetic algorithm-based acoustic array optimization for estimating UAV DOA using beamforming," *Drones* 9(2), 149, 2025. doi:10.3390/drones9020149
5. R. L. Streit, R. F. Barrett, "Frequency line tracking using hidden Markov models," *IEEE Trans. Acoust. Speech Signal Process.* 38(4), 586–598, 1990.†
6. N. Itare, J.-H. Thomas, K. Raoof, T. Blanchard, "Acoustic estimation of the direction of arrival of an unmanned aerial vehicle based on frequency tracking in the time-frequency plane," *Sensors* 22(11), 4021, 2022. doi:10.3390/s22114021
7. S. Safavi, O. Cayli, M. A. Safavi, B. Cook, W. Wang, "DDL: A dataset for drone detection and localization from multi-channel audio and a deep uncertainty-aware framework," *IEEE MLSP*, 2025. doi:10.1109/MLSP62443.2025.11204285
8. P. M. Reuter, M. Ohlenbusch, C. Rollwage, "Improving acoustic drone detection generalization through pretraining and data augmentation," arXiv:2605.31329, 2026.
9. C. Ramos-Romero, N. Green, C. Asensio, A. J. Torija Martinez, "DroneNoise Database," University of Salford, 2023. doi:10.17866/rd.salford.22133411
10. "Drone Audio Detection Samples (DADS)," Hugging Face dataset.† [creator, version, licence]
11. G. Jekateryńczuk, R. Szadkowski, Z. Piotrowski, "UaVirBASE: A public-access unmanned aerial vehicle sound source localization dataset," *Appl. Sci.* 15, 5378, 2025. doi:10.3390/app15105378
12. B. Jahir Rodriguez, S. Chevtchenko, S. Afshar, "UAV acoustic localization dataset: 24-channel beamformed recordings of a DJI Air 3 drone with synchronized GPS flight logs," Western Sydney University, 2026. doi:10.26183/07nm-4p35
13. K. J. Piczak, "ESC: Dataset for environmental sound classification," *ACM Multimedia*, 2015.†
