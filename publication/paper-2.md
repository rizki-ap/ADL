<!-- WORKING NOTES: delete this block before submission -->
> **Status:** draft v1, 24 Dec 2026, replaces draft v0 of 17 Dec. **Target:** *Journal of the Acoustical Society of America* (Q1 in SJR 2025, Acoustics and Ultrasonics; check the JCR quartile if your institution uses that). *Journal of Sound and Vibration* is the higher-ranked option, but expects more on the mechanism.
>
> **What changed since v0**
> - The old headline, "in-plane loading explains the low-elevation deficit", **does not hold**. On flights left out of the fit, a plain level offset does as well at low elevation. It is now reported as an open question.
> - The in-plane values stored in `drones.toml` were fitted on one random realisation. Averaged over eight, the Matrice 300 needs none (v1.6 has 0.4).
> - "2.3 → 1.3 dB" was the rms of per-band medians. This paper uses the rms over single 1 s windows everywhere.
> - New and done here: ablation, leave-one-flight-out fit, leave-one-drone-out fit, repeatability of the real flights.
>
> **Must be done before submission**
> 1. **Separate directivity from level.** Use the Salford side microphones (M1, M9) or the low-elevation hover positions.
> 2. **Fit the FPV to a hover, or exclude it.** Its loading is a mean of the other drones, and it supplies most of the improvement.
> 3. Rerun the realism test (AUC 0.997) with averaged settings, and state which generator version it used.
> 4. Repeat the ablation over several seeds; it uses one.
> 5. Train on generated sound, test on real. This is the result most users will look for.
>
> **Smaller:** authors, funding, code release, references marked †.
<!-- END WORKING NOTES -->

# How well does a hover-calibrated multirotor noise model predict flyovers at long range and low elevation?

**Authors:** [to be completed]

## Abstract

Sound from distant drones arrives at low elevation, where few recordings exist and where models calibrated on hovering drones are least tested. We describe a multirotor noise generator that couples flight to sound: trajectory and attitude set the rotor speeds and steady loads, empirical unsteady loads act on every blade element, and a compact Ffowcs Williams–Hawkings formulation radiates the sound over a reflecting ground through an absorbing atmosphere. The generator is compared with 14 calibrated flyovers of four drones, from 10 to about 150 m and from overhead down to 4° elevation. With one additional parameter per drone, and averaged over eight random realisations, it predicts the 100–4000 Hz level of flights excluded from the fit with an rms error of 2.4 dB below 25° elevation and 1.0 dB above. Repeat flights of the same drone differ by 2.4 and 1.0 dB. The additional parameter can represent an in-plane share of the unsteady blade load or a plain level offset; the data do not separate the two at low elevation. Unsteady loading is essential, whereas air absorption changes the band level by about 0.1 dB at these ranges. A single realisation scatters by 0.9–2.7 dB, enough to bias a fit. A classifier still separates generated from real sound almost perfectly, so agreement in level does not imply realism.

## I. Introduction

The noise of small multirotors matters for community annoyance and for acoustic detection. In both cases the interesting listener is often far away, with the drone low above the horizon. Recordings of that situation are scarce, and models are used to fill the gap.

Existing approaches start from different points. Recorded hovers can be resynthesised into flyovers [1]. Prediction-based methods auralise the noise of larger vehicles from computed rotor loads [2]. Reduced-order models scale a harmonic series with rotor speed and distance to estimate detection range [3], and signal-level generators support detector training [4].

Calibration on hover has a known weakness. Meister et al. [5] measured level increases of up to 4 dB between hover and cruise and warn that hover-based models can be substantially wrong in cruise. Directivity adds to the problem. When rotor blades pass close to arms and struts, the unsteady loads create tones [6], and structures close to the rotor can dominate the tonal radiation with complex three-dimensional patterns [7]. A model calibrated underneath a hovering drone does not see that part of the field.

We ask:

1. How accurately does a hover-calibrated physical model predict real flyovers at low elevation, on flights it was not fitted to?
2. Which parts of the model matter there?
3. Can flyover levels reveal *why* a hover-calibrated model is too quiet?

The answer to the third question is largely negative, and we consider it useful: it shows what such data can and cannot support.

## II. Model

### A. Flight and steady loads

The drone follows a hover or a straight flyover, with tilt $\alpha$ set by the balance of weight $W$ and body drag. Each of $N$ rotors of radius $R$ and disc area $A$ carries

$$T = \frac{W}{N\cos\alpha} = C_T\,\rho A(\Omega R)^2 ,$$

which fixes the speed $\Omega$ once $C_T$ is known. The torque is

$$Q = \frac{1}{\Omega}\left[\kappa T v_i + \frac{\sigma C_{d0}}{8}\rho A(\Omega R)^3\right],\qquad v_i=\sqrt{\frac{T}{2\rho A}} ,$$

with solidity $\sigma$. Thrust and drag are distributed over six radial stations in proportion to $r^2$. Rotor speeds differ by a static spread and fluctuate slowly by 1 %.

### B. Unsteady loads

The load on each blade element is multiplied by the local dynamic-pressure ratio and by empirical unsteady terms:

- **Periodic loading** fixed to the airframe, $1-\sum_k a_k\cos k\psi$, where $\psi$ is the blade azimuth from its arm and $a_k = A_h k^{-n}$.
- **Turbulence**, band-limited to 20–600 Hz and independent for each blade.
- **Slow drift** of the unsteady part, below 0.4 Hz.
- **High-order shaping** above the eighth blade harmonic: roll-off, azimuth wander and level bursts.

An optional **in-plane share** $\beta$ applies the low-order periodic load (blade harmonics 1–4) also along the direction of blade motion, scaled by $\beta$ times the station thrust. Axial unsteady forces radiate mostly along the rotor axis and in-plane forces toward the horizon, so $\beta$ mainly raises the level at low elevation.

### C. Radiation and propagation

Each element is a compact point force $\mathbf F$ and volume $V$. The pressure follows Farassat's formulation 1 [8]:

$$4\pi p_L = \frac1c\frac{\partial}{\partial t}\left[\frac{F_r}{r|1-M_r|}\right]_{ret}+\left[\frac{F_r}{r^2|1-M_r|}\right]_{ret},\qquad
4\pi p_T = \rho_0\frac{\partial^2}{\partial t^2}\left[\frac{V}{r|1-M_r|}\right]_{ret}.$$

Delay, Doppler shift, spreading and convective amplification follow from the retarded time and are not added separately. The ground is an image source with a real reflection coefficient, and air absorption follows ISO 9613-1 [9]. Refraction, turbulence scattering, motor noise and quadrupole noise are not modelled.

### D. Numerical checks

**Table I.** Checks against closed-form results.

| Check | Deviation |
|---|---|
| Steady loading vs Gutin's formula, harmonics 1–3, 10–170° | ≤ 0.011 dB |
| Thickness noise vs rotating-monopole solution | ≤ 0.009 dB |
| Doppler shift at 30 m/s | ≤ 0.01 % |
| Spreading, 50 to 100 m | 6.021 dB |
| Absorption vs ISO 9613-2 table | ≤ 3.8 % |

At 60° from the axis the thrust and torque terms almost cancel, and that angle was excluded from the first comparison.

### E. Calibration

For three drones (Mini 3 Pro, Matrice 300, Yuneec H520E), $C_T$, $A_h$, $n$, the speed spread, turbulence, drift and high-order terms were fitted to hovers 10 m above a microphone. The hover fit leaves 1.1–2.3 dB rms on the first eight harmonics.

Two exceptions matter later. The **FPV** had no hover recording: its loading is the mean of the other drones, and its $C_T$ comes from flyover tones. The **Matrice 300** has a turbulence factor for forward flight that was set from one flyover, which is among those used below.

## III. Data and evaluation

**Flyovers.** The DroneNoise database [10] contains calibrated recordings from Edzell, Scotland. We use the centre ground-plate microphone for all 14 flyovers at 10 m height and 15 m/s: five of the Matrice 300 and three each of the other drones. Each lasts 20–30 s and covers 10 to about 150 m and 90° down to about 4°.

**Comparison.** Real and generated signals are aligned at their loudest moment and cut into 1 s windows at whole-second offsets up to ±9 s. The error is the real level minus the level of the generated drone plus measured background, in the 100–4000 Hz band. The background is the quietest second of the same recording. We report the mean and the rms over single windows, below and above 25° elevation.

**Averaging.** The model contains random processes. Unless stated otherwise, the generated power is averaged over eight realisations.

**Held-out fits.** Four variants are compared: the hover-calibrated model with no change; with an in-plane share $\beta$; with a constant level offset $g$; and with both. The extra parameters are fitted per drone on all flights but one and tested on the remaining flight, in rotation. Confidence intervals come from resampling whole flights.

**Reference.** The spread of repeat flights is the standard deviation, across flights of one drone, of the real level at the same offset: 2.4 dB below 25° and 1.0 dB above. A perfect model of the average flight would show about this error on a new flight.

## IV. Results

### A. Accuracy on held-out flights

**Table II.** Error on flights not used in the fit, mean / rms (dB), eight-realisation average.

| Model | 3–25° | 25–90° |
|---|---|---|
| Hover calibration only | +0.7 / 2.8 | +0.9 / 1.9 |
| + in-plane share | −0.5 / 2.4 | 0.0 / 1.0 |
| + level offset | +0.1 / 2.3 | −0.2 / 1.4 |
| + both | −0.1 / 2.4 | +0.2 / 1.4 |
| *Spread of repeat flights* | *2.4* | *1.0* |

![Figure 1](fig/p2_fig2_heldout.png)

**FIG. 1.** rms error on held-out flights.

With one extra parameter, the model predicts an unseen flight about as well as another flight of the same drone would. Hover calibration alone is 0.4 dB worse below 25° (95 % interval 0.2–0.6 dB) and 0.9 dB worse above (0.7–1.0 dB) than the in-plane variant. About 215 windows contribute at low elevation and only about 40 at high elevation.

The result does not transfer between drones. Taking the in-plane share from the mean of the other three drones gives 2.8 dB at low elevation, no better than leaving it out.

### B. In-plane loading or level?

![Figure 2](fig/p2_fig1_elevation.png)

**FIG. 2.** Real minus generated level against elevation. Points: 1 s windows. Lines: means. The fitted in-plane share is zero for the Matrice 300, so only one line is shown.

The two one-parameter models cannot be separated at low elevation. The level offset is ahead by 0.14 dB (interval 0.00–0.27 dB). At high elevation the in-plane model is ahead by 0.4 dB (0.2–0.7 dB), on few windows.

Most of the improvement comes from the FPV (Fig. 2). Without a correction it is too quiet by about 3 dB at *every* elevation, including overhead. That pattern resembles a source that is too weak more than one that radiates in the wrong direction, and the FPV is the drone without a hover calibration. For the H520E the deficit is smaller and largest between 10 and 25°. The Mini changes little and the Matrice 300 needs no correction.

Tone counts do not settle the matter. Between 3 and 25°, 64 % of the FPV's first six harmonics are visible in the recordings, against 35 % in the uncorrected model, 77 % with the in-plane share and 69 % with the offset. For the H520E the recordings show 27 %, and the models 15 %, 40 % and 17 %.

### C. One realisation is not enough

![Figure 3](fig/p2_fig4_seeds.png)

**FIG. 3.** In-plane share fitted separately to each of eight random realisations (points) and to their average (bars).

The band level at a given offset varies between realisations by 0.9 dB (H520E) to 2.7 dB (Matrice 300) below 25°. Fitted to single realisations, the in-plane share of the Matrice 300 ranges from 0 to 0.7, and the average gives 0. Only for the FPV (0.6–1.2) and the H520E (0.6–1.0) is it clearly above zero every time. Any fit of a stochastic noise model to a few flights should therefore average realisations first.

### D. What matters in the model

![Figure 4](fig/p2_fig3_ablation.png)

**FIG. 4.** rms error with one component removed at a time. One realisation, same random sequence throughout, in-plane shares as previously set (Mini 0.2, Matrice 300 0.4, H520E 0.6, FPV 0.8).

- **Unsteady loading is indispensable.** With steady loads only, the model is 8.7 dB too quiet on average above 25°, with an rms error of 9.8 dB.
- **The ground reflection** contributes about 6 dB, as expected on a hard plate.
- **High-order shaping and turbulence** reduce the error at low elevation from 4.2 and 3.7 dB to 3.0 dB, mainly for the Matrice 300.
- **Air absorption and thickness noise** change the rms error by 0.1 dB or less. Up to 150 m the band is dominated by frequencies too low to be absorbed appreciably.

This comparison uses one realisation, so differences below about 1 dB should not be interpreted. That is also why its full-model error (3.0 dB) exceeds the averaged one.

### E. Other recordings

**Table III.** Share of blade-pass harmonics 1–6 visible, real / generated. The recordings are uncalibrated and one level offset was fitted per drone.

| Recording | 3–10° | 10–25° | 25–45° | 45–90° |
|---|---|---|---|---|
| Phantom 4 Pro, 12–249 m [11] | 0.05 / 0.03 | 0.35 / 0.44 | 0.67 / 0.70 | 0.86 / 0.86 |
| Mini 2, 12–149 m [11] | – | 0.06 / 0.13 | 0.20 / 0.36 | 0.40 / 0.72 |
| Air 3, 8–130 m [12] | – | – | 0.08 / 0.12 | 0.21 / 0.27 |

For the Phantom 4 Pro, visible tones fade with range and elevation much as in the recordings, down to 7° at 249 m. The in-plane share of this drone had been set on the same data. The Mini 2 borrows its loading from the Mini 3 Pro, and its tones are too prominent, which again shows that loading values do not transfer between types.

### F. Is the sound realistic?

A random forest given the 116 features of a drone detector was trained to separate real flyovers from generated ones with matched background. It succeeds almost perfectly, with an area under the curve of 0.997, where 0.5 would mean indistinguishable. In the analysed versions the clearest cue was spectral tilt: real flyovers have more energy below about 400 Hz and less at 3–5 kHz. Matching the band level to about 2 dB is therefore a much weaker requirement than sounding real.

## V. Discussion

**Hover calibration carries over better than expected.** Averaged over realisations, the uncorrected model is biased by less than 1 dB. The remaining deficit is concentrated in the FPV and, to a lesser degree, the H520E.

**The cause of the deficit remains open.** An in-plane share is physically reasonable, since rotor–strut interaction produces such loads [6, 7]. A higher source level in cruise is equally reasonable, and up to 4 dB has been measured [5], including on a Matrice 300. A flyover links elevation, range and emission angle along a single path, so level data from one microphone line cannot distinguish the two. Side microphones at the same range but different elevation, or hovers seen from the side, could.

**Use for detection studies.** The model is suitable for relative statements, such as how detectability changes with range, height and background, with an uncertainty of 2–3 dB in level. It is not yet a substitute for real recordings in training a detector.

**Limitations.**

- The flyovers come from one site and one campaign, at one height and one speed, with three to five flights per drone.
- Vertical flight is not covered. In a 6 m/s climb of an Air 3, real tones smear into a broad hump at 150–400 Hz that the model lacks.
- Beyond 150 m, calibrated levels have not been tested, and refraction and scattering are missing.
- The model does not include motor tones.

## VI. Conclusions

A multirotor noise model calibrated in hover, with one further parameter per drone, predicts the band level of unseen flyovers to 2.4 dB below 25° elevation and 1.0 dB above. That equals the spread between repeat flights. The data do not show whether the further parameter represents in-plane loading or a higher level in cruise. Two practical lessons follow: average several realisations before fitting a stochastic noise model, and test any proposed directivity mechanism against a plain level offset on held-out flights.

## Data availability

Recordings are public [10–12]. Generator, drone library and analysis scripts: [repository and version to be added].

## Author declarations

[Authorship, conflicts of interest, funding. State the use of generative AI tools in the analysis code and draft, following the journal's policy.]

## References

† = details not checked against the source on 24 Dec; verify before submission.

1. C. Ramos-Romero, M. Green, N. Green, A. J. Torija, "Synthesis and auralisation of multirotor unmanned aerial systems from hovering flight noise recordings," *J. Acoust. Soc. Am.* 158(5), 3900–3913 (2025). doi:10.1121/10.0039534
2. "Prediction-based auralization of a multirotor urban air mobility vehicle," NASA, NTRS 20205010694.† [authors, year]
3. "Reduced-order computational modeling of small UAV acoustic signatures and SNR-based passive detection range using harmonic aeroacoustic scaling," *Computation* 14(8), 189 (2026).† doi:10.3390/computation14080189
4. D. Shulman, "EchoHawk: A reproducible acoustic pipeline for drone detection, classification, and direction-finding," arXiv:2606.29589 (2026).
5. J. Meister, J. Jäggi, T. Van Renterghem, R. Pieren, "Measured differences in the sound emission of multi-rotor unmanned aerial systems during hover and cruise," *J. Acoust. Soc. Am.* 159, 2398–2415 (2026).
6. R. Zamponi, A. Beni, A. Zarri, J. Christophe, "Prediction of potential interaction noise in a generic rotor–strut arrangement" (2026).† [journal, volume]
7. "Introduction to the special issue on advanced air mobility noise," *J. Acoust. Soc. Am.* 160(2), 1427 (2026), summarising Rendón-Arredondo et al. (2025).† [cite the original]
8. F. Farassat, "Derivation of formulations 1 and 1A of Farassat," NASA/TM-2007-214853 (2007).†
9. ISO 9613-1:1993, *Acoustics – Attenuation of sound during propagation outdoors – Part 1*.
10. C. Ramos-Romero, N. Green, C. Asensio, A. J. Torija Martinez, "DroneNoise Database," University of Salford (2023). doi:10.17866/rd.salford.22133411
11. S. Safavi et al., "DDL: A dataset for drone detection and localization from multi-channel audio and a deep uncertainty-aware framework," *IEEE MLSP* (2025). doi:10.1109/MLSP62443.2025.11204285
12. B. Jahir Rodriguez, S. Chevtchenko, S. Afshar, "UAV acoustic localization dataset," Western Sydney University (2026). doi:10.26183/07nm-4p35
