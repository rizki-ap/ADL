# ADL drone-sound generator: physics, checks, calibration

**Version:** 1.0, 12 December 2026  
**Files:**

- `da_gen_physic.py` (library), `da_gen_clean_signal.py` (stage 1), `da_gen_add_noise.py` (stage 2)
- Checks: `test_gen_physics.py`, `ana_gen_vs_salford.py`, `ana_det_on_synth.py`
- Figures: `gen_fig/`

The generator computes the sound of a multirotor from the forces its blades exert on the air as they rotate and fly. It is a hybrid of first-principles acoustics and three empirical loading amplitudes:

- **From first principles:** the rotor loads come from momentum theory, and the sound from the Ffowcs Williams–Hawkings (FW-H) equation. The propagation effects are Doppler, spreading, ground reflection and air absorption.
- **Fitted:** the unsteady loading (turbulence, arm passage), which no steady theory can predict, is fitted to real recordings.

## 1. Signal path

| Step | Model | Source |
|---|---|---|
| Thrust per rotor | T = W / (N cos α); α = tilt that balances body drag ½ρV²·CdA | force balance |
| Rotor speed | T = C_T ρ A (ΩR)², C_T = 0.012 (fixed-pitch propeller) | rotor similarity |
| Torque | Q = (κ T v_i + σ C_d0/8 · ρ A (ΩR)³) / Ω, v_i = √(T / 2ρA) | momentum + blade-element theory (Leishman, *Principles of Helicopter Aerodynamics*) |
| Radial distribution | 6 Gauss stations per blade, dT/dr and dD/dr ∝ r², scaled to T and Q | uniform lift coefficient |
| Blade motion | Element position = drone track + body rotation (heading, tilt) + hub offset + r(cos ψ, sin ψ, 0); ψ = ∫Ω dt; velocity by differentiation | kinematics |
| Load variation | × dynamic-pressure ratio \|v_inplane\|² / ((Ωr)² + V²): the advancing/retreating blade, and thrust ∝ Ω² when the rpm changes | quasi-steady aerodynamics |
| Arm passage | × (1 − d · exp(−½ (Δψ/σ)²)), σ = arm width / (2r), once per revolution per blade | rotor–airframe interaction |
| Turbulence | × (1 + n_b(t)), band-limited random (20–600 Hz), one process per blade | inflow turbulence |
| Rotor speed | Ω_k(t) = Ω₀ (1 ± trim + e_k(t)): rear rotors faster in forward flight; e_k slow random (1 %, 2 Hz) | flight-controller corrections |
| Sound | FW-H, Farassat formulation 1, compact sources (below) | Farassat, NASA/TM-2007-214853 |
| Ground | Image source: the observer mirrored in z = 0, reflection coefficient R_g (0.8 default; 1 for a ground plate) | image-source method |
| Air | ISO 9613-1 absorption, applied as a time-varying filter at the drone's current range | ISO 9613-1:1993 |

**FW-H, compact form.** Each blade element is a point force **F** on the fluid plus a small rigid volume V:

```
4π p_L(x,t) = (1/c) ∂/∂t [ F_r / (r |1 − M_r|) ]_ret + [ F_r / (r² |1 − M_r|) ]_ret        loading (dipole)
4π p_T(x,t) = ρ0 ∂²/∂t² [ V / (r |1 − M_r|) ]_ret                                           thickness (monopole)
```

The brackets are evaluated at the emission time τ with t = τ + r(τ)/c:

1. They are computed on a fine τ grid (96 kHz).
2. They are interpolated to a uniform reception-time grid and summed over all elements.
3. They are differentiated, then decimated to 16 kHz.

Doppler shift, the convective amplification 1/|1 − M_r|, the 1/r spreading and the propagation delay all come out of the formulation. None is added by hand.

## 2. Checks against closed-form results (`test_gen_physics.py`)

| Check | Result |
|---|---|
| ISO 9613-1 absorption vs the ISO 9613-2 table (10 °C and 20 °C, 70 % RH, 63 Hz–8 kHz) | within 3.8 % |
| Steady loading noise vs **Gutin's formula**, harmonics 1–3, 10°–170° from the axis, 100 m | within **0.011 dB** (46 harmonics) |
| Thickness noise vs the rotating-monopole Bessel formula | within **0.009 dB** |
| Doppler shift of the BPF, 30 m/s flyover | within **0.01 %** (337.7 Hz approaching, 283.6 Hz receding, 308.3 Hz at rest) |
| Spherical spreading, 50 m → 100 m | 6.021 dB |

![Gutin directivity](gen_fig/gutin_directivity.png)

The only angle not compared is 60°. There the thrust and torque terms cancel almost exactly (−13 dB SPL against about 37 dB at 120°), and the far-field formula's neglected terms decide the residue.

## 3. Comparison with real flyovers (`ana_gen_vs_salford.py`)

The Salford flyovers were recreated with each drone's preset, flying at 10 m height and 15 m/s over a ground-plate microphone. The comparison is at the closest approach.

**Unsteady loading amplitudes.** These cannot be predicted by the steady theory, so they were fitted on the four drones together (grid search, octave bands 125 Hz–2 kHz):

| Amplitude | Value |
|---|---|
| Arm-passage dip `arm_depth` | 0.05 |
| Turbulence rms `turbulence` | 0.03 |
| High-band self-noise `selfnoise` | 0 |

**Result with these defaults (generated minus real, dB):**

| Drone | 63 | 125 | 250 | 500 | 1k | 2k | 4k | Total 100–4000 Hz, real / generated |
|---|---|---|---|---|---|---|---|---|
| M300 | −6.0 | −7.2 | +4.5 | +6.4 | +6.8 | +1.9 | −0.2 | 70.7 / 74.8 dB SPL |
| Mini 3 Pro | −19.0 | −8.5 | −7.7 | −1.0 | +0.3 | −2.1 | −6.0 | 54.6 / 49.1 dB SPL |
| FPV | −14.3 | −3.7 | +9.6 | +2.4 | +2.4 | −8.2 | −12.3 | 59.3 / 56.4 dB SPL |
| H520E | −12.3 | −15.6 | +10.4 | +5.6 | +7.0 | +2.2 | −3.1 | 61.4 / 64.8 dB SPL |

The rms difference over 125 Hz–2 kHz and the four drones is **6.8 dB**. Overall levels agree within 3–6 dB with no level fitted per drone.

- **63–125 Hz:** the real recordings are louder, partly because of wind on the microphones (the strongest component of several Salford flyovers is at 40–50 Hz).

![Octave bands](gen_fig/salford_octaves.png)
![Spectrograms](gen_fig/salford_spectrograms.png)

**What the spectrograms show:**

- **M300:** it looks real: the Doppler-shifted BPF, broadband noise peaking at the closest approach, and similar spread in time and frequency.
- **Mini 3 Pro:** a real one shows a **ladder of strong BPF harmonics** (about 230, 470, 700, 950 Hz). The generator produces the fundamental and broadband noise, but too little of the higher harmonics.

Those harmonics come from periodic unsteady loading the model does not have yet:

- blade-to-blade differences;
- rotor–rotor and blade–wake interaction;
- motor and electromagnetic tones.

This is the next physics to add.

## 4. Does the detector hear generated drones? (`ana_det_on_synth.py`)

Each preset flew past one microphone at 30 m height and 10 m/s, with horizontal miss distances of 0–200 m.

- **Clean version:** no background at all.
- **Noisy version:** a 45 dB SPL background (pink + wind + a 25 dB microphone floor). This noise is synthetic, so the detector has never seen it.

The detector read only the WAV. The result is the share of windows within ±2 s of the closest approach that were flagged as drone.

| Closest distance | 29 m | 38 m | 58 m | 104 m | 202 m |
|---|---|---|---|---|---|
| mini, clean | 0.14 | 0.00 | 0.00 | 0.75 | 0.00 |
| mavic, clean | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 |
| fpv, clean | 0.57 | 0.00 | 0.00 | 0.00 | 0.00 |
| h520e, clean | 1.00 | 0.86 | 0.00 | 1.00 | 0.00 |
| m300, clean | 0.43 | 1.00 | 1.00 | 1.00 | 0.00 |
| m300, noisy (SNR +17 … −8 dB) | 0.43 | 0.00 | 0.12 | 0.00 | 0.00 |
| other drones, noisy (SNR +4 … −31 dB) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

![Detector vs distance](gen_fig/det_vs_distance.png)

**The detector, trained only on real recordings, does not reliably recognise generated drones.** On clean audio the result jumps around with distance. With background noise it almost never fires, even at 0 to +4 dB SNR, where it still detected 46 % of real Salford drones mixed into real noise (`validation_report.md`, section 4.4).

There are two causes, and both are expected at this stage:

- **The generator is missing the harmonic ladder** that real small drones have (section 3). The detector relies on that ladder.
- **The detector has never seen this kind of background.** Pink and wind noise are new to it.

What to do next:

- Add the periodic-loading harmonics (section 6).
- Repeat this test. It is now the main measure of the generator's realism.
- Only then use generated audio to augment training, and keep a held-out real test set to check that it helps.

## 5. Limits

1. **Unsteady loading is empirical.** Three amplitudes are fitted to one site, one day and four drones. Other drones, propellers or wind will differ.
2. **Higher BPF harmonics of small drones are underpredicted** (see above).
3. **Motor noise is missing:** there are no electromagnetic tones and no motor or gearbox noise.
4. **Quadrupole noise is neglected.** That is fine at tip Mach numbers of 0.14–0.27.
5. **Simplified propagation:**
   - flat ground with one real reflection coefficient, which ignores frequency-dependent ground impedance;
   - no refraction by wind or temperature gradients;
   - no turbulence scattering.
6. **Rotor loads come from momentum theory with C_T fixed,** not from the real propeller geometry.
7. **Flight paths:** only straight lines and hover. No manoeuvres, acceleration or climb.

## 6. Next steps

1. Periodic loading harmonics: a per-blade load offset and a harmonic loading spectrum a_k ∝ k^−n. Fit them on the Salford hovers, which isolate the tonal part.
2. Motor tones at the electrical frequency (pole pairs × rpm / 60).
3. Stage 3, `da_gen_apply_adc.py`: microphone response, PDM modulator, and FPGA test vectors from generated scenes. That links the generator to the `verilog/` testbenches and to multichannel TDOA tests.
4. Waypoint trajectories and multiple drones.
