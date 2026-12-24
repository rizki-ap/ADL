# ADL drone-sound generator: physics, checks, calibration

**Version:** 1.7, 24 December 2026. Version 1.1 added periodic blade loading, rotor rpm spread and per-drone values fitted to real hovers; 1.2–1.4 time fluctuation, infrasound and high-order harmonics; **1.5 checks and fits the generator at long range and low elevation** (section 3d); **1.6 keeps the in-plane share to the low-order tones** (18 Dec); **1.7 flies any path with climb physics, adds impedance ground, turbulence, refraction, shaft-order tones, and the hardware model** (section 3e, 24 Dec).  
**Files:**

- Stages (since 14 Dec 2026, see `architecture.md`): `da_gen_drone.py` + `gen_lib/drones.toml`, `da_gen_kin.py`, `da_gen_src.py`, `da_gen_prop.py`, `da_gen_array.py`, `da_gen_env.py`, run by `da_gen_scene.py`; `da_gen_physic.py` re-exports them
- Runs: `da_gen_run.py` + `da_gen_config.toml`, or `da_gen_clean_signal.py` (stage 1) then `da_gen_add_noise.py` (stage 2)
- Fitting: `ana_gen_fit_hover.py`
- Checks: `test_gen_physics.py`, `test_gen_regression.py`, `ana_gen_vs_salford.py`, `ana_det_on_synth.py`, `ana_gen_realism.py`
- Figures: `gen_fig/`

The generator computes the sound of a multirotor from the forces its blades exert on the air as they rotate and fly. It is a hybrid of first-principles acoustics and a few empirical values per drone:

- **From first principles:** the rotor loads come from momentum theory, and the sound from the Ffowcs Williams–Hawkings (FW-H) equation. The propagation effects are Doppler, spreading, ground reflection and air absorption.
- **Fitted to real hovers:** five values per drone that no steady theory can predict:
  - the periodic loading (amplitude and decay);
  - the rotor rpm spread;
  - the turbulence;
  - the thrust coefficient.

  The flyovers are kept for checking.

## 1. Signal path

| Step | Model | Source |
|---|---|---|
| Thrust per rotor | T = W / (N cos α); α = tilt that balances body drag ½ρV²·CdA | force balance |
| Rotor speed | T = C_T ρ A (ΩR)²; C_T fitted so the hover blade-pass frequency matches the recordings | rotor similarity |
| Torque | Q = (κ T v_i + σ C_d0/8 · ρ A (ΩR)³) / Ω, v_i = √(T / 2ρA) | momentum + blade-element theory (Leishman, *Principles of Helicopter Aerodynamics*) |
| Radial distribution | 6 Gauss stations per blade, dT/dr and dD/dr ∝ r², scaled to T and Q | uniform lift coefficient |
| Blade motion | Element position = drone track + body rotation (heading, tilt) + hub offset + r(cos ψ, sin ψ, 0); ψ = ∫Ω dt; velocity by differentiation | kinematics |
| Load variation | × dynamic-pressure ratio \|v_inplane\|² / ((Ωr)² + V²): the advancing/retreating blade, and thrust ∝ Ω² when the rpm changes | quasi-steady aerodynamics |
| **Periodic loading** (v1.1) | × (1 − Σ_k a_k cos(k Δψ)), a_k = A · k^−n, k = 1…80, where Δψ is the blade azimuth relative to its arm | inflow distortion fixed to the airframe (arms, body, other rotors); A and n fitted per drone |
| Turbulence | + √q · n_b(t), band-limited random (20–600 Hz), one process per blade. A gust w′ changes the angle of attack by w′/U, so the load change scales with U·w′ | inflow turbulence; rms fitted per drone. **v1.3:** × `turb_fwd` in forward flight (linear up to 15 m/s; m300 = 4, others 1) |
| **Load drift** (v1.2) | the unsteady part (periodic + turbulent) × (1 + m·g_k(t)), g_k slow random (0.4 Hz), one per rotor | the inflow distortion and the turbulence a rotor ingests change with gusts and the controller's corrections; m (`load_mod`) fitted per drone |
| Rotor speed | Ω_k(t) = Ω₀ (1 ± trim + s_k + e_k(t)): rear rotors faster in forward flight; s_k a static difference between rotors (fitted); e_k slow random (1 %, 2 Hz) | flight-controller corrections |
| Sound | FW-H, Farassat formulation 1, compact sources (below) | Farassat, NASA/TM-2007-214853 |
| Ground | Image source: the observer mirrored in z = 0, reflection coefficient R_g (0.8 default; 1 for a ground plate) | image-source method |
| Air | ISO 9613-1 absorption, applied as a time-varying filter at the drone's current range | ISO 9613-1:1993 |
| **Microphones** (default) | the miniDSP UMA-8 from `device/mics/uma8.json`: 7 omnidirectional points (centre + 43 mm ring), lying flat at `--mic-height` (1.2 m), x axis along the flight direction unless `--array-heading`; one output channel per mic in device order. Stage 2 adds the capsule self-noise (29 dB SPL, 50–8000 Hz) unless `--floor-db` / `--mic none` | device file (shared with the detector, read directly) |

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

## 3. Fitting to real hovers (`ana_gen_fit_hover.py`)

A drone hovering 10 m above a microphone is the cleanest view of its tones. Directly below the rotors, steady loads radiate nothing. So every blade-pass harmonic m heard there comes from the azimuth-varying load of order k = m·B, and the measured tone ladder gives the a_k directly.

**Per drone (Salford hovers, centre microphone, ground plate):**

1. Measure the blade-pass frequency, the width of its peak and the tone ladder (harmonics 1–8, each above the broadband floor between tones).
2. Set C_T so that the hover rpm matches the measured blade-pass frequency.
3. Set the turbulence so that the floor between tones matches.
4. Simulate with a flat loading spectrum, take a_k from the level ratios, and fit a_k = A·k^−n.
5. Simulate again with the fit and compare.

| Drone | Hover files | BPF | C_T | A | n | rpm spread | turbulence | Ladder residual |
|---|---|---|---|---|---|---|---|---|
| mini (3p) | 3 events | 212 Hz | 0.0111 | 0.121 | 1.51 | 3.4 % | 0.022 | 1.1 dB |
| m300 (M3) | 1 | 87 Hz | 0.0108 | 0.039 | 1.19 | 6.3 % | 0.0051 | 2.3 dB |
| h520e (Yn, with payload) | 1 | 150 Hz | 0.0180 | 0.067 | 1.19 | 2.7 % | 0.0096 | 2.1 dB |

![Hover fit](gen_fig/hover_fit.png)

The ladder decays roughly as k^−1.2 to k^−1.5 for all three drones. The rotors of a hovering drone run up to 6 % apart (yaw and balance control), which splits every harmonic into a cluster of lines; the rpm spread reproduces that.

**Drones without a hover recording:** mavic borrows mini's values, and fpv uses the mean of the fitted drones. Both are marked as not fitted in the presets. Any other `DroneSpec`, such as the entries in `python/drone_catalog`, gets the same mean values by default (A 0.075, n 1.3, rpm spread 4 %, turbulence 0.012). That gives a plausible tone ladder, but nothing has been fitted for those drones.

**Turbulence:** it came out much lower than version 1.0 assumed (0.005–0.022 instead of 0.03). Version 1.0 had fitted turbulence to the flyovers, where it was making up for the missing tones.

## 3b. Time fluctuation, fitted to the same hovers (`ana_gen_fluct.py`)

A hover over the microphone has no geometry change, so every change of level over time comes from the drone or the air. The script measures, on real and generated hovers (generated ones with background at the real file's quietest level):

- `level_std_50`: std of the 32 ms frame level within 1 s, above 50 Hz;
- `slow_*`: drift of the 50 Hz–1 kHz and 1–4 kHz level at 0.25–2 Hz;
- band, tone and blade-pass-frequency fluctuation (for information).

v1.1 drifted 3–6 times too little (0.2–0.4 dB against 1.1–1.2 dB real). Four mechanisms were tried one at a time:

| Mechanism (option) | Effect on the drift |
|---|---|
| attitude wobble ±2° (`attitude_jitter`) | none: the periodic loading radiates on the axis whatever the tilt |
| position wander 0.3 m (`wander`) | none at 10 m |
| common rpm jitter 1.5 % (`rpm_jitter`, `rpm_common`) | none: 1.5 % rpm is only ~0.3 dB of loading |
| **slow drift of each rotor's unsteady loading** (`load_mod`) | **matches**, once it is slow (0.4 Hz); at 1 Hz it over-shoots the within-second fluctuation |

`--fit` picks `load_mod` per drone from a grid (real / generated, dB):

| Drone | load_mod | slow 50–1k | slow 1–4k | level_std_50 |
|---|---|---|---|---|
| mini | 0.6 | 1.32 / 1.39 | 1.41 / 1.50 | 0.68 / 0.75 |
| m300 | 0.4 | 0.99 / 1.00 | 1.36 / 1.12 | 0.60 / 0.66 |
| h520e | 0.2 | 0.47 / 0.50 | 0.39 / 0.41 | 0.40 / 0.41 |

The small 249 g drone drifts most (60 % rms of its unsteady loading), the hexacopter least. mavic borrows 0.6 from mini, fpv takes 0.4. The other three options stay in the generator (default 0) for scenes that need them, e.g. `wander` for a hovering target (it is included in the ground truth).

**Finding: the real "level fluctuation" is mostly not the drone.** In the quiet Salford recordings 60–98 % of the power is below 20 Hz (wind pressure on the ground plate). The detector's `level_std` sums all bins, so in those files it measures the wind: 5 dB in the mini hovers, 0.5 dB above 50 Hz. See section 6.

## 3c. High-order harmonics above 2 kHz, fitted to the same hovers (`ana_gen_fit_hf.py`, v1.4)

The hover fit sees blade harmonics 1–8 (up to 0.7–1.7 kHz). Above that, v1.3 extrapolated the power law as perfectly periodic tones. Real 2–4 kHz is more broadband, burstier, and (for the M300 and the Yuneec) quieter. Three per-drone settings now act only on harmonics above the 8th blade harmonic:

| Setting | Physics | Fits |
|---|---|---|
| `harm_hf_roll` | extra roll-off, dB/octave (unsteady loading weakens at high reduced frequency) | tilt: 2–4 kHz minus 50–1000 Hz level |
| `harm_hf_jitter` | azimuth wander of that part, per blade, 100 Hz band (the wake and inflow pattern wanders turbulently): harmonic k keeps exp(−k²j²/2) of its power as a tone, the rest becomes broadband around it | spectral flatness 2–4 kHz |
| `harm_hf_mod` | log-normal level bursts per blade, 10 Hz | frame-to-frame jump of the 2–4 kHz level |

Fitted one after the other on grids; real / v1.3 / v1.4:

| Drone | tilt (dB) | flatness | jump (dB) | Fitted |
|---|---|---|---|---|
| mini | -1.81 / -3.83 / -2.38 | 0.53 / 0.50 / 0.56 | 0.45 / 0.29 / 0.51 | -6 dB/oct, 0.05 rad, 0.4 Np |
| m300 | -7.51 / -3.19 / -5.20 | 0.52 / 0.37 / 0.52 | 0.41 / 0.26 / 0.39 | +3 dB/oct, 0.35 rad, 0.0 Np |
| h520e | -4.52 / -1.58 / -3.93 | 0.53 / 0.48 / 0.53 | 0.34 / 0.29 / 0.35 | +6 dB/oct, 0.35 rad, 0.4 Np |

The M300's tilt is still 2 dB too bright: the roll-off was fitted before the wander, and the sequence leaves it there. mavic borrows the mini's values; fpv and the DroneSpec default take the mean (+1 dB/oct, 0.25 rad, 0.27 Np).

## 3d. Long range and low elevation (v1.5: `ana_gen_vs_salford_track.py`, `ana_gen_vs_wsu.py`)

The detection range depends on how loud a drone is far away and low on the horizon, where the hover fits say nothing. Two real data sets cover it:

| Data | Drone(s) | Range | Elevation | Calibrated |
|---|---|---|---|---|
| **Salford flyovers, whole track** (20–30 s files, 10 m height, 15 m/s, ground-plate mic) | M300, Mini 3 Pro, FPV, H520E (14 files) | 10–150 m | 90° down to ~4° | yes (Pa) |
| **Western Sydney test_1** (GPS log, 9 of 24 mics) | DJI Air 3 | 8–130 m | 30–90° (no low angles) | no: one offset fitted on blocks < 25 m |
| **DDL Surrey** (labelled range and altitude per 0.1 s clip, 8 mics; `util_ddl_index.py`) | DJI Mini 2, Phantom 4 Pro | 8–150 m (Mini 2), 8–250 m (Phantom 4) | 69° down to 7° (30 m altitude) | no: one offset per drone fitted at 15–35 m |

Both scripts compare blade-pass harmonics (power above the local floor, same estimator on real and generated) and band levels; tones hidden in the floor are scored as "visible or not" for both, so the comparison is not biased toward loud real blocks.

**What v1.4 got wrong:**
- **Low elevation:** tones and band level faded too fast toward the horizon. Along the Salford tracks the real band level at 3–25° was 1.6 dB higher on average (FPV +4.6 dB, M300 +3.2 dB), and the real tones stayed visible more often (FPV 68 % vs 28 % of harmonics at 6–12°). Cause: limit 2, the unsteady loading acted along the rotor axis only.
- **Air 3 (WSU):** the first blade-pass tone 12 dB too strong, and 2.5–5 kHz 5–9 dB too bright (loading borrowed from the Mini).
- **Range decay itself is right:** with the hidden-tone scoring, the WSU tones are not quieter than generated out to 130 m; the propagation (spreading, ISO 9613 absorption, ground) needs no change.

**New in v1.5:**
- **`inplane`** (per drone, `Options.inplane`): an in-plane share of the unsteady blade load (inflow-angle tilt of the unsteady lift, sideways push from the arm's potential field). It radiates toward the horizon and changes almost nothing overhead, so the hover fits stay valid. At 60 m and 0.6: +2 dB at 45°, +3–4 dB at 30°, +6–8 dB at 15°.
- **`harm_lo_cut`**: low-order roll-in of the periodic loading, a_k × 1/(1 + (cut/k)²); 0 (off) for the Salford presets.
- **Preset `air3`** (DJI Air 3): C_T from its hover tone (165 Hz), harmonic shape fitted on the WSU blocks < 25 m (harm_amp 0.236, slope 1.61, lo_cut 4.5, hf_roll −1).

Fitted `inplane` (v1.5, whole unsteady load): Mini 0.1, M300 0.15, H520E 0.4, FPV 0.7 (Salford tracks); Phantom 4 Pro 0.15 (DDL, to 7°); Air 3 0.5 (WSU, only ≥ 30°, weakly constrained); Mavic and Mini 2 0.1 (borrowed from the Mini). v1.6 values below.

| Check | v1.4 | v1.5 |
|---|---|---|
| Salford tracks, band level real − generated at 3–25°, rms (mean) | 2.3 dB (+1.6) | **1.3 dB (+0.3)** |
| Salford tracks, same at 25–90° | 2.0 dB | 0.7 dB |
| WSU Air 3, 1/3 octaves 300 Hz–5 kHz where the drone is ≥ 6 dB above background | −0.2 … −8.8 dB | −0.6 … −3.5 dB |
| WSU Air 3, harmonic shape (blocks < 25 m, rms around the mean) | 4.0 dB | 3.2 dB |
| Realism classifier on Salford flyovers near their peak (`ana_gen_realism.py`, AUC; 0.5 = indistinguishable) | 0.994 | 0.998 |

**DDL check (`ana_gen_vs_ddl.py`, after v1.5):** new presets `mini2` and `phantom4` (geometry estimated, C_T from the DDL hover tones: 345 / 176 Hz; loading borrowed from `mini` / `h520e`). The generated drone hovers at each range bin; the real one flies circles and radials at 30 m.
- **Phantom 4 Pro:** the share of visible harmonics follows the real one from 69° down to 7° (250 m) once `inplane` is 0.15; the borrowed 0.4 gave twice the visible tones beyond 65 m (0.42 vs 0.20). Between 65 and 130 m the generator still shows more tones (0.32 vs 0.20), probably because it hovers while the real drone moves.
- **Mini 2:** too close to the DDL background beyond 15 m to fit anything (real tones visible in 3–24 % of cases); within that, no sign that the generator is too quiet at low elevation.
- So the in-plane share is drone-dependent, 0.1–0.4 for the Salford and DDL quadcopters and hexacopter (FPV 0.7). No data set shows the generator too quiet at low elevation any more.

**v1.6 (18 Dec):** `inplane` now applies only to the low-order periodic load, blade-pass harmonics 1–4 (`Options.inplane_kbpf`), the part the arm's potential field produces. Turbulence and the high harmonics stay axial. Near overhead this removes the v1.5 brightening (FPV: no change below 250 Hz or at 4 kHz any more, +1.4–2.3 dB at 500 Hz–2 kHz from its tones).

Refitted on the Salford tracks (band level and visible tones at 6–25°): Mini 0.2, M300 0.4, H520E 0.6, FPV 0.8. Phantom 4 Pro 0.2 (DDL: 0.15–0.3 fit). Mavic and Mini 2 0.2 (borrowed). Air 3 0.4 (no low-angle data).

| Salford tracks, band level real − generated, rms (mean) | v1.4 | v1.5 | v1.6 |
|---|---|---|---|
| 3–25° | 2.3 dB (+1.6) | 1.3 dB (+0.3) | **1.3 dB (+0.6)** |
| 25–90° | 2.0 dB | 0.7 dB | 1.0 dB |

**Realism after v1.5** (run 18 Dec): the real-vs-generated classifier separates them slightly better (AUC 0.994 → 0.998). The giveaway is the same spectral tilt as before, a little stronger:
- the real flyovers have more energy below ~400 Hz (mel band 6: real 1.21, generated 0.17; v1.4 0.40);
- the generated ones have more at 3–5 kHz (mel 34–37: generated ~0.8 higher than real; v1.4 ~0.5).

`inplane` scales the whole unsteady load, including the broadband turbulence and the high harmonics. Near the peak it adds 0.2–0.6 dB at all frequencies (FPV with 0.7: +1 dB below 250 Hz, +1.6–2.4 dB from 500 Hz to 4 kHz).

**Still open:**
- **(v1.7: largely resolved, section 3e)** **Spectral tilt near overhead** (older than v1.5): against the real flyovers at closest approach the generator lacks energy at 63–125 Hz (−11 to −24 dB for Mini, FPV, H520E; part of it is wind and background in the real files) and is off by ±5 dB at 4 kHz (Mini too loud, the others too quiet). `ana_gen_vs_salford.py`.
- **(v1.7: resolved, section 3e)** **Vertical climb and descent:** in the WSU climb at 6 m/s the real tones smear into a broad hump at 150–400 Hz (up to 20 dB above the generated level there). The rotor model ignores the climb rate and the controller's rpm activity in a climb.
- **(v1.7: mostly resolved, section 3e)** **FPV tones at range:** with `inplane` 0.7 its band level matches, but its tones are too clean (visible 96 % vs 67 % at 6–12°).
- Each fit rests on one site and one day; the DDL array height is not published (1.5 m assumed).

## 3e. Version 1.7: flight physics, propagation, shaft tones, hardware model (24 Dec)

### Flight: any path, flown with the rotor physics (`da_gen_kin.Track`)

- **Paths:** `Track` (cubic spline through way-points, or a smoothing spline through a log), `circle()`, `climb()`. Config: `flight.path = circle | climb | waypoints`. Straight `Path`s are unchanged (bit for bit).
- **Thrust vector:** mass × (acceleration + g) + body drag gives the rotor axis (attitude) and the thrust at every instant. Turns, braking and speed changes tilt the drone and load the rotors as in flight.
- **Climb and descent:** momentum theory gives the inflow (Leishman's vortex-ring fit in descent). The blade-element C_T(inflow) of a fixed-pitch rotor then gives the rotor speed, solved in closed form. `climb_gain` 0.75 is the effective share of the blade-element slope. A vortex-ring thrust loss (`vrs_*`) makes the rotors speed up in slow vertical descents; horizontal speed suppresses it.
- **Controller activity:** rotor spread and rpm jitter × (1 + `rpm_ctrl` × activity), where activity = √((|a|/g)² + (climb / hover inflow)²) + 5 × vortex-ring loss (`rpm_ctrl` 0.35).
- **Heading:** the flight direction when moving and the yaw in hover, blended with speed and low-passed (~1 s). Without this, GPS noise near hover flipped the heading and the rotors jumped (+50 dB artefacts, found and fixed).

| WSU Air 3, blade-pass frequency (blocks < 40 m), real / generated | v1.6 (straight segments) | v1.7 |
|---|---|---|
| climb 4–9 m/s | 206 / 168 Hz (climb ignored) | **206 / 208 Hz** |
| slow descent 0.75–2.5 m/s | 174 / 168 Hz | **174 / 173 Hz** |
| fast descent 2.5–9 m/s | 180 / 168 Hz | **180 / 182 Hz** |
| hover | 166.5 / 168 Hz | 166.5 / 170 Hz |

The real climb raises the blade-pass frequency by 24 %. Rotor BPFs spread ±6 % in a climb against ±4 % in hover; `rpm_ctrl` was fitted to this. `ana_gen_vs_wsu.py` now flies the GPS track itself (`--straight` = the v1.6 method).

### Propagation (`da_gen_prop.py`)

- **Impedance ground** (`ground_sigma`, kPa s/m²): Delany–Bazley impedance and the spherical-wave reflection coefficient with the ground wave, following the geometry in time. Check: the classic 1 m / 1.2 m / 100 m grass case gives −19.8 dB at 500 Hz and +5.7 dB at 63 Hz (Embleton), and rigid ground for a huge resistivity. At 30 m height and 200 m range over grass, |Q| is 0.45–0.6 at 250 Hz–1 kHz, where the constant 0.8 overstated the reflection.
- **Turbulence** (`turb_mu2`, `turb_L`, `turb_v`; Gaussian model):
  - a travel-time fluctuation per path, which de-correlates the direct and ground paths, and mic from mic, at high frequency and long range;
  - log-amplitude fading per path, saturating at Rayleigh;
  - mean energy kept (test: 0.99 / 0.98 at 500 Hz / 2 kHz);
  - coherence of two mics 0.5 m apart at 2 kHz, 155 m: 0.65 at μ² = 2·10⁻⁶;
  - its own random generator, so the scene's other draws are unchanged.
- **Refraction** (`refr_wind`, `refr_wind_dir_deg`, `refr_temp_b`; off by default): an engineering shadow-zone model for upwind or sunny-day lapse. It is an uncertainty band, not a solved field:
  - shadow boundary from the grazing ray in a log profile;
  - attenuation up to 25 dB beyond it, growing with frequency.
  - Example: 5 m/s upwind with the drone at 30 m puts the shadow at 188 m. At 300 m that costs 13 dB at 500 Hz, which matters for the 300 m question.
- **Defaults:** the `Options` library defaults stay off (constant ground 0.8, no turbulence), so existing calls reproduce. **Scene runs (`da_gen_config`) now use grass (200) and μ² = 2·10⁻⁶.**

| DDL Phantom 4 (labelled orbits), tone level real − generated, worst bin to 160 m | visible beyond 65 m, real / generated |
|---|---|
| v1.6 hover per bin: − | 0.20 / 0.29 |
| v1.7 orbit tracks, constant ground: 2.6 dB | 0.20 / 0.21 |
| v1.7 + grass + turbulence: **1.7 dB** | 0.20 / 0.18 |

The DDL Phantom flies 3.5 m/s orbits of 100 m. `ana_gen_vs_ddl.py` now flies the clip labels (`--hover` = v1.6).

### Source

- **Blade-to-blade load difference** (`blade_var`) breaks the B-fold symmetry, so shaft-order tones appear between the blade-pass harmonics. It has its own random generator.
  - Fitted on the Salford hovers: shaft tones −18…−22 dB re neighbouring BPF harmonics. M300 0.1 (gen −19.3 / −20.0 vs real −19.4 / −19.6), H520E 0.12.
  - Consumer folding props (Mini, Mavic, Mini 2, Air 3, Phantom 4) 0.035: 0.1 put WSU 80–100 Hz 9 dB too high.
  - FPV 0.03 (3 blades; Salford 250 Hz octave).
  - This fills the H520E 63 Hz octave (−23.7 → +4 dB) and the Mini 125 Hz octave.
- **High-order harmonics in forward flight** (`harm_hf_fwd`, dB at 15 m/s re hover): M300 +3, H520E +3, FPV +6, Mini −6, from the Salford flyover 2–4 kHz octaves. The 1-s peak-octave comparison varies ±3–5 dB between seeds, so these are coarse.
- **M300 `harm_hf_roll`** 3.0 → 7.5: its hover 2–4 kHz tilt was 2.3 dB too bright (now −7.5 dB, as real).

**Salford flyovers at closest approach** (`ana_gen_vs_salford.py`, v1.7 presets), generated − real, dB:

| Drone | 63 | 125 | 250 | 500 | 1k | 2k | 4k |
|---|---|---|---|---|---|---|---|
| M300 | −4.8 | +3.2 | −0.1 | +2.5 | +2.1 | −2.5 | −5.1 |
| Mini 3 Pro | −19.9* | −5.1 | −2.7 | +2.4 | +2.2 | +0.3 | −0.4 |
| FPV | −20.7* | −6.1 | +3.7 | +5.2 | +0.8 | −3.9 | −3.0 |
| H520E | +4.0 | +0.3 | −0.7 | +2.8 | +3.1 | +0.1 | −3.3 |

\* real level within 3 dB of the background (wind). **rms over 125 Hz–2 kHz: 3.0 dB (v1.6: 4.5 dB).**

**Salford tracks** (`ana_gen_vs_salford_track.py`): band level real − generated rms 1.3 dB (mean +0.6) at 3–25° and 1.0 dB at 25–90°, unchanged from v1.6. **FPV tones at range:** visible at 6–12° 0.67 real / 0.75 generated (v1.6: 0.96). At 3–6° the generated tones are still too visible for M300 and H520E (0.48–0.49 vs 0.18–0.19) and FPV (0.84 vs 0.58). This run has no turbulence; scene runs have it on.

### What the 63–125 Hz gap near overhead was

Background subtraction on the Salford files (peak second against the quietest second):
- Mini and FPV 63 Hz: the real level is within 3 dB of the background, so it is wind, not drone.
- Mini 125 Hz is only 8 dB above background.
- Below 90 Hz the real flyovers are broadband (peak/median < 3 dB) and rise toward 30 Hz: wind and rotor downwash on the ground-plate mic.
- The tonal part (shaft orders) is now modelled. The broadband downwash pseudo-noise near overhead is not; it is irrelevant beyond ~30 m.

### Hardware model (`da_hw_mic.py`, `da_hw_adc.py`, `da_hw_run.py`)

- **Capsule** (from the device file): sensitivity, ±tolerance per capsule, low-frequency roll-off, self-noise (A-weighted level checked: 25.1 dBA for a 25 dBA capsule), clipping at full scale.
- **Converter `fast`:** the FPGA CIC4/48 + 48-tap FIR response, computed from `verilog/rom/adl_fir.hex` (−0.17 dB at 3.5 kHz, −0.22 dB at 4 kHz, as in `adl_fpga.md`). Word length from the device file: 24 bit for the UMA-8, 16 bit for the FPGA.
- **Converter `bitexact`:** through `verilog/model/adl_model.py`. The level agrees with `fast` within 0.01 dB.
- `_pa.wav` → counts WAV + `_hw.json`. Reads no generator JSON (`test_separation.py` passes).
- **Finding:** IM69D130 self-noise is −105 dBFS, below the FPGA's s16 rounding floor (−101 dBFS rms). The 16-bit path is quantisation-limited by ~4 dB in quiet backgrounds. Shifting the FIR output 2 bits less (+12 dB; drones never approach the 130 dB AOP) or a 24-bit path would fix it.

**Still open after v1.7:**
- WSU tones at 50–80 m are too visible (generated 0.44–0.53 vs real 0.22), while at 80–140 m they are too faint (0.11–0.14 vs 0.23).
- Turbulence μ² and ground σ are one value for every site.
- Downwash pseudo-noise near overhead is not modelled.
- Refraction is a band, not a solved field.
- The realism test has to be rerun (`ana_gen_realism.py`).

## 4. Independent check: real flyovers (`ana_gen_vs_salford.py`)

The Salford flyovers were recreated: same drone, 10 m height, 15 m/s, ground-plate microphone. Nothing in version 1.1 was fitted to these flyovers.

**Octave bands at the closest approach, generated minus real (dB):**

| Drone | 63 | 125 | 250 | 500 | 1k | 2k | 4k | Total 100–4000 Hz, real / generated |
|---|---|---|---|---|---|---|---|---|
| M300 | −7.7 | −2.4 | −3.6 | −5.4 | −4.2 | −5.4 | −7.4 | 70.7 / 66.1 dB SPL |
| Mini 3 Pro | −22.5 | −10.9 | −5.0 | +0.1 | +0.3 | −0.4 | −2.5 | 54.6 / 51.0 dB SPL |
| FPV (not fitted) | −22.7 | −11.2 | +2.6 | +3.2 | +3.6 | −2.4 | −2.1 | 59.3 / 59.1 dB SPL |
| H520E | −23.2 | +3.0 | −0.5 | +1.3 | +3.3 | +2.2 | +0.6 | 61.4 / 63.6 dB SPL |

**The rms difference over 125 Hz–2 kHz is 4.6 dB.** Version 1.0 reached 6.8 dB, and its loading had been fitted to these same flyovers.

- **63–125 Hz:** the real flyovers are louder. That is mostly wind on the microphones (their strongest component is often at 40–50 Hz), not drone sound.

![Octave bands](gen_fig/salford_octaves.png)
![Spectrograms](gen_fig/salford_spectrograms.png)

**The spectrograms:**

- **Generated Mini:** it now shows a wavy harmonic ladder.
- **Real Mini:** its tones are steadier and stronger far from the closest approach.
- **Why:** in the generator the periodic loading is mostly axial thrust. Its sound radiates downward and weakens at shallow angles, so the tones fade when the drone is far away. Real drones keep their tones at low elevation, which points to in-plane forces and motor tones (section 7).

## 5. Does the detector hear generated drones? (`ana_det_on_synth.py`)

Each preset flew past one microphone at 30 m height and 10 m/s, with horizontal miss distances of 0–200 m.

- **Clean version:** no background at all.
- **Noisy version:** a 45 dB SPL background (pink + wind + a 25 dB microphone floor). This noise is synthetic, so the detector has never seen it.

The detector read only the WAV. The result is the share of windows within ±2 s of the closest approach that were flagged as drone.

**Noisy, version 1.1:**

| Closest distance | 29 m | 38 m | 58 m | 104 m | 202 m |
|---|---|---|---|---|---|
| mini | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| mavic | **1.00** (+1.6 dB) | 0.00 (−2.8) | 0.00 | 0.00 | 0.00 |
| fpv | **0.57** (+1.5 dB) | 0.29 (−2.3) | 0.00 | 0.00 | 0.00 |
| h520e | **0.71** (+2.8 dB) | 0.00 (−1.4) | 0.00 | 0.00 | 0.00 |
| m300 | **0.71** (+7.8 dB) | **0.86** (+3.2) | **1.00** (+1.8) | 0.00 (−3.4) | 0.00 |

**Generated drones at 0 dB SNR or above are now detected 81 % of the time on average, against 9 % for version 1.0.** For comparison, real Salford drones mixed into real noise were detected 46 % of the time at 0 dB (`validation_report.md`, section 4.4).

The exception is the mini: it is still not detected once noise is added, and only partly without noise.

![Detector vs distance](gen_fig/det_vs_distance.png)

## 6. Can a classifier tell generated from real? (`ana_gen_realism.py`)

For every Salford flyover file (42 files at microphones M1, M5 and M9), the generator makes the same scene. A random forest then learns real vs generated from the detector's 116 window features. It uses only windows within 6 dB of the loudest, where the drone dominates, with grouped 5-fold cross-validation. `--cache` keeps the simulated drones, so a change of background re-runs in a minute instead of 25.

**Background of the generated twin (`--bg`).** The classifier must judge the drone, not the background, so the background is matched as closely as possible:

| `--bg` | Above 50 Hz | Below 50 Hz |
|---|---|---|
| `v1` (up to v1.2) | pink + wind at the real quietest second's 50–4000 Hz power | whatever pink + wind gives (≈ 6 dB below the 50–4000 Hz band, steady) |
| `infra` | same, high-passed at 50 Hz | fitted wind-pressure infrasound at the real file's 1–50 Hz power |
| **`match`** (default) | Gaussian noise with the real quietest second's spectrum (1/6-octave smoothed) | fitted infrasound at the real file's 1–50 Hz power |

Results (features: real mean → generated mean):

| Generator / background | AUC (0.5 = indistinguishable) | Features that give it away |
|---|---|---|
| v1.0 / v1 | 1.000 | level fluctuation within 1 s (real 4.1 dB, generated 1.7 dB), MFCC 2–3, fluctuation of the 3–4 kHz bands |
| v1.1 / v1 | 1.000 | mel10, level fluctuation (4.1 → 1.9 dB), MFCC 9 and 11 |
| v1.2 / v1 | 1.000 | mel10 (1.17 → −0.31), level fluctuation (4.07 → 2.00 dB), harmonicity (9.3 → 13.1 dB), MFCC 9–11 |
| v1.2 / infra | 0.999 | mel10, mel09, high-band fluctuation; **level fluctuation and harmonicity gone** |
| v1.2 / match | 0.997 | mel10 (1.17 → −0.02), mel21, MFCC 9–11 |
| v1.3 / match | 0.988 | **3–4 kHz band fluctuation (mel35–39 std 0.40 → 0.30)**, spectral tilt (centroid 359 → 462 Hz, MFCC 3, mel00, mel35), mel06 |
| **v1.4 / match** | **0.994** | spectral tilt (MFCC 3: 12.3 → 4.8, centroid 359 → 458 Hz, mel35/36 too bright by ~0.6 dB, mel00 and mel06 too weak by ~1 dB); **the 3–4 kHz fluctuation is gone from the top features** (mel25_std remains, 0.39 → 0.32) |

(mel10 is 473–583 Hz; earlier versions of this file called it 300–400 Hz, which was wrong.)

**What v1.3 fixed:**

- **Infrasound** (`da_gen_add_noise.py --infra-db`, below): the real `level_std` was wind on the ground plate, not the drone. With it matched, level fluctuation and harmonicity drop out of the top features.
- **FPV blade-pass frequency:** the real Fp flyovers have their tones at ~525 Hz (516, 1032, 1548 Hz overhead), the unfitted preset at ~712 Hz. That put the FPV's fundamental in the wrong mel band and was the main source of the mel10 give-away. `ct` 0.014 → 0.0258.
- **M300 tones in forward flight:** too clean (harmonicity 15 dB, real 9.5) while its spectrum matched to ±0.2 dB. Faster rpm jitter and more turbulence both help; `turb_fwd` = 4 (turbulence at 15 m/s is 4× the hover value: wake and body-wake ingestion) brings it to ~10.5 dB and also improves the low bands. Fitted on one file (ev2, M5); checked on M1. The Yuneec does not need it (more turbulence made its spectrum worse).

**v1.4:** the high-band flicker give-away is gone, but the AUC did not improve (0.988 → 0.994; with 42 files the difference is within the cross-validation noise). The classifier now relies on the spectral tilt alone.

**Still separable (AUC 0.988, v1.3):**

- **Fast fluctuation of the 3–4 kHz bands:** real frame-to-frame std 0.40, generated 0.30. The generated high frequencies come mainly from steady high-order loading harmonics; real ones are more broadband and intermittent.
- **Spectral tilt:** real flyovers have relatively more below 350 Hz and less at 2–4 kHz (Yuneec: +1.5 to +3 dB low, −1 dB high; mini: about half that). The low-order forward-flight harmonics are stronger in reality: in-plane loading is not modelled (limit 2).

### Infrasound layer (`da_gen_add_noise.py --infra-db`)

Turbulent wind pressure on the microphone / ground plate. Spectrum (1 + (f/2 Hz)²)^−1.25, cut steeply above 40 Hz; slow log-normal gusts (0.5 Np at 0.1 Hz); independent per microphone unless `--infra-coherence`. Fitted to the breezy Salford flyovers (3p, Fp, Yn at M5):

| Statistic (after the detector's DC blocker) | Real | Layer |
|---|---|---|
| 20–50 Hz power re 1–20 Hz | −9 … −13 dB | −11.5 dB |
| slope 2–20 Hz | −10 … −14 dB/decade | −14 dB/decade |
| std of the <20 Hz frame level | 4.6–5.4 dB | 4.8 dB |
| slow envelope std | 5.2–5.8 dB | 5.7 dB |

`--infra-db` sets its 1–50 Hz power relative to the 50–4000 Hz noise, so it does not change the SNR: +11…+16 dB on breezy days, −15…−21 dB on calm ones (Salford M3 days). It sits below the detector band, but the detector's `level` feature sums all bins, so it changes `level_std` (see the detector note in section 7).

## 7. Limits

1. **Fitted values:** six per drone, fitted on 1–3 hovers on one day at one site; fpv's `ct` and m300's `turb_fwd` from one flyover set each. Other propellers, payloads or wind will differ. Mavic and the fpv loading are not fitted.
2. **In-plane loading is one number per drone** (`inplane`, v1.5, section 3d): it is fitted on band levels along the Salford tracks, not derived from the blade aerodynamics. Before v1.5 the unsteady loading was axial only and the tones faded too fast toward the horizon.
3. **No motor tones:** no electromagnetic tones and no motor or gearbox noise. Shaft-order tones from blade differences are modelled since v1.7 (`blade_var`).
4. **Time fluctuation is fitted on hovers only** (`load_mod`, 1–3 recordings per drone, no-wind day). Atmospheric scintillation is modelled since v1.7 (`turb_mu2`), with one generic strength.
5. **Quadrupole noise is neglected,** which is fine at tip Mach numbers of 0.14–0.27.
6. **Simplified propagation:** flat ground (impedance ground since v1.7); refraction only as an engineering shadow-zone band (v1.7); turbulence as a Gaussian model with one strength (v1.7).
7. **Flight paths:** any path since v1.7 (`Track`). Along a Track the blade-load distribution uses the mean forward speed; thrust, torque, axis and rotor speed follow the flight.
8. **Detector note (not a generator limit):** the detector's `level` feature sums every FFT bin, so wind infrasound below 20 Hz drives its `level_std` in real outdoor recordings. Computing the level over 50–4000 Hz (as the other features do) would make the detector more robust to wind. That change touches the Verilog feature engine too.

## 8. Next steps (in order of the realism test)

1. ~~Temporal fluctuation~~ (v1.2: `load_mod`). Still open: scintillation over long paths; check against longer-range recordings (DDL, Western Sydney).
2. ~~Background infrasound~~ (v1.3: `--infra-db`, matched background in the realism test).
3. ~~Tone width and the 470–580 Hz band~~ (v1.3: fpv `ct`, m300 `turb_fwd`).
4. ~~High-frequency fluctuation~~ (v1.4: `harm_hf_*`). **Forward-flight tilt** remains the main give-away: real flyovers have ~1 dB more at 50–110 Hz and 300–400 Hz and ~0.6 dB less at 3 kHz than the hover-fitted model. Candidates: in-plane loading (item 5), blade-to-blade mismatch (shaft-rate tones; not clearly visible in the hovers), forward-flight harmonic slope.
5. ~~In-plane periodic loading~~ (v1.5: `inplane`, fitted on the Salford tracks down to 4°). Still open: motor tones; climb and descent (WSU); FPV tones too clean at range.
6. **Repeat the scoreboard:** realism AUC, Pd vs SNR on generated drones, and octave levels. Only then use generated audio in training, with a held-out real test set.
7. ~~Stage 3, hardware model~~ (v1.7: `da_hw_mic.py`, `da_hw_adc.py`, `da_hw_run.py`).
8. ~~Climb and descent, scintillation, ground impedance, refraction, shaft tones~~ (v1.7, section 3e). Next: rerun the realism test; WSU tone visibility at 50–140 m.
