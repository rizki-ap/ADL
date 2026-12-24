# Array design for long-range detection (target 300 m)

A summary of the range, microphone and geometry discussion (December 2026). Section 1 numbers are estimates from the calibrated Salford recordings and ISO 9613-1 absorption; section 1b checks them with the generator and the detector. Treat them as ±5–10 dB: weather, wind direction and drone directivity are not modelled. Nothing has been measured beyond 28 m yet.

## 1. Is 300 m achievable?

Drone-to-background SNR at 300 m, 63 Hz–4 kHz:

| Drone | Rural 35 dBA | Suburban 45 dBA | Urban 55 dBA |
|---|---|---|---|
| Mini 3 (249 g) | −24 dB | −34 dB | −44 dB |
| Yuneec H520E (2 kg) | −12 dB | −22 dB | −32 dB |
| Matrice 300 (6.3 kg) | −8 dB | −18 dB | −28 dB |

The current detector needs about 0 dB (Pd 0.46 at 0 dB). That gives a range today of roughly:
- Matrice 300: ~100 m rural;
- Yuneec: ~90 m rural;
- Mini: ~25 m rural.

What closes the gap:

| Improvement | Typical gain |
|---|---|
| Narrowband detection: track the blade-pass harmonics over several seconds | 10–15 dB |
| Larger array: 16–64 mics over 0.5–2 m, beamforming | 10–18 dB |
| Quiet site, windscreens, sheltered mounting | 5–10 dB |
| Better microphones (lower self-noise) | 0–3 dB by day, up to ~6 dB on quiet nights |

Realistic targets:

| Drone class | Range goal |
|---|---|
| 2 kg and up | **300 m rural**: narrowband detection; add a larger array for suburban sites |
| 250 g | **100–150 m**: 300 m is not realistic even with every improvement |

## 1b. Checked on generated scenes (`python/ana_det_range.py`, generator v1.5, 17 Dec 2026)

Each drone hovers at 0–200 m horizontal distance and 30, 60 or 120 m height; one mic at 1.2 m (the detector's centre mic); synthetic background (pink + wind + calm infrasound, scaled to the A-weighted level, plus the UMA-8 capsule floor); the current detector reads only the WAV. Figure and every scene: `python/gen_fig/det_range.png` / `.json`. The sweep stops at 200 m for now.

The generator was checked against real drones at long range and low elevation first (`python/generator.md` §3d): along the whole Salford flyovers (10–150 m, down to 4°) its band level is now within 1.3 dB rms of the real ones (v1.4: 2.3 dB, too quiet near the horizon). v1.5 made the drones at 200 m 2–9 dB louder at low elevation (FPV +9 dB, H520E +7 dB, M300 +3 dB at 30 m height).

**What the detector needs:** about **+1 dB band SNR** (50–4000 Hz) for half of the 1 s windows; nothing is detected below −6 dB. No false alarms on the backgrounds alone.

**Detection range today** (slant range, half of the windows detected; best of the three heights):

| Drone | Rural 35 dBA | Suburban 45 dBA | Urban 55 dBA |
|---|---|---|---|
| Mini (249 g) | < 30 m | < 30 m | < 30 m |
| Mavic (0.9 kg) | ~65 m | < 30 m | < 30 m |
| FPV (0.8 kg) | < 30 m (erratic) | ~40 m | < 30 m |
| H520E (2 kg) | ~65 m | ~30 m | < 30 m |
| Matrice 300 (6.3 kg) | **~105 m** | ~40 m | < 30 m |

**Gap at 200 and 300 m** (band SNR at that horizontal distance, all heights, rural 35 dBA, against the +1 dB needed; `gen_fig/det_range_300.*`):

| Drone | 200 m | 250 m | 300 m | Gap at 200 m | Gap at 300 m |
|---|---|---|---|---|---|
| Mini | −27…−25 dB | −29…−28 dB | −32…−31 dB | ~27 dB | ~33 dB |
| Mavic | −19…−15 dB | −20…−18 dB | −21…−20 dB | ~18 dB | ~22 dB |
| FPV | −14…−10 dB | −17…−13 dB | −18 dB | ~13 dB | ~19 dB |
| H520E | −15…−14 dB | −17…−16 dB | −19…−18 dB | ~15 dB | ~19 dB |
| Matrice 300 | −9…−6 dB | −10…−7 dB | −11…−8 dB | **~9 dB** | **~11 dB** |

Suburban (45 dBA) adds 10 dB to every gap, urban (55 dBA) 20 dB. Rerun with generator v1.6 (18 Dec, in-plane share on the low-order tones only): all values within 1 dB (Matrice 300 at 200 m −8…−5 dB).

**With the combined detector** (24 Dec, `python/narrowband.md`; first minute learned; half of the decisions hit), rural 35 dBA: Matrice 300 **191 m**, H520E and FPV 161 m, Mavic 155 m, Mini 59 m. Suburban 45 dBA: Matrice 300 and FPV 119 m, Mavic 64 m, H520E 59 m. The detector closed ~10 dB of the gaps above. 200 m rural is just reached for the Matrice 300 class; 300 m and the smaller drones need the array gain (beamformed detection).

**With beamformed detection** (24 Dec, `python/narrowband.md`, `da_det_beam.py`): array gain toward the drone measured at **8.6 dB (16-mic ring), 8.1 dB (two-tier), 2.2 dB (UMA-8)**. Rural 35 dBA: the M300 is detected to 200 m on the 16-mic beams (one mic: ~150 m), 250 m half the time on the two-tier array; the Mavic to 200 m half the time. 300 m was not reached in this first test (6 s scenes, one seed).

**How far the generator is checked:** calibrated to 150 m (Salford, down to 4°), relative to 250 m (DDL Phantom 4 Pro, down to 7°). 300 m is an extrapolation of the same propagation (spreading, ISO 9613-1 absorption, a frequency-independent ground reflection 0.8). These were not modelled at the time of this table; generator v1.7 (24 Dec, `python/generator.md` 3e) adds all three. The impedance grass ground and turbulence are on by default in scene runs. Refraction is an option: for example, 5 m/s upwind puts a drone at 30 m into the shadow beyond ~190 m and costs ~13 dB at 500 Hz at 300 m. Read the 300 m column as the still-air case, ±5 dB from the drone alone, before the background uncertainty below.

What this means:
- **Matrice 300 class:** ~9 dB short at 200 m and ~11 dB at 300 m (rural, still air); narrowband detection alone (10–15 dB) should close 200 m, and 300 m with a little array gain.
- **2 kg class and FPV:** 13–15 dB short at 200 m and ~19 dB at 300 m rural: narrowband detection plus the 16-mic array (+12 dB).
- **Mavic / Mini:** 18–27 dB short at 200 m (22–33 dB at 300 m): 200 m needs every improvement for the Mavic; the Mini is out of reach at both.
- The detection range barely moved with v1.5: the detector needs +1 dB, and the extra low-angle level matters most where the SNR is still well below that. It will matter once the detector gains 10 dB or more.
- **Background spectrum:** pink noise scaled to an A-weighted level carries a lot of energy below 200 Hz, where the band SNR is decided. Real background recordings from the deployment site (to-do-edes) will settle it; treat the tables as ±5–10 dB until then.
- **Near the threshold the detector is erratic:** within ±5 dB of 0 dB the hit rate jumps between 0 and 1 from one scene to the next. The random forest reacts to spectral shape (ground notches, absorption), not only to level.

## 2. Microphone parameters, by effect on range

1. **Self-noise (SNR; EIN = 94 − SNR).**
   - It matters only when the background is quieter than the mic: rural sites, night, 1–4 kHz.
   - Target: 25 dB(A) or less, i.e. SNR of 69 dB(A) or more.
2. **Low-frequency response (LFRO).**
   - The blade-pass tones (60–400 Hz) carry the most energy, and the air barely absorbs them (0.1–0.3 dB over 300 m, against 6.5 dB at 4 kHz).
   - Target: flat down to 50 Hz or lower. Filter below 50 Hz against wind.
3. **Wind resistance.**
   - Wind on the mic port is often the loudest noise below 500 Hz outdoors.
   - A foam or fur windscreen gains 10–20 dB in a breeze.
   - IP57 sealing does not reduce wind noise.
4. **Phase and sensitivity matching** (±1 dB, ±2° at 1 kHz). Needed for array gain and clean directions.
5. **Directivity.**
   - Shotgun or parabolic mics give gain over a narrow cone only.
   - For whole-sky coverage, use omni mics in an array.
   - Directional mics need pattern weighting in the locator (see `mics/uavirbase.json`).
6. **Little effect on range:**
   - acoustic overload point (AOP);
   - response above 8 kHz;
   - more than 24 bit or 16–48 kHz.

## 3. Microphone options

| Microphone | Output | SNR (self-noise) | LFRO | AOP | Use |
|---|---|---|---|---|---|
| **Infineon IM73D122** | PDM | 73 dB(A) (~21 dB(A)) | 20 Hz | 122 dB SPL | **First choice**: quietest PDM mic, IP57, ±1 dB, −26 dBFS. Lead times can be long (one distributor listed 39 weeks) |
| **Infineon IM72D128** | PDM | 72 dB(A) (~22 dB(A)) | 20 Hz | 126/128 dB SPL | **Alternative**: almost as quiet, IP57, −36 dBFS |
| Infineon IM72D128V | PDM | 71.5 dB(A) | 11 Hz | — | Low-power version (430 µA), for battery nodes |
| Infineon IM69D130 | PDM | 69 dB(A) (~25 dB(A)) | 28 Hz | 130 dB SPL | **Prototype**: cheap, many breakout boards, phase ±2° |
| Infineon IM73A135 | Analog differential | 73 dB(A) | 20 Hz | 135 dB SPL | Needs an ADC per mic; same noise as the IM73D122, so no gain for the PDM front end |
| Knowles SPH1668LM4H-1 (UMA-8) | PDM | 65.5 dB(A) (28.5 dB(A)) | not stated | 122 dB SPL | Reference: the current target sensor |
| Primo EM272 (electret) | Analog | 80 dB (~14 dB(A)) | 60 Hz (lower end of stated range) | — | Quietest, but needs a preamp and ADC per mic, ±3 dB sensitivity (calibrate), about USD 10–17 each |

Notes for the DE10-Nano PDM front end (`verilog/`):
- **PDM clock about 3 MHz:** the SNR depends on it (IM72D128: 67 dB(A) at 768 kHz, 72 dB(A) at 3.072 MHz). The CIC ÷48 / FIR ÷4 chain to 16 kHz already implies 3.072 MHz.
- **Two mics per data line** (left on one clock edge, right on the other): 16 mics = 8 data pins + 1 clock.
- **Effect at 300 m** (Matrice 300, rural 35 dBA): changing from the UMA-8 capsule to IM73-class changes broadband SNR by ~0 dB. At a 25 dBA night it gains +1.3 dB, and a few dB at 2–4 kHz.

## 4. Geometry

A drone at 300 m flying at 120 m or lower is only 0–25° above the horizon. Flat arrays measure elevation poorly there and cannot tell up from down, so the main design must be 3-D.

| Property | Effect | Rule of thumb |
|---|---|---|
| Aperture D | Resolution; array gain at low frequency | Beam width ≈ λ/D. At 1 kHz: D = 1 m gives ~20°, D = 2 m ~10°. 86 mm (UMA-8) gives almost nothing below 1 kHz |
| Number of mics N | Gain against uncorrelated noise | ≈ 10·log₁₀ N: 7 → 8.5 dB, 16 → 12 dB, 64 → 18 dB |
| Spacing d | False directions (grating lobes) | Aliasing above c/(2d): 4.3 cm → 4 kHz, 10 cm → 1.7 kHz. Irregular spacing turns sharp false peaks into a low background |
| Vertical extent | Elevation near the horizon | About 0.5 m or more of height difference |
| Separate nodes | Range (position) | Two or more arrays 20–100 m apart, time-synchronised (GPS pulse or impulse) |

| Option | Strength | Weakness |
|---|---|---|
| Uniform circular ring | Equal azimuth performance everywhere, simple | Flat (weak elevation near the horizon); even spacing gives sharp false peaks |
| Spiral / irregular rings (acoustic cameras) | Low false peaks over a wide band | Flat unless height is added |
| **3-D: two tiers, tetrahedron, ring + mast** | Real elevation at low angles | More mechanics. Used by Western Sydney (legs + ring) and UaVirBASE (two rings 0.9 m apart; our locator: 7.7° median error) |
| Distributed nodes | Range by triangulation, long baseline | Synchronisation, more units |

## 5. Recommended design: 16 PDM mics, two tiers

```
            upper tier (4): centre + 3 on r = 0.3 m, ~0.6 m above the ring
                  o
               o  o  o
      ------------------------
   lower tier (12): ring r ~ 0.75 m, irregular angles (not every 30 deg), ~1 m above ground
```

- **Aperture and resolution:** about 1.5 m, giving roughly 12–15° beams at 1 kHz.
- **Array gain:** about 12 dB in theory; **8.1 dB measured** on generated scenes in diffuse background (the 16-mic flat ring: 8.6 dB). The low tones sit where the background is partly coherent across the aperture.
- **Elevation:** real elevation from the 0.6 m height difference.
- **Aliasing:** none up to about 1.5 kHz between neighbouring ring mics; irregular spacing above that.
- **FPGA:** 16 mics = 8 PDM data lines.
- **Range (later):** a second identical node 30–50 m away.

Practical rules:
- Put a windscreen on every mic.
- Keep the lowest mics about 1 m or more above ground, or flush on a large plate.
- Measure mic positions to about 1 cm: 1 cm is 29 µs of timing.
- Write the geometry into a device file (`mics/<name>.json`); the locator, the generator and the tests read it from there.

## 6. Path

1. **Simulate first.** Write device files for:
   - the UMA-8;
   - a 16-mic flat ring;
   - a 16-mic spiral;
   - the two-tier design.

   Then run generated drones at 50–500 m and low elevations through the detector and locator (`ana_loc_on_synth.py`), and choose the geometry from the results. The single-mic detector baseline is done (section 1b).
2. **Narrowband detector:** the biggest gain, with no hardware cost.
3. **Prototype:** 16 × IM69D130 breakout boards in the chosen geometry, DE10-Nano capture.
4. **Final:** 16 × IM73D122 (or IM72D128) on custom PCB arms, with windscreens.
5. **Electret route (EM272):** only if self-noise turns out to be the limit at very quiet sites. It needs an analog front end and a multichannel ADC.

## Sources

- Infineon datasheets and product pages: IM73D122, IM72D128 / IM72D128V, IM69D130, IM73A135.
- Knowles SPH1668LM4H-1 datasheet; miniDSP UMA-8 datasheet.
- Primo EM272 datasheet and distributor listing.
- Salford DroneNoise database (calibrated levels); ISO 9613-1 (air absorption).
- ADL results: `dataset/uavirbase/readme.md`, `python/readme.md` (locator).
