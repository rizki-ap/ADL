# Narrowband detector (updated 24 Dec 2026)

**Goal:** close the 9–15 dB gap at 200 m (`device/array_design.md` §1b) without new hardware. The 1 s random forest (`da_det_detect.py`) needs about +1 dB band SNR; a drone's blade-pass harmonics stay in narrow bins for seconds and can be found far below that.

## Stage 1: harmonic tracker (`da_det_narrowband.py`)

1. Frames of 0.256 s (3.9 Hz bins), hop 0.128 s; power spectrum.
2. Whitening: divide by the running median over ±100 Hz, so noise has mean 1; excess = min(W, 20) − 1.
3. For every candidate BPF (90–700 Hz, 0.25 % steps), sum the excess within ±1.5 % of the first 8 harmonics, normalise by √bins, then standardise across the candidates of the frame. This measures harmonicity, not peakiness.
4. Average in 0.5 s steps and cap each step at 6. A short loud tonal event (horn, bell) cannot outscore a weak drone that is there all the time.
5. Track the BPF over the last 5 s by dynamic programming. It may drift by up to 1 %/s, which covers Doppler at long range and slow rpm changes. The score is the sum along the best track divided by √steps.

All of it is FFT, median, add, max: suitable for the FPGA (architecture.md).

**Results so far:**
- **Generated drones in synthetic background** (tuning, `gen_fig/det_range` scenes at 100–200 m): half of the decisions are detected at a band SNR of **−10 to −18 dB** (mean −14 dB), with no false alarm on 2 minutes of synthetic background. The random forest needs +1 dB, so this is ~15 dB of gain.
- **Real drones (DDL, `ana_det_ddl.py`, `gen_fig/ddl_detect.*`):** the Phantom 4 Pro (rural site) is tracked on its blade-pass frequency in 99 % of decisions at 130–160 m, 61 % at 160–210 m and 41 % at 210–260 m. The random forest detects it in 14 %, 5 % and 13 % there. Below 130 m the drone orbits, its BPF rises to ~192 Hz, and the "on BPF" share (±6 % around 176 Hz) undercounts. The rest of the far tracks sit on a ~100 Hz line, probably mains hum at the site. The Mini 2 (suburban site) has no stable tone to follow.

## Stage 2: is the track a drone? (`da_det_nb_train.py`, trained 17 Dec)

Real drone-free audio is full of harmonic sounds. In the DADS no-drone and ESC-50 clips the stage-1 score is as high as a drone's at −2 dB in about a quarter of the decisions: vacuum cleaners, washing machines, engines, alarms, helicopters, insects, mains hum. Stage 2 decides from the track's features.

- **Features:** score, f0, rpm jitter and drift, persistence, harmonic profile, odd/even balance, line splitting from several rotors, subharmonic, distance of f0 to a mains-hum line (50/60 Hz multiples), and the gain of a fast tracker (4× drift, for close flyovers).
- **Classifier:** gradient-boosted trees, class-balanced. A random forest and extra trees did no better.
- **Training data:** real audio only, five folds grouped by recording.
  - Drone: Salford, DADS, UaVirBASE (Mavic 3), each also mixed into synthetic and real drone-free backgrounds at −16…+10 dB.
  - Drone at range, as recorded: DDL (Phantom 4 Pro rural, Mini 2 suburban; fold = session) and the Western Sydney Air 3 flight.
  - No drone: DADS no-drone (914 decisions), ESC-50 (2000 clips), synthetic backgrounds.
- **Label cleaning:** on-site drone decisions whose track sits on a mains-hum line (383 of them, mostly DDL beyond 200 m at ~100 Hz) are the hum, not the drone, so they are left out.

**Out-of-fold results** (threshold: 1 % false alarms per decision on DADS no-drone + ESC-50; real DDL drones by range, compared with the random forest on the same recordings, `gen_fig/ddl_detect.*`):

| DDL, real drones | 0–130 m | 130–160 m | 160–210 m | 210–260 m |
|---|---|---|---|---|
| Phantom 4 Pro, narrowband stage 1 + 2 | 95–99 % | **69 %** | **28 %** | 0 % |
| Phantom 4 Pro, random forest | 71–100 % | 14 % | 5 % | 13 % |
| Mini 2 (suburban), narrowband | 86 % (< 30 m), 7 % (60–130 m) | 0 % | – | – |

**The false-alarm set decides most of it.**
- ESC-50 gives no false alarms at this threshold. The DADS no-drone clips give 3.3 %, and they set the threshold. Their highest-scoring clips hold steady harmonic lines at 100–350 Hz (motors, generators, possibly drones mislabelled).
- With the threshold set on ESC-50 alone (1 %), the Phantom 4 Pro is detected in 87 / 54 / 26 % of decisions at 130–160 / 160–210 / 210–260 m, and the Mini 2 at 60–130 m in 31 %. But DADS no-drone then gives 18 % false alarms.
- The false-alarm rate that matters is the one at the deployment site. Background recordings from there will set the threshold.

**Weak points:**
- Drones mixed into the synthetic background at low SNR are rarely accepted (2 % at −8 dB, 50 % at +10 dB). The classifier has learned that a clean pink-noise background with a weak tone series is not convincing evidence. Real recordings at range do much better.
- The Mini 2 in suburban Guildford has no stable tone above the background beyond ~30 m.

## Site learning: the first minute is the background (`da_det_adapt.py`, 17 Dec)

Every deployment site has a different background: generators, air conditioners, mains hum, insects, traffic. No fixed threshold or training set can know it in advance. So the detector assumes the **first minute after start-up holds no drone** and learns from it:
- **A background map:** mean and spread of the narrowband statistic for every candidate BPF. Steady machines and hum show up as candidates with a high mean. Every later step is standardised against the map, so a steady tone source cancels out, while a drone (new f0, or much stronger, with rpm jitter and Doppler drift) stands out.
- **A site threshold:** the highest score in the learning minute + 1.5, never below 6.5 (the clean-background threshold).
- **Slow adaptation afterwards:** time constant 10 min, and only while the detector is clearly quiet (score below half the threshold), so a slowly approaching drone is not learned as background. An operator button or scheduled restart re-learns.
- **Risk:** a drone already present in the learning minute is learned at its f0. It comes back once it moves (Doppler, rpm) or comes closer. The learned background lines are reported at start-up so the operator can check.

**Tests (`ana_det_adapt.py`, `gen_fig/adapt.json`):**

| Western Sydney flight (real; first 60 s before take-off learned) | Site-adaptive | Fixed threshold |
|---|---|---|
| False alarms, drone-free seconds after learning | **3 %** | 100 % |
| Detected at 0–25 / 25–50 / 50–80 / 80–140 m | 98 / 100 / 69 / 1 % | (alarms all the time) |

| Steady machine background (looped DADS no-drone clip with harmonic lines + 35 dBA ambient) | Site-adaptive | Fixed threshold |
|---|---|---|
| False alarms | **0 %** | 100 % |
| Real Salford hover added at −15 / −10 / −5 / 0 dB | 0 / 32 / 84 / 96 % | (alarms all the time) |

The fixed threshold is useless at both sites; with the first minute learned, the narrowband detector works at both. Stage 2 is not yet combined with site learning.

## Combined detector (`da_det_combined.py`, 24 Dec)

Random forest + site-adaptive narrowband + stage 2 + persistence, in one decision every 0.5 s:
- **rf_hit:** random-forest probability above 0.95.
- **nb_hit:** site-adaptive narrowband score above its site threshold **and** stage 2 above 0.8 (0.9 without site learning).
- **hit** = rf_hit or nb_hit. **ALARM** when 6 of the last 8 decisions (4 s) are hits.
- The first minute after start-up is learned (narrowband map and threshold; the random-forest threshold rises if the site makes it fire).

**How the operating point was chosen** (`ana_det_combined.py`): stage 2 is always used out of fold (the model that never saw that recording), and new drone-free sounds are played after learning (test E: 592 events from ESC-50 and DADS no-drone, one every ~9 s, at 0 and +10 dB band SNR re the background).
- The random forest at its own threshold (0.58) let ~20 % of those loud events raise an alarm. It now only counts when very sure (0.95), so in practice the narrowband route does the detecting.
- At this point ~4–6 % of the loud events cause an alarm: 17–23 alarms per hour at a density of ~400 events per hour. Half are DADS no-drone clips with steady harmonic lines (the 6 clips on Edes's list), and many are aircraft (helicopter, airplane).
- A stricter point (stage 2 at 0.9 after learning, 5 of 6) gives ~1 % of events but loses a quarter of the far detections. Both points are in the sweep.

**Results:**

| Test | Detected (ALARM share while the drone is there) | False alarms |
|---|---|---|
| Western Sydney Air 3, first minute learned | 89 % at 0–25 m, 100 % at 25–50 m, 39 % at 50–80 m, 2 % beyond | 0 % in the drone-free seconds after learning |
| Steady machine background, real hover | 5 / 31 / 70 % at −10 / −5 / 0 dB | 0 % |
| DDL Phantom 4 Pro (rural, no learning) | 95–99 % to 130 m, **71 %** at 130–160 m, **24 %** at 160–210 m, 4 % at 210–260 m | – |
| DDL Mini 2 (suburban, no learning) | 83 % < 30 m, 35 % at 30–60 m, 8–9 % at 60–130 m | – |
| New drone-free sounds after learning | – | 4–6 % of loud events, 17–23 per hour at ~400 events per hour |

**Generated drones, 0–300 m** (60 s of the same synthetic background learned first; half of the decisions hit; best of 3 heights; `gen_fig/combined_range.json`):

| Background | Mini | Mavic | FPV | H520E | Matrice 300 |
|---|---|---|---|---|---|
| Rural 35 dBA | 59 m | 155 m | 161 m | 161 m | **191 m** |
| Suburban 45 dBA | – | 64 m | 119 m | 59 m | 119 m |
| Urban 55 dBA | – | – | 29 m | 29 m | 38 m |
| Rural, random forest alone (v1.6 sweep) | < 30 m | 64 m | < 30 m | 64 m | 153 m |

In rural background the combined detector roughly **doubles to triples the range** of the random forest alone. 200 m in rural background is just reached for the Matrice 300 class; 300 m still needs the array gain.

**Trade-off left open:** the random forest at its own threshold helped the Mini 2 in suburban noise (66–74 % at 30–100 m) but alarms on ~20 % of loud non-drone events. In the combined detector it only acts at 0.95. If suburban small drones matter more than false alarms, lower it per site.

## Beamformed detection (`da_det_beam.py`, 24 Dec)

Delay-and-sum beams in the frequency domain toward 12 azimuths at 10° elevation, using the geometry from the device file. Each beam learns its own narrowband background in the first minute; the random forest stays on the reference mic. A decision hits if the random forest (≥ 0.95) or any beam's narrowband + stage 2 hits; alarm on 6 of 8 decisions. `ana_det_beam.py`: 30 generated hover scenes (generator v1.6, M300 / H520E / Mavic, 100–300 m, 30 and 60 m height, 6 s), diffuse + wind + infrasound background with the capsule floor.

| Array | Array gain toward the drone (band SNR 50–4000 Hz, beam vs one mic) |
|---|---|
| UMA-8 (7 mics, 9 cm) | 2.2 dB |
| 16-mic ring, r 0.75 m (`device/mics/ring16.json`) | **8.6 dB** |
| 16-mic two-tier (`twotier16.json`) | 8.1 dB |

Share of decisions with a hit, rural 35 dBA, one mic / beams (1 seed, 2 heights, so steps of 0.25):

| Array | M300 150 / 200 / 250 m | H520E 150 / 200 m | Mavic 150 / 200 m |
|---|---|---|---|
| UMA-8 | 0.00 / 0.50, 0.00 / 0.00, 0 / 0 | 0.25 / 0.50, 0.00 / 0.25 | 0.00 / 0.25, 0 / 0 |
| ring16 | 0.50 / 0.50, **0.00 / 1.00**, 0.00 / 0.25 | 0.00 / 0.50, 0 / 0 | 0.00 / 0.50, 0.00 / 0.50 |
| twotier16 | **0.00 / 1.00, 0.00 / 1.00**, 0.00 / 0.50 | 0.00 / 1.00, 0 / 0 | 0.00 / 0.50, 0.00 / 0.50 |

- No false hits on 30 s of background with any array, at either level.
- At 35 dBA the 16-mic beams take the M300 from ~150 m to 200–250 m and catch the Mavic to 200 m half the time. 300 m is not reached (one H520E cell at 0.50 is a single lucky scene).
- At 45 dBA (suburban) the beams still help at 100 m (M300, H520E 0.5–0.75 against 0) but nothing beyond.
- The measured gain is ~8.6 dB, not the 12 dB of 16 incoherent mics: the diffuse background is partly coherent across the 1.5 m aperture below ~200 Hz, where the low blade-pass tones are.
- Coarse numbers: 6 s scenes leave few decisions for the 6-of-8 rule. Longer scenes and more seeds are next, with generator v1.7 (turbulence lowers mic-to-mic coherence at long range, so expect less gain at 300 m).

## Next steps

1. ~~More drone training data at range~~ (done: DDL, Western Sydney, UaVirBASE), ~~mains-hum feature~~, ~~fast tracker~~.
2. ~~Site background for the threshold~~ → site learning (above). Still useful: a persistence rule (m of the last n decisions) tested on long recordings, and stage 2 combined with site learning.
3. **Look at the DADS no-drone clips with harmonic lines:** are they mislabelled drones?
4. ~~Combine with the random forest~~ (done 24 Dec: `da_det_combined.py`).
5. Test site learning on more real backgrounds with a drone appearing later (any long recording that starts drone-free).
6. Then rerun `ana_det_range.py` with the combined detector.
7. ~~Beamformed detection~~ (done 24 Dec, above). Next: longer scenes, more seeds, generator v1.7 scenes (turbulence, impedance ground), and a direction-aware stage 2.
