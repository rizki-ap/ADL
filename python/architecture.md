# ADL Python architecture

Status: **proposal + refactor in progress** (started 2026-12-14).

- **Generator: done** (14 Dec 2026). Split into its stages (section 2) with TOML config (section 5). Outputs are bit-identical to the pre-split code (`test_gen_regression.py`); `da_gen_physic.py` remains as a compatibility front.
- **Hardware model and detector:** stages defined here; refactor next.

## 1. The chain

```
        GENERATOR (da_gen_*)                         HARDWARE MODEL (da_hw_*)             DETECTOR (da_det_*)
        everything in pascals                        Pa -> integer samples                integer samples only

 drone library ─┐                                                                       ┌> prep ─> classifier ─┐
 trajectory ────┴> kinematics ─> source ─> propagation ─> environment ─> mic ─> AFE/ADC ─┤                      ├> tracker ─> output
                   (pose, rotor   (blade    (FW-H radiation,  (ambient,     (sens.,  (PDM, CIC, └> prep ─> locator ────┘
                    speeds)        loads)    Doppler, ground,  wind, infra,  noise,   FIR, fixed
                                             air absorption)   other srcs)   clip)    point)
 sensor geometry (device/mics/*.json) ──> propagation, environment ─────────────────> locator
```

Two file boundaries, the same as a real system:

| Boundary | Files | Who may read |
|---|---|---|
| Generator → hardware model | `<name>_pa.wav` (float32, Pa, one channel per mic) + `<name>_pa.json` (truth + resolved generator config) | hardware model; `ana_*` / `test_*` for the truth |
| Hardware model → detector | `<name>.wav` (integer counts, device file layout) + `<name>_hw.json` (hardware config only) | detector |

Real recordings (UMA-8, UaVirBASE, Western Sydney, DDL) enter at the second boundary.

**Separation rule** (checked by `test_separation.py`):
- `da_det_*` never imports `da_gen_*` or `da_hw_*`, and never reads a generator JSON.
- `da_hw_*` never imports `da_gen_*`.
- All of them may read the shared libraries: device files, drone library, config files.
- Only `ana_*` and `test_*` see the truth.

## 2. Generator stages

| Stage | Module | What | Main inputs |
|---|---|---|---|
| Drone library | `da_gen_drone.py` + `gen_lib/drones.toml` | `DroneSpec` (geometry, mass, fitted acoustic values), presets loaded from TOML | name |
| Kinematics | `da_gen_kin.py` | paths (hover, straight flyover; waypoints planned), position wander, attitude (heading, forward tilt, wobble), steady rotor loads (momentum + blade element), rotor speeds (trim, spread, jitter), blade-element positions and velocities | drone, path, options |
| Source | `da_gen_src.py` | unsteady blade loading: periodic distortion (fitted harmonics, high-order roll-off / wander / bursts), turbulence, slow load drift, forces and volumes on each blade element | drone, options, kinematics |
| Propagation | `da_gen_prop.py` | air (ISO 9613-1), FW-H compact radiation in retarded time (delay, Doppler, spreading, convective amplification), ground image, time-varying absorption | air, ground, mic positions |
| Sensor geometry | `da_gen_array.py` (reads `device/mics/*.json`) | mic positions in the scene (height, heading) | device name |
| Environment | `da_gen_env.py` | noise layers in Pa: pink, diffuse (isotropic field), wind, infrasound, real background; level / SNR setting | layers, levels, mic positions |
| Scene (orchestration) | `da_gen_scene.py` | `Options`, `simulate()`: runs kinematics → source → propagation for every blade element in a fixed order (fixed random stream) | all of the above |
| Config | `da_gen_config.py` + `da_gen_config.toml` | reads TOML, applies `--set` overrides, builds the stage objects, records the resolved config | config file |
| Command line | `da_gen_run.py` | config → `_pa.wav` (drone + environment) + `_pa.json`; `run.save_drone_only` also writes `_drone_pa.wav`; `--sweep` | config |
| Helpers | `da_gen_util.py`, `da_gen_io.py` | band-limited noise, rotations; WAV / JSON writers | — |

Kept for compatibility:
- `da_gen_physic.py` re-exports everything, so existing `ana_*`/`test_*` scripts work unchanged.
- `da_gen_clean_signal.py` and `da_gen_add_noise.py` stay as command-line front ends.

The flight stage feeds the source stage: rotor speeds and the attitude set the blade loads, so movement and sound stay physically linked.

## 3. Hardware model (`da_hw_*`, v1.7: first version)

| Module | What |
|---|---|
| `da_hw_mic.py` | Pa → capsule output: sensitivity (dBFS/Pa or V/Pa), self-noise, low-frequency roll-off, frequency response, overload clipping; parameters from the device file's capsule entry |
| `da_hw_adc.py` | `fast`: the FPGA's CIC4/48 + FIR response, rounding to the device's word length (16 bit FPGA, 24 bit UMA-8). `bitexact`: sigma-delta stimulus → CIC → FIR through `verilog/model/adl_model.py`. Analog mics: not yet |
| `da_hw_run.py` | `_pa.wav` → counts WAV + `_hw.json` |

## 4. Detector stages (next)

| Stage | Module | What |
|---|---|---|
| Input | `da_det_audio.py`, `da_det_array.py` | read WAV (counts), device file, channel map |
| Preparation | `da_det_prep.py` (from `da_det_features.py`) | DC block, high-pass ~50 Hz, optional noise suppression, STFT, features (fixed point where the FPGA computes them) |
| Classifier | `da_det_cls.py` (from `da_det_train*.py`, `da_det_detect.py`) | drone / no drone, drone type; model files in `models/` |
| Locator | `da_det_loc.py` (from `da_det_array.py`, `da_det_locate.py`) | per-block direction: SRP-PHAT with mic directivity weights |
| Tracker | `da_det_trk.py` (from `da_det_locate.py`) | track across blocks, narrowband harmonic tracking, multi-node fusion (range), alarm decision |
| Config | `da_det_config.py` + `da_det_config.toml` | same mechanism as the generator |

FPGA partition:

| Python stage | Runs on |
|---|---|
| `da_hw_adc`, `da_det_prep` (front end, FFT, features) | FPGA |
| SRP correlations | FPGA (later) |
| classifier, tracker | HPS (ARM) |

The Python stages are the reference models for these blocks.

## 5. Configuration

- **TOML,** read with Python's `tomllib`. One file per side: `da_gen_config.toml` and `da_det_config.toml`.
- **Three kinds of settings, kept apart:**
  - libraries (drones: `gen_lib/drones.toml`; arrays: `device/mics/*.json`), referenced by name;
  - run config (the TOML files);
  - trained models (`models/`).
- **Defaults live in the code** (dataclasses); a config file lists only what differs. Unknown keys are an error.
- **Command-line overrides:** `--set section.key=value` (e.g. `--set drone.type=m300`) for sweeps.
- **Every output records the fully resolved config** (generator `_pa.json`, detector results).
- **The hardware section** (fs, PDM clock, decimation, FFT size, bit widths) must match `verilog/rtl/adl_cfg.vh`; a test checks both.

## 6. Units and conventions

- SI units everywhere: Pa, m, s, Hz, kg, rad inside the code; degrees only in config and file names.
- Scene frame: x, y horizontal (flyover along +x by default), z up, origin on the ground below the array centre.
- Array frame: the device file's frame (azimuth from x toward y, elevation from the horizontal).
- Random numbers: one generator per run from `scene.seed`. The scene draws them in a fixed stage order, so outputs are reproducible and a refactor can be checked bit for bit.

## 7. Tests

| Test | Checks |
|---|---|
| `test_gen_regression.py` | the split generator reproduces the reference outputs (`test_data/gen_reference.npz`, recorded from the code before the split) |
| `test_gen_physics.py` | physics checks (Gutin tones, spreading, Doppler, reflection, absorption) |
| `test_gen_config.py` | config loading, overrides, unknown keys, resolved dump |
| `test_array.py` | device files, channel maps, GCC/SRP on synthetic and generated sources |
| `test_separation.py` | the separation rule |

The move to pytest, with automatic runs on every commit, comes with the detector refactor.
