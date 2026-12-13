# ADL Drone Catalogue v1.0

A 10-platform parameter catalogue intended to plug into the existing ADL
`python/da_gen_physic.py` physics generator.

## Included platforms

1. DJI Mini 4 Pro
2. DJI Mini 3 Pro
3. DJI Air 3
4. DJI Mavic 3 Cine
5. DJI FPV
6. DJI Avata 2
7. DJI Matrice 30T
8. DJI Matrice 350 RTK
9. Autel EVO II Pro V3
10. Yuneec H520E

## Install

Copy `da_gen_drone_catalog.py` into the ADL `python/` directory beside
`da_gen_physic.py`. Copy `catalog.json` into `python/data/` (optional; it is
a human-/machine-readable provenance file).

## Use

```python
import da_gen_physic as phys
import da_gen_drone_catalog as drone_catalog

spec = drone_catalog.get_spec("dji_mini_4_pro")
air = phys.Air(temp_c=20, rh=70)
loads = phys.rotor_loads(spec, air, speed=0.0)
print(drone_catalog.describe("dji_mini_4_pro", loads))
```

For a custom flight-ready mass (e.g. battery/payload variant):

```python
spec = drone_catalog.get_spec("dji_matrice_350_rtk", mass_kg=7.1)
```

To expose these in the existing CLI, in `da_gen_clean_signal.py` replace
the local preset lookup with:

```python
import da_gen_drone_catalog as drone_catalog
PRESETS = drone_catalog.build_presets()
```

Then update `--drone` choices/help to use `PRESETS`.

## Parameter model and limitations

The current ADL `DroneSpec` accepts mass, rotor count, arm radius, rotor radius,
blade count, mean blade chord, thickness ratio, thrust coefficient `ct`,
profile-drag coefficient `cd0`, induced-power factor `kappa`, body drag area,
rotor height and arm width.

The catalogue provides 10 representative platforms, but not all these
parameters are published by manufacturers. Each entry therefore separates
published values from engineering estimates. In particular:

- `mass_kg` is a stated reference configuration, not necessarily the actual
  flight-ready mass with payload.
- propeller diameter is based on manufacturer data where available.
- arm radius, chord, `ct`, `cd0`, `cda`, rotor height and arm width are
  engineering priors unless explicitly marked otherwise.
- the model-estimated RPM/BPF is NOT measured aircraft telemetry.
- the base `DroneSpec` does not explicitly model duct acoustics (Avata 2),
  rotor-to-rotor control asymmetry, motor electromagnetic tones, ESC switching
  tones, blade-to-blade variation, or payload-specific structural resonances.

## Critical acoustic point

The blade-passing frequency is

`BPF = blade_count * RPM / 60`.

The existing generator estimates RPM from thrust and `ct`. Because `ct` is
currently a generic prior, the generated RPM and BPF are starting hypotheses,
not validated signatures for each model. Prefer actual RPM telemetry or
calibrate `ct` against measured BPF from real recordings. Then calibrate
spectral harmonic amplitudes and broadband noise against recordings at known
range and orientation.

Do not fit and test on the same recording/session. Hold out entire flights,
days, sites, and preferably at least one drone model for external evaluation.

## Sources

Manufacturer source URLs and provenance notes are embedded per model in
`catalog.json` and `da_gen_drone_catalog.py`. Key sources include DJI aircraft
specifications and propeller tables, the Autel EVO II Pro V3 manual, and the
Yuneec H520E manual.

## Version

v1.0 — initial engineering catalogue. Not a claim that these are measured
acoustic signatures or fully validated model-specific aeroacoustic models.
