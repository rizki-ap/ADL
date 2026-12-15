r"""
da_gen_physic.py - ADL drone-sound GENERATOR, compatibility front for the generator stages.

The generator is split into stages (see architecture.md):
    da_gen_drone.py   drone library (gen_lib/drones.toml)
    da_gen_kin.py     kinematics: paths, attitude, rotor loads and speeds, blade elements
    da_gen_src.py     source: unsteady blade loads
    da_gen_prop.py    propagation: air, FW-H radiation, ground reflection, absorption
    da_gen_array.py   sensor geometry (device/mics/*.json)
    da_gen_env.py     environment: noise layers
    da_gen_scene.py   Options, simulate(): runs the stages in a fixed order
    da_gen_config.py  TOML config -> stage objects
This module re-exports the public names, so `import da_gen_physic as phys` keeps working
(phys.PRESETS, phys.simulate, phys.Options, phys.Air, phys.flyover, ...).

HARD RULE (as in GSL): no da_det_* file imports a da_gen_* file or reads a
generator .json. The detector only ever sees a .wav, like a real system; the
generator .json (ground truth) is read only by analysis and test scripts
(ana_*, test_*). test_separation.py checks this.
"""
from dataclasses import field, replace  # noqa: F401

from da_gen_array import DEFAULT_MICS, DEVICE_DIR, device_mics, mic_array  # noqa: F401
from da_gen_drone import G, PRESETS, DroneSpec, load_library  # noqa: F401
from da_gen_kin import (Path, RotorLoads, _Wandered, flight_tilt, flyover, hover, rotor_loads,  # noqa: F401
                        single_station)
from da_gen_prop import (P_REF, T0, T01, Air, _absorb, _emission_time, _range_at_reception,  # noqa: F401
                         observe, pressure, reception_window)
from da_gen_scene import Options, Result, simulate  # noqa: F401
from da_gen_util import _lowpass_noise, _rot_y, _rot_z, _slow_interp, _slow_noise  # noqa: F401
