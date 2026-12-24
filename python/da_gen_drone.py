r"""
da_gen_drone.py - generator DRONE LIBRARY: drone types (geometry, mass, fitted acoustic values).

The presets are read from gen_lib/drones.toml; add a drone type there (or pass another
TOML file to load_library). DroneSpec defaults are used for fields a table leaves out.
Part of the generator (da_gen_*); see architecture.md.
"""
import os
import tomllib
from dataclasses import dataclass, fields, replace  # noqa: F401  (replace re-exported)

import numpy as np

LIB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gen_lib")
G = 9.81


@dataclass
class DroneSpec:
    name: str
    mass: float                 # kg (take-off)
    n_rotors: int               # 4 (quad) or 6, 8 ...
    arm: float                  # m, hub distance from the body centre
    radius: float               # m, rotor radius
    blades: int                 # blades per rotor
    chord: float                # m, mean blade chord
    thickness: float = 0.10     # blade thickness / chord
    ct: float = 0.012           # thrust coefficient T / (rho A (Omega R)^2)
    cd0: float = 0.02           # blade profile drag coefficient
    kappa: float = 1.15         # induced power factor
    cda: float = 0.02           # m^2, body drag area (sets the forward-flight tilt)
    rotor_height: float = 0.03  # m, rotor plane above the arm (arm-passage interaction)
    arm_width: float = 0.025    # m
    # periodic loading (inflow distortion fixed to the airframe: arms, body, other
    # rotors); the blade load varies with azimuth as 1 - sum_k harm_amp k^-harm_slope cos(k dpsi),
    # dpsi = blade azimuth relative to its arm. Fitted to Salford hovers (ana_gen_fit_hover.py).
    # Defaults = mean of the three fitted drones, for drones without a hover fit
    # (e.g. python/drone_catalog entries); the fitted presets override them.
    harm_amp: float = 0.075
    harm_slope: float = 1.3
    rpm_spread: float = 0.04    # static rpm difference between rotors (rms fraction)
    rpm_jitter: float = None    # dynamic rpm fluctuation (rms fraction); None = Options.rpm_jitter
    turbulence: float = 0.012   # rms random blade-load fluctuation, 20-600 Hz (broadband noise)
    harm_lo_cut: float = 0.0   # low-order roll-in of the periodic loading: a_k *= 1 / (1 + (cut / k)^2), k = shaft
                               # harmonic; 0 = off (v1.5, fitted on the WSU Air 3: weak first blade-pass tone)
    inplane: float = 0.0        # in-plane share of the unsteady blade load (x thrust share); 0 = off (v1.5)
    blade_var: float = 0.0      # rms blade-to-blade load difference (shaft-order tones), 0 = identical blades (v1.7)
    harm_hf_roll: float = 1.0   # high-order harmonics (above 8 blade harmonics): extra roll-off dB/octave, (v1.4)
    harm_hf_jitter: float = 0.25  # their azimuth wander, rad rms (tones -> broadband), (v1.4)
    harm_hf_mod: float = 0.27   # their level bursts, neper rms, (v1.4)
    harm_hf_fwd: float = 0.0    # their level in forward flight at 15 m/s re hover, dB (v1.7; Salford flyovers)
    turb_fwd: float = 1.0       # turbulence in forward flight at 15 m/s relative to hover (wake and body-wake
                                # ingestion); linear in speed up to 15 m/s, constant above
    load_mod: float = 0.4       # slow modulation of the unsteady loading (rms, per rotor), see Options.load_mod
    note: str = ""

    def hub_offsets(self):
        """Hub positions in the body frame (x forward, y left, z up), X layout;
        spin +1 = counter-clockwise seen from above."""
        k = np.arange(self.n_rotors)
        ang = np.pi / self.n_rotors + 2 * np.pi * k / self.n_rotors
        pos = np.stack([self.arm * np.cos(ang), self.arm * np.sin(ang), np.full(self.n_rotors, self.rotor_height)], 1)
        spin = np.where(k % 2 == 0, 1, -1)
        return pos, spin

    def solidity(self):
        return self.blades * self.chord / (np.pi * self.radius)

    def area(self):
        return np.pi * self.radius ** 2


def load_library(path=os.path.join(LIB_DIR, "drones.toml")):
    """{name: DroneSpec} from a TOML drone library. Unknown fields are an error."""
    with open(path, "rb") as f:
        lib = tomllib.load(f)
    names = {f.name for f in fields(DroneSpec)}
    out = {}
    for k, v in lib.items():
        bad = set(v) - names
        if bad:
            raise ValueError(f"{path}: drone {k!r} has unknown fields {sorted(bad)}")
        out[k] = DroneSpec(name=k, **v)
    return out


PRESETS = load_library()
