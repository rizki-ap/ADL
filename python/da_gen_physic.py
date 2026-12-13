r"""
da_gen_physic.py - ADL drone-sound GENERATOR, shared physics library.

Generation pipeline (da_gen_*), modelled on the GSL repo's gs_gen_* pipeline:
    da_gen_physic.py        this library: air, rotor loads, FW-H acoustics, flight scene
    da_gen_clean_signal.py  stage 1: physics only -> <name>_clean.wav (float32, Pa) + <name>_clean.json
    da_gen_add_noise.py     stage 2: environment noise -> <name>_noisy.wav + <name>_noisy.json

HARD RULE (as in GSL): no da_det_* file imports a da_gen_* file or reads a
generator .json. The detector only ever sees a .wav, like a real system; the
generator .json (ground truth) is read only by analysis and test scripts
(ana_*, test_*). test_separation.py checks this.

Physics, in order of the signal path:
  1. rotor loads     momentum theory + blade-element profile drag (hover / forward flight)
  2. blade motion    every blade element is a compact source moving on a helix
                     (rotation + the drone's flight); loads vary with azimuth
                     (forward-flight asymmetry, arm passage), rpm and turbulence
  3. sound           Ffowcs Williams-Hawkings equation, Farassat formulation 1,
                     compact loading (dipole) + thickness (monopole) noise,
                     evaluated at each microphone in retarded time (Doppler,
                     convective amplification, spreading and delay included)
  4. propagation     ground reflection (image source) and ISO 9613-1 air absorption
"""
import json
import os

import numpy as np
from dataclasses import dataclass, field, replace
from scipy.signal import butter, resample_poly, sosfilt


# ============================================================================
# 1. AIR
# ============================================================================
# atmosphere.py - air properties and atmospheric absorption (ISO 9613-1:1993).
P_REF = 101.325e3        # Pa
T0 = 293.15              # K
T01 = 273.16             # K, triple point of water


class Air:
    def __init__(self, temp_c=20.0, rh=70.0, pressure=P_REF):
        self.T = temp_c + 273.15
        self.rh = rh
        self.p = pressure
        self.c = 331.3 * np.sqrt(self.T / 273.15)                 # speed of sound, m/s
        self.rho = pressure / (287.05 * self.T)                    # density, kg/m^3 (dry air)

    def absorption_db_per_m(self, f):
        """ISO 9613-1 pure-tone attenuation coefficient (dB/m) at frequencies f (Hz)."""
        f = np.asarray(f, float)
        pr = self.p / P_REF
        psat = 10.0 ** (-6.8346 * (T01 / self.T) ** 1.261 + 4.6151)   # p_sat / p_ref
        h = self.rh * psat / pr                                    # molar concentration of water vapour, %
        fro = pr * (24.0 + 4.04e4 * h * (0.02 + h) / (0.391 + h))
        frn = pr * (self.T / T0) ** -0.5 * (9.0 + 280.0 * h * np.exp(-4.170 * ((self.T / T0) ** (-1.0 / 3.0) - 1.0)))
        return 8.686 * f ** 2 * (1.84e-11 / pr * (self.T / T0) ** 0.5
                                 + (self.T / T0) ** -2.5 * (0.01275 * np.exp(-2239.1 / self.T) / (fro + f ** 2 / fro)
                                                            + 0.1068 * np.exp(-3352.0 / self.T) / (frn + f ** 2 / frn)))


# ============================================================================
# 2. DRONE AND ROTOR LOADS
# ============================================================================
# rotor.py - multirotor geometry and steady rotor loads.
#
# Loads come from momentum theory plus blade-element profile drag (the standard
# hover/forward-flight "BEM-lite" of helicopter textbooks, e.g. Leishman,
# Principles of Helicopter Aerodynamics, ch. 2-3):
#
#   thrust per rotor   T = W / (N cos(tilt))          (rotors share the weight; tilt for forward flight)
#   rotor speed        T = C_T rho A (Omega R)^2      -> Omega   (fixed-pitch rotor, constant C_T)
#   induced power      P_i = kappa T v_i,  v_i = sqrt(T / (2 rho A))
#   profile power      P_0 = (sigma C_d0 / 8) rho A (Omega R)^3,  sigma = B c / (pi R)
#   torque             Q = (P_i + P_0) / Omega
#
# Each blade is split into radial stations; station loads follow
# dT/dr ~ r^2 and dD/dr ~ r^2 (uniform lift coefficient), scaled so the stations
# sum exactly to T and Q.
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
    harm_hf_roll: float = 1.0   # high-order harmonics (above 8 blade harmonics): extra roll-off dB/octave, (v1.4)
    harm_hf_jitter: float = 0.25  # their azimuth wander, rad rms (tones -> broadband), (v1.4)
    harm_hf_mod: float = 0.27   # their level bursts, neper rms, (v1.4)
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


# Mass, rotor count and propeller diameter from Ramos-Romero et al. (Salford
# DroneNoise, Table 2) where available; arm length, chord and drag area are estimates.
PRESETS = {
    # Fitted (ana_gen_fit_hover.py, Salford hovers at 10 m): ct, harm_amp, harm_slope,
    # rpm_spread, turbulence; load_mod from ana_gen_fluct.py --fit (same hovers); m300 turb_fwd
    # from its 15 m/s flyover tonality (M5, ev2); harm_hf_* from ana_gen_fit_hf.py (hovers). mavic and fpv
    # have no hover recording: their values are
    # borrowed (mavic from mini, fpv from the mean of the fitted drones) - not fitted.
    "mini": DroneSpec("mini", mass=0.249, n_rotors=4, arm=0.10, radius=0.075, blades=2, chord=0.012, cda=0.008,
                      ct=0.0111, harm_amp=0.121, harm_slope=1.51, rpm_spread=0.034, turbulence=0.022, load_mod=0.6,
                      harm_hf_roll=-6.0, harm_hf_jitter=0.05, harm_hf_mod=0.4,
                      note="DJI Mini 3 Pro class: 249 g, 6 in propellers (fitted to Salford 3p hovers)"),
    "mavic": DroneSpec("mavic", mass=0.90, n_rotors=4, arm=0.17, radius=0.12, blades=2, chord=0.018, cda=0.015,
                       harm_amp=0.121, harm_slope=1.51, rpm_spread=0.034, turbulence=0.022, load_mod=0.6,
                      harm_hf_roll=-6.0, harm_hf_jitter=0.05, harm_hf_mod=0.4,
                       note="DJI Mavic class: 0.9 kg, 9.4 in propellers (loading borrowed from mini, not fitted)"),
    "fpv": DroneSpec("fpv", mass=0.795, n_rotors=4, arm=0.11, radius=0.065, blades=3, chord=0.014, cda=0.010,
                     ct=0.0258, harm_amp=0.075, harm_slope=1.3, rpm_spread=0.04, turbulence=0.012, load_mod=0.4,
                      harm_hf_roll=1.0, harm_hf_jitter=0.25, harm_hf_mod=0.27,
                     note="DJI FPV / 5 in racing class: 0.8 kg, 3-blade 5 in propellers (ct from the Salford Fp 15 m/s "
                          "flyover tones, BPF ~525 Hz overhead; loading not fitted: mean of others)"),
    "h520e": DroneSpec("h520e", mass=1.633, n_rotors=6, arm=0.26, radius=0.12, blades=2, chord=0.02, cda=0.03,
                       ct=0.0180, harm_amp=0.067, harm_slope=1.19, rpm_spread=0.027, turbulence=0.0098, load_mod=0.2,
                      harm_hf_roll=6.0, harm_hf_jitter=0.35, harm_hf_mod=0.4,
                       note="Yuneec H520E class: 1.63 kg (1.98 kg with payload), hexacopter, 0.24 m propellers "
                            "(fitted to Salford Yn hover)"),
    "m300": DroneSpec("m300", mass=6.3, n_rotors=4, arm=0.45, radius=0.265, blades=2, chord=0.04, cda=0.10,
                      rotor_height=0.05, arm_width=0.04, ct=0.0108, harm_amp=0.039, harm_slope=1.19,
                      rpm_spread=0.063, turbulence=0.0051, load_mod=0.4, turb_fwd=4.0,
                      harm_hf_roll=3.0, harm_hf_jitter=0.35, harm_hf_mod=0.0,
                      note="DJI Matrice 300 RTK class: 6.3 kg, 21 in propellers (fitted to Salford M3 hover)"),
}


@dataclass
class RotorLoads:
    thrust: float               # N per rotor
    torque: float               # N m per rotor
    omega: float                # rad/s
    stations: np.ndarray        # radial positions (m)
    dT: np.ndarray              # thrust per station per blade (N)
    dD: np.ndarray              # in-plane drag per station per blade (N)
    dV: np.ndarray              # blade volume per station (m^3), for thickness noise
    tilt: float = 0.0           # rad, rotor tilt for forward flight
    blades: int = 2

    def bpf_hz(self):
        return self.blades * self.omega / (2 * np.pi)


def flight_tilt(spec, air, speed):
    """Tilt needed to balance body drag at a steady forward speed."""
    drag = 0.5 * air.rho * speed ** 2 * spec.cda
    return float(np.arctan2(drag, spec.mass * G))


def rotor_loads(spec, air, speed=0.0, n_stations=6, r_min=0.2):
    tilt = flight_tilt(spec, air, speed)
    T = spec.mass * G / (spec.n_rotors * np.cos(tilt))
    A = spec.area()
    omega = np.sqrt(T / (spec.ct * air.rho * A)) / spec.radius
    vi = np.sqrt(T / (2 * air.rho * A))
    P = spec.kappa * T * vi + spec.solidity() * spec.cd0 / 8 * air.rho * A * (omega * spec.radius) ** 3
    Q = P / omega
    # Gauss-Legendre stations on [r_min R, R]
    x, w = np.polynomial.legendre.leggauss(n_stations)
    a, b = r_min * spec.radius, spec.radius
    r = 0.5 * (b - a) * x + 0.5 * (b + a)
    w = 0.5 * (b - a) * w
    shape = w * r ** 2
    dT = T / spec.blades * shape / shape.sum()
    dD = Q / spec.blades * shape / (shape * r).sum()            # sum(dD * r) = Q / B
    area_section = 0.685 * spec.thickness * spec.chord ** 2      # typical airfoil cross-section
    dV = area_section * w
    return RotorLoads(T, Q, omega, r, dT, dD, dV, tilt, spec.blades)


def single_station(loads, r_e):
    """All load at one radius r_e (compact Gutin rotor) - used by the checks."""
    return replace(loads, stations=np.array([r_e]), dT=np.array([loads.thrust / loads.blades]),
                   dD=np.array([loads.torque / (loads.blades * r_e)]), dV=np.array([0.0]))


# ============================================================================
# 3. ACOUSTICS: COMPACT FW-H
# ============================================================================
# fwh.py - sound of moving compact sources: Ffowcs Williams-Hawkings equation,
# Farassat formulation 1, in the compact-source limit.
#
# For a point force F (force exerted ON THE FLUID by the blade element) and a
# small rigid volume V moving along y(tau) with velocity v(tau), the acoustic
# pressure at a fixed observer x is (F. Farassat, "Derivation of formulations 1
# and 1A of Farassat", NASA/TM-2007-214853; K. S. Brentner and F. Farassat,
# Prog. Aerosp. Sci. 39, 2003). The thickness term is written in its
# volume-displacement form, valid for a rigid body:
#
#   4 pi p_L(x, t) = (1/c) d/dt [ F_r / (r |1 - M_r|) ]_ret  +  [ F_r / (r^2 |1 - M_r|) ]_ret   (loading, dipole)
#   4 pi p_T(x, t) = rho0  d^2/dt^2 [ V / (r |1 - M_r|) ]_ret                                     (thickness, monopole)
#
#   r = |x - y(tau)|,  r_hat = (x - y) / r,  F_r = F . r_hat,  M_r = v . r_hat / c,
#   [ ]_ret: evaluated at the emission time tau with t = tau + r(tau) / c.
#
# Numerical method ("source-time dominant"): the bracketed quantities are
# computed on a fine, uniform emission-time grid tau, each sample's reception
# time t(tau) is computed, and the quantities are interpolated onto a uniform
# reception-time grid (t(tau) is monotonic for subsonic sources). The time
# derivatives are taken on that grid. Because the operators are linear, the
# brackets of all sources are summed first and differentiated once.
#
# Doppler shift, the convective amplification 1/|1 - M_r|, the 1/r spreading
# and the propagation delay all come out of this formulation; nothing is added
# by hand.
def observe(tau, pos, vel, force, volume, x, c, rho0, t_grid):
    """Accumulate the three retarded-time brackets of one compact source.

    tau    (n,)    emission times (uniform)
    pos    (n, 3)  source position
    vel    (n, 3)  source velocity
    force  (n, 3)  force on the fluid (N)
    volume float   source volume (m^3), 0 for none
    x      (3,)    observer position
    t_grid (m,)    reception times (uniform)
    returns (G1, G2, G3) on t_grid: F_r/(r|1-M_r|), F_r/(r^2|1-M_r|), V/(r|1-M_r|)
    """
    d = x[None, :] - pos
    r = np.sqrt(np.einsum("ij,ij->i", d, d))
    rh = d / r[:, None]
    Mr = np.einsum("ij,ij->i", vel, rh) / c
    k = 1.0 / (r * np.abs(1.0 - Mr))
    Fr = np.einsum("ij,ij->i", force, rh)
    t = tau + r / c
    g1 = np.interp(t_grid, t, Fr * k)
    g2 = np.interp(t_grid, t, Fr * k / r)
    g3 = np.interp(t_grid, t, volume * k) if volume else 0.0
    return g1, g2, g3


def pressure(G1, G2, G3, dt, c, rho0):
    """Acoustic pressure (Pa) from the summed brackets on a uniform grid of step dt."""
    p = (np.gradient(G1, dt) / c + G2) / (4 * np.pi)
    if np.ndim(G3):
        p = p + rho0 * np.gradient(np.gradient(G3, dt), dt) / (4 * np.pi)
    return p


def reception_window(tau, pos_list, x, c):
    """Reception-time interval covered by every source (for the t grid)."""
    lo, hi = -np.inf, np.inf
    for pos in pos_list:
        r = np.linalg.norm(x[None, :] - pos[[0, -1]], axis=1)
        lo = max(lo, tau[0] + r[0] / c)
        hi = min(hi, tau[-1] + r[1] / c)
    return lo, hi


# ============================================================================
# 4. FLIGHT SCENE
# ============================================================================
# scene.py - a multirotor flying past microphones: kinematics, blade loads, sound.
#
# Pipeline for every blade element (rotor k, blade b, radial station i):
#
#  1. kinematics   hub = drone position + R_body . hub offset;
#                  element = hub + R_body . r_i (cos psi, sin psi, 0),  psi = spin * integral(Omega_k) + 2 pi b / B
#                  velocity by differentiation (includes the drone's own motion)
#  2. loads        steady station loads from rotor.py, multiplied by
#                    * dynamic pressure ratio |v_inplane|^2 / ((Omega r)^2 + V_inplane^2)
#                      (advancing / retreating blade in forward flight, and Omega^2 for rpm changes)
#                    * arm passage: 1 - d exp(-0.5 (dpsi / sigma)^2), sigma = arm_width / (2 r)
#                      (the blade sweeps over the arm once per revolution)
#                    * turbulence: 1 + n_b(t), band-limited random, one process per blade
#                  force on the fluid = -dT * axis + dD * (direction of blade motion)
#  3. sound        observe for the direct path and for the ground image
#                  (observer mirrored in z = 0, reflection coefficient R_g)
#  4. propagation  ISO 9613-1 air absorption, applied as a time-varying filter
#                  (range of the drone at each frame); then decimation to fs
#
# Rotor speed: Omega_k(t) = Omega_0 (1 + trim_k + e_k(t)), e_k a slow random process
# (flight-controller corrections); in forward flight the rear rotors run faster
# than the front ones (trim, pitch moment balance).
# ---------------------------------------------------------------- trajectories
@dataclass
class Path:
    """Straight-line flight (speed 0 = hover) at constant height.
    Position at time t: start + velocity * t."""
    start: np.ndarray
    velocity: np.ndarray
    yaw: float = 0.0            # heading used when hovering (rad)

    def pos(self, t):
        return self.start[None, :] + np.outer(t, self.velocity)

    @property
    def speed(self):
        return float(np.linalg.norm(self.velocity[:2]))

    def heading(self):
        return float(np.arctan2(self.velocity[1], self.velocity[0])) if self.speed > 0.1 else self.yaw


def flyover(height, speed, duration, offset=0.0, heading_deg=0.0):
    """Flight along heading, closest approach above (0, offset) at t = duration / 2."""
    h = np.deg2rad(heading_deg)
    u = np.array([np.cos(h), np.sin(h), 0.0])
    start = np.array([0.0, offset, height]) - u * speed * duration / 2
    return Path(start, u * speed, h)


class _Wandered:
    """A Path plus a slow random displacement W(t) (sampled at times tw); same interface."""
    def __init__(self, base, tw, W):
        self.base, self.tw, self.W = base, tw, W
        self.velocity, self.yaw = base.velocity, base.yaw

    def pos(self, t):
        t = np.atleast_1d(t)
        d = np.stack([np.interp(t, self.tw, self.W[:, j]) for j in range(3)], 1)
        return self.base.pos(t) + d

    @property
    def speed(self):
        return self.base.speed

    def heading(self):
        return self.base.heading()


def hover(x, y, height, yaw_deg=0.0):
    return Path(np.array([x, y, height], float), np.zeros(3), np.deg2rad(yaw_deg))


# ---------------------------------------------------------------- microphones
DEVICE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "device", "mics")
DEFAULT_MICS = "uma8"            # the sensor ADL targets: miniDSP UMA-8 (device/mics/uma8.json)


def device_mics(name=DEFAULT_MICS):
    """The device file device/mics/<name>.json (shared hardware description; the detector
    reads the same file). Returns the parsed dict."""
    with open(name if name.endswith(".json") else os.path.join(DEVICE_DIR, name + ".json")) as f:
        return json.load(f)


def mic_array(kind=DEFAULT_MICS, height=1.2, heading_deg=0.0):
    """'uma8' (default) or any device/mics/<name>.json: that array lying flat, its centre
    at (0, 0, height), its x axis turned heading_deg from the scene x axis (the flight
    direction of flyover()); rows in the device's microphone order.
    'single': one mic at the origin; 'salford': 9 mics across the track at
    0, +-2.67, +-5.77, +-9.99, +-17.32 m (10 m x tan 0/15/30/45/60 deg), like the
    Salford DroneNoise layout; 'lineN:d': N mics spaced d m along y."""
    if kind not in ("single", "salford") and not kind.startswith("line"):
        P = np.array([m["xyz_m"] for m in device_mics(kind)["mics"]], float)
        h = np.deg2rad(heading_deg)
        Rz = np.array([[np.cos(h), -np.sin(h), 0], [np.sin(h), np.cos(h), 0], [0, 0, 1.0]])
        return P @ Rz.T + np.array([0.0, 0.0, height])
    if kind == "single":
        y = np.array([0.0])
    elif kind == "salford":
        y = np.array([-17.32, -9.99, -5.77, -2.67, 0.0, 2.67, 5.77, 9.99, 17.32])
    elif kind.startswith("line"):
        n, d = kind[4:].split(":")
        y = (np.arange(int(n)) - (int(n) - 1) / 2) * float(d)
    else:
        raise ValueError(kind)
    return np.stack([np.zeros_like(y), y, np.full_like(y, height)], 1)


# ---------------------------------------------------------------- options
@dataclass
class Options:
    fs: int = 16000             # output sample rate
    fs_src: int = 96000         # internal rate (multiple of fs)
    n_stations: int = 6         # radial stations per blade
    thickness: bool = True      # thickness (monopole) noise
    # unsteady loading amplitudes: not predicted by the steady theory; defaults
    # fitted to Salford flyovers by ana_gen_vs_salford.py (see its report)
    arm_depth: float = 0.0      # Gaussian loading dip at the arm (v1.0 model; superseded by harm_amp)
    harm_amp: float = None      # periodic loading amplitude; None = the drone preset's fitted value
    harm_slope: float = None    # its decay with harmonic order k; None = preset
    harm_kmax: int = 80         # highest loading harmonic (k * shaft frequency)
    rpm_spread: float = None    # static rpm spread between rotors; None = preset
    turbulence: float = None    # rms random loading per blade, low band; None = the preset's fitted value
    turb_band: tuple = (20.0, 600.0)   # Hz, band of the turbulence loading
    turb_fwd: float = None      # forward-flight turbulence factor at 15 m/s; None = the preset's value
    selfnoise: float = 0.0      # rms loading fluctuation per blade, high band (trailing-edge / vortex shedding proxy)
    self_band: tuple = (600.0, 6000.0)
    # high-order loading harmonics (v1.4), above the 8 blade harmonics the hover fit sees:
    harm_hf_roll: float = None    # extra roll-off, dB per octave above the split (None = preset)
    harm_hf_jitter: float = None  # rad rms azimuth wander of that part, per blade (turbulent wake wander):
                                  # harmonic k keeps exp(-k^2 jitter^2 / 2) of its power as a tone, the rest
                                  # spreads into broadband around it (None = preset)
    harm_hf_jitter_band: float = 100.0   # Hz
    harm_hf_mod: float = None     # neper rms, log-normal level bursts of that part, per blade (None = preset)
    harm_hf_mod_band: float = 10.0       # Hz
    rpm_jitter: float = 0.01    # rms relative rpm fluctuation per rotor (0 = off)
    rpm_band: float = 2.0       # Hz, bandwidth of the rpm fluctuation
    rpm_common: float = 0.0     # share (0-1) of the rpm fluctuation common to all rotors (thrust control)
    # time fluctuation (v1.2): the flight controller and the air keep the drone moving
    attitude_jitter: float = 0.0   # deg rms, roll and pitch wobble of the body (rotor axes tilt with it)
    attitude_band: float = 1.0     # Hz, bandwidth of the wobble
    wander: float = 0.0            # m rms, slow position wander around the path (position hold, gusts), x, y, z
    wander_band: float = 0.3       # Hz
    load_mod: float = None         # None = the preset's fitted value. rms relative modulation of each rotor's UNSTEADY loading (periodic + turbulent):
                                   # the inflow distortion and the turbulence a rotor ingests change with gusts and
                                   # with the controller's corrections; slow (load_mod_band), per rotor
    load_mod_common: float = 0.0   # share (0-1) of that modulation common to all rotors
    load_mod_band: float = 0.4     # Hz (fitted: the real level drift is mostly below 1 Hz)
    trim: float = None          # rear-minus-front rpm split / 2; None = 0.02 * min(speed/10, 1.5)
    ground: float = 0.8         # ground reflection coefficient (None = free field)
    absorption: bool = True     # ISO 9613-1 air absorption
    seed: int = 0


def _lowpass_noise(rng, n, fs, f_lo, f_hi, rms):
    if rms == 0:
        return np.zeros(n)
    w = rng.standard_normal(n + fs)                  # 1 s run-in for the filter
    if f_lo and f_lo > 0:
        sos = butter(2, [f_lo, f_hi], "bandpass", fs=fs, output="sos")
    else:
        sos = butter(2, f_hi, "lowpass", fs=fs, output="sos")
    x = sosfilt(sos, w)[fs:]
    return x * rms / (x.std() + 1e-12)


def _slow_noise(rng, n, fs, band, rms, span=60.0):
    """Low-pass Gaussian process with the given rms over a long run (>= span s), so a short
    simulation sees a random piece of it (offset included) rather than a re-normalised one."""
    if rms == 0:
        return np.zeros(n)
    m = max(n, int(span * fs))
    x = _lowpass_noise(rng, m, fs, 0, band, 1.0)
    x = (x - x.mean()) / (x.std() + 1e-12) * rms
    s0 = rng.integers(0, m - n + 1)
    return x[s0:s0 + n]


def _slow_interp(rng, n, fs, band, rms, dec=64):
    """_slow_noise made at fs / dec and interpolated to n samples at fs (band << fs / dec)."""
    nd = n // dec + 2
    y = _slow_noise(rng, nd, fs // dec, band, rms)
    return np.interp(np.arange(n) / dec, np.arange(nd), y)


def _rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


# ---------------------------------------------------------------- simulation
@dataclass
class Result:
    p: np.ndarray               # (n_mics, n) pressure in Pa at fs
    fs: int
    t0: float                   # reception time of the first sample
    truth: dict = field(default_factory=dict)


def simulate(spec, path, mics, duration, air=None, opt=None, t_start=0.0, progress=print, loads=None):
    """Sound at `mics` (n, 3) during reception times [t_start, t_start + duration]."""
    air = air or Air()
    opt = opt or Options()
    rng = np.random.default_rng(opt.seed)
    c, rho = air.c, air.rho
    loads = loads or rotor_loads(spec, air, path.speed, opt.n_stations)
    hubs, spins = spec.hub_offsets()
    fsr = opt.fs_src
    dt = 1.0 / fsr

    # emission interval: earliest sound needed at the farthest microphone
    probe = path.pos(np.array([t_start - 2.0, t_start + duration]))
    r_max = max(np.linalg.norm(m - q) for m in np.vstack([mics, mics * [1, 1, -1]]) for q in probe) + 2 * spec.arm
    tau = np.arange(t_start - r_max / c - 0.05, t_start + duration + 0.01, dt)
    n = len(tau)

    # body attitude: heading, forward-flight tilt (nose down)
    R = _rot_z(path.heading()) @ _rot_y(loads.tilt)
    axis = R @ np.array([0.0, 0.0, 1.0])
    V = np.tile(path.velocity, (n, 1))
    v_ip = V - np.outer(V @ axis, axis)
    V_ip2 = float((v_ip[0] ** 2).sum())
    # slow position wander and attitude wobble (v1.2); the wander is part of the ground truth
    if opt.wander:
        dec = 64                                               # make the slow processes at fsr / 64
        nw = n // dec + 2
        W = np.stack([_slow_noise(rng, nw, fsr // dec, opt.wander_band, opt.wander) for _ in range(3)], 1)
        tw = tau[0] + np.arange(nw) * dec * dt
        path = _Wandered(path, tw, W)
    P = path.pos(tau)
    Rt = None
    if opt.attitude_jitter:
        a_rms = np.deg2rad(opt.attitude_jitter)
        roll = _slow_interp(rng, n, fsr, opt.attitude_band, a_rms)
        pitch = _slow_interp(rng, n, fsr, opt.attitude_band, a_rms)
        cr, sr, cq, sq = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch)
        # body wobble W = Rx(roll) Ry(pitch), per sample; Rt = R W
        Wb = np.zeros((n, 3, 3))
        Wb[:, 0, 0], Wb[:, 0, 2] = cq, sq
        Wb[:, 1, 0], Wb[:, 1, 1], Wb[:, 1, 2] = sr * sq, cr, -sr * cq
        Wb[:, 2, 0], Wb[:, 2, 1], Wb[:, 2, 2] = -cr * sq, sr, cr * cq
        Rt = np.einsum("ij,njk->nik", R, Wb)

    trim = opt.trim if opt.trim is not None else 0.02 * min(path.speed / 10.0, 1.5)
    t_grid = np.arange(t_start, t_start + duration, dt)
    n_m = len(mics)
    acc = {key: [np.zeros(len(t_grid)) for _ in range(n_m)] for key in ("G1", "G2", "G3", "I1", "I2", "I3")}
    truth = {"bpf_hz": [], "rpm": [], "thrust_n": loads.thrust, "torque_nm": loads.torque,
             "tilt_deg": float(np.degrees(loads.tilt)), "tip_mach": loads.omega * spec.radius / c}

    # periodic loading distortion vs azimuth relative to the arm (lookup table)
    A = spec.harm_amp if opt.harm_amp is None else opt.harm_amp
    nsl = spec.harm_slope if opt.harm_slope is None else opt.harm_slope
    lut_x, lut_y, lut_hi = None, None, None
    if A:
        lut_x = np.linspace(-np.pi, np.pi, 8192, endpoint=False)
        kk = np.arange(1, opt.harm_kmax + 1)
        ak = A * kk.astype(float) ** -nsl
        ksplit = 8 * spec.blades                      # the hover fit sees blade harmonics 1..8
        hi = kk > ksplit
        hroll_ = spec.harm_hf_roll if opt.harm_hf_roll is None else opt.harm_hf_roll
        ak[hi] *= (kk[hi] / ksplit) ** (-hroll_ / 20.0 / np.log10(2.0))
        lut_y = -(ak[~hi, None] * np.cos(kk[~hi, None] * lut_x[None, :])).sum(0)
        lut_hi = -(ak[hi, None] * np.cos(kk[hi, None] * lut_x[None, :])).sum(0)
    truth["harm_amp"], truth["harm_slope"] = A, nsl
    lmod = spec.load_mod if opt.load_mod is None else opt.load_mod
    hroll = spec.harm_hf_roll if opt.harm_hf_roll is None else opt.harm_hf_roll
    hjit = spec.harm_hf_jitter if opt.harm_hf_jitter is None else opt.harm_hf_jitter
    hmod = spec.harm_hf_mod if opt.harm_hf_mod is None else opt.harm_hf_mod
    truth.update({"harm_hf_roll": hroll, "harm_hf_jitter": hjit, "harm_hf_mod": hmod})
    truth.update({k_: getattr(opt, k_) for k_ in ("rpm_jitter", "rpm_common", "attitude_jitter", "wander", "load_mod_common")})
    truth["load_mod"] = lmod
    turb_rms = spec.turbulence if opt.turbulence is None else opt.turbulence
    tf = spec.turb_fwd if opt.turb_fwd is None else opt.turb_fwd
    turb_rms *= 1.0 + (tf - 1.0) * min(path.speed / 15.0, 1.0)
    truth["turb_fwd"] = tf
    truth["turbulence"] = turb_rms

    jit = opt.rpm_jitter if spec.rpm_jitter is None else spec.rpm_jitter
    e_common = _lowpass_noise(rng, n, fsr, 0, opt.rpm_band, jit) if opt.rpm_common else 0.0
    m_common = _slow_interp(rng, n, fsr, opt.load_mod_band, 1.0) if lmod and opt.load_mod_common else 0.0
    ax_t = Rt[:, :, 2] if Rt is not None else axis[None, :]
    for k in range(spec.n_rotors):
        hub_body = hubs[k]
        front = (R @ hub_body) @ (R @ np.array([1.0, 0, 0]))
        tk = -trim if front > 0 else trim
        spread = spec.rpm_spread if opt.rpm_spread is None else opt.rpm_spread
        e = _lowpass_noise(rng, n, fsr, 0, opt.rpm_band, jit)
        if opt.rpm_common:
            e = np.sqrt(1 - opt.rpm_common) * e + np.sqrt(opt.rpm_common) * e_common
        env = 1.0
        if lmod:
            g = _slow_interp(rng, n, fsr, opt.load_mod_band, 1.0)
            g = np.sqrt(1 - opt.load_mod_common) * g + np.sqrt(opt.load_mod_common) * m_common
            env = np.clip(1.0 + lmod * g, 0.0, None)
        omega = loads.omega * (1.0 + tk + spread * rng.standard_normal() + e)
        truth["rpm"].append(float(omega.mean() * 60 / (2 * np.pi)))
        truth["bpf_hz"].append(float(omega.mean() * spec.blades / (2 * np.pi)))
        psi0 = rng.uniform(0, 2 * np.pi)
        psi_k = psi0 + spins[k] * np.cumsum(omega) * dt
        hub = P + (Rt @ hub_body if Rt is not None else (R @ hub_body)[None, :])
        arm_dir = np.arctan2(-hub_body[1], -hub_body[0])          # from the hub toward the body centre
        for b in range(spec.blades):
            psi = psi_k + 2 * np.pi * b / spec.blades
            turb = _lowpass_noise(rng, n, fsr, opt.turb_band[0], opt.turb_band[1], turb_rms)
            turb = (turb + _lowpass_noise(rng, n, fsr, opt.self_band[0], opt.self_band[1], opt.selfnoise)) * env
            cp, sp_ = np.cos(psi), np.sin(psi)
            e1, e2 = (Rt[:, :, 0], Rt[:, :, 1]) if Rt is not None else (R[:, 0][None, :], R[:, 1][None, :])
            radial = cp[:, None] * e1 + sp_[:, None] * e2
            tang = spins[k] * (-sp_[:, None] * e1 + cp[:, None] * e2)
            dpsi = np.angle(np.exp(1j * (psi - arm_dir)))
            dist = np.interp(dpsi, lut_x, lut_y, period=2 * np.pi) if lut_y is not None else 0.0
            if lut_hi is not None:
                ph = dpsi + (_lowpass_noise(rng, n, fsr, 0, opt.harm_hf_jitter_band, hjit) if hjit else 0.0)
                dh = np.interp(ph, lut_x, lut_hi, period=2 * np.pi)
                if hmod:
                    dh = dh * np.exp(_lowpass_noise(rng, n, fsr, 0, opt.harm_hf_mod_band, hmod) - hmod ** 2)
                dist = dist + dh
            for i, r_i in enumerate(loads.stations):
                pos = hub + r_i * radial
                vel = np.gradient(pos, dt, axis=0)
                vip = vel - ((vel * ax_t).sum(1)[:, None] * ax_t if Rt is not None else np.outer(vel @ axis, axis))
                q = (vip ** 2).sum(1) / ((loads.omega * r_i) ** 2 + V_ip2)
                sigma = spec.arm_width / (2 * r_i)
                # steady + periodic loading scale with dynamic pressure q ~ U^2; a gust w' changes the
                # angle of attack by w'/U, so the turbulent load scales with U * w' ~ sqrt(q)
                scale = q * (1.0 - opt.arm_depth * np.exp(-0.5 * (dpsi / sigma) ** 2) + dist * env) + np.sqrt(q) * turb
                force = (-loads.dT[i] * scale)[:, None] * (ax_t if Rt is not None else axis[None, :]) + (loads.dD[i] * scale)[:, None] * tang
                vol = loads.dV[i] if opt.thickness else 0.0
                for m in range(n_m):
                    g = observe(tau, pos, vel, force, vol, mics[m], c, rho, t_grid)
                    for key, val in zip(("G1", "G2", "G3"), g):
                        acc[key][m] += val
                    if opt.ground:
                        img = mics[m] * np.array([1.0, 1.0, -1.0])
                        g = observe(tau, pos, vel, force, vol, img, c, rho, t_grid)
                        for key, val in zip(("I1", "I2", "I3"), g):
                            acc[key][m] += val
        progress(f"  rotor {k + 1}/{spec.n_rotors} done")

    # pressures, absorption, decimation
    out = []
    t_mid = t_grid
    for m in range(n_m):
        pd_ = pressure(acc["G1"][m], acc["G2"][m], acc["G3"][m] if opt.thickness else 0.0, dt, c, rho)
        if opt.absorption:
            pd_ = _absorb(pd_, fsr, air, _range_at_reception(path, mics[m], t_mid, c))
        p = pd_
        if opt.ground:
            img = mics[m] * np.array([1.0, 1.0, -1.0])
            pi_ = pressure(acc["I1"][m], acc["I2"][m], acc["I3"][m] if opt.thickness else 0.0, dt, c, rho)
            if opt.absorption:
                pi_ = _absorb(pi_, fsr, air, _range_at_reception(path, img, t_mid, c))
            p = p + opt.ground * pi_
        out.append(resample_poly(p, opt.fs, fsr))
    # ground truth at 100 Hz of reception time (mic 0 and every mic's emission geometry)
    tt = np.arange(t_start, t_start + duration, 0.01)
    te = [_emission_time(path, mics[m], tt, c) for m in range(n_m)]
    truth.update({"t": tt, "pos_at_t": path.pos(tt), "emission_t": np.array(te),
                  "range_m": np.array([np.linalg.norm(path.pos(te[m]) - mics[m], axis=1) for m in range(n_m)]),
                  "mics": mics, "speed": path.speed, "c": c})
    return Result(np.array(out), opt.fs, t_start, truth)


def _emission_time(path, x, t, c, it=20):
    te = t.copy()
    for _ in range(it):                       # fixed point: t_e = t - |x - y(t_e)| / c
        te = t - np.linalg.norm(path.pos(te) - x[None, :], axis=1) / c
    return te


def _range_at_reception(path, x, t, c):
    te = _emission_time(path, x, t[:: 256], c)
    r = np.linalg.norm(path.pos(te) - x[None, :], axis=1)
    return np.interp(np.arange(len(t)), np.arange(0, len(t), 256)[: len(r)], r)


def _absorb(p, fs, air, rng_m, nfft=4096):
    """Time-varying ISO 9613-1 absorption: STFT, gain 10^(-alpha(f) r(t) / 20), overlap-add."""
    hop = nfft // 4
    w = np.hanning(nfft + 1)[:-1]
    f = np.fft.rfftfreq(nfft, 1.0 / fs)
    alpha = air.absorption_db_per_m(f)
    pad = np.concatenate([np.zeros(nfft), p, np.zeros(nfft)])
    out = np.zeros_like(pad)
    norm = np.zeros_like(pad)
    for s in range(0, len(pad) - nfft, hop):
        mid = min(max(s + nfft // 2 - nfft, 0), len(p) - 1)
        g = 10 ** (-alpha * rng_m[mid] / 20.0)
        seg = np.fft.irfft(np.fft.rfft(pad[s:s + nfft] * w) * g, nfft)
        out[s:s + nfft] += seg * w
        norm[s:s + nfft] += w ** 2
    return (out / np.maximum(norm, 1e-12))[nfft:nfft + len(p)]
