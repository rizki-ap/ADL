r"""
da_gen_scene.py - generator SCENE: runs the stages for every blade element of a flight.

  kinematics (da_gen_kin) -> source (da_gen_src) -> propagation (da_gen_prop)
  at the mic positions from the sensor geometry (da_gen_array)

Pipeline for every blade element (rotor k, blade b, radial station i):

 1. kinematics   hub = drone position + R_body . hub offset;
                 element = hub + R_body . r_i (cos psi, sin psi, 0),  psi = spin * integral(Omega_k) + 2 pi b / B
                 velocity by differentiation (includes the drone's own motion)
 2. loads        steady station loads from da_gen_kin.rotor_loads, multiplied by
                   * dynamic pressure ratio |v_inplane|^2 / ((Omega r)^2 + V_inplane^2)
                     (advancing / retreating blade in forward flight, and Omega^2 for rpm changes)
                   * arm passage: 1 - d exp(-0.5 (dpsi / sigma)^2), sigma = arm_width / (2 r)
                     (the blade sweeps over the arm once per revolution)
                   * turbulence: 1 + n_b(t), band-limited random, one process per blade
                 force on the fluid = -dT * axis + dD * (direction of blade motion)
 3. sound        observe for the direct path and for the ground image
                 (observer mirrored in z = 0, reflection coefficient R_g)
 4. propagation  ISO 9613-1 air absorption, applied as a time-varying filter
                 (range of the drone at each frame); then decimation to fs

Rotor speed: Omega_k(t) = Omega_0 (1 + trim_k + e_k(t)), e_k a slow random process
(flight-controller corrections); in forward flight the rear rotors run faster
than the front ones (trim, pitch moment balance).

Random numbers: one generator per run (Options.seed), drawn in a fixed stage order:
attitude (wander, wobble) -> shared rpm and load-drift processes -> per rotor: rpm jitter,
load drift, rpm spread, start phase -> per blade: turbulence, self-noise, high-order
wander and bursts. Keep this order when changing stages (test_gen_regression.py).
Part of the generator (da_gen_*); see architecture.md.
"""
from dataclasses import dataclass, field

import numpy as np

import da_gen_kin as kin
import da_gen_prop as prop
import da_gen_src as src
from da_gen_prop import Air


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
    inplane_kbpf: int = 4       # in-plane share applies to blade-pass harmonics 1..inplane_kbpf (v1.6)
    rpm_spread: float = None    # static rpm spread between rotors; None = preset
    turbulence: float = None    # rms random loading per blade, low band; None = the preset's fitted value
    turb_band: tuple = (20.0, 600.0)   # Hz, band of the turbulence loading
    turb_fwd: float = None      # forward-flight turbulence factor at 15 m/s; None = the preset's value
    selfnoise: float = 0.0      # rms loading fluctuation per blade, high band (trailing-edge / vortex shedding proxy)
    self_band: tuple = (600.0, 6000.0)
    # high-order loading harmonics (v1.4), above the 8 blade harmonics the hover fit sees:
    harm_lo_cut: float = None     # low-order roll-in of the loading harmonics (None = preset, v1.5)
    inplane: float = None         # in-plane share of the unsteady blade load (None = preset, v1.5)
    blade_var: float = None       # blade-to-blade load difference, rms (None = preset, v1.7)
    harm_hf_fwd: float = None     # high-order harmonics in forward flight at 15 m/s re hover, dB (None = preset, v1.7)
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
    # ---- Track paths only (v1.7; straight Paths are unchanged)
    rpm_ctrl: float = 0.35      # rotor spread and rpm jitter x (1 + rpm_ctrl x controller activity),
                                # activity = sqrt((|a| / g)^2 + (climb rate / hover inflow)^2) + 5 x vrs loss
                                # (WSU climb: rotor BPFs spread +-6 % against +-4 % in hover)
    climb_gain: float = 0.75    # share of the blade-element C_T(inflow) slope (WSU Air 3: +24 % rpm in 4-9 m/s climbs)
    vrs_loss: float = 0.36      # vortex-ring thrust loss at fixed rpm: peak value, ...
    vrs_x: float = -0.9         # ... at descent rate / hover inflow, ...
    vrs_w: float = 0.6          # ... width, ...
    vrs_mu: float = 0.48        # ... suppressed by horizontal speed / hover inflow (WSU: +10 % rpm at -3 m/s)
    ground: float = 0.8         # ground reflection coefficient (None = free field)
    ground_sigma: float = None  # v1.7: flow resistivity of the ground, kPa s / m^2 (grass 200, earth 2000,
                                # asphalt 20000): frequency- and angle-dependent spherical-wave reflection
                                # in place of the constant coefficient (None = constant `ground`)
    turb_mu2: float = 0.0       # v1.7: atmospheric turbulence, refractive-index variance (0 = off; ~1e-6
                                # calm / night, 5e-6 sunny day): scintillation, direct / ground and
                                # mic / mic coherence loss (da_gen_prop.Turbulence)
    turb_L: float = 1.1         # turbulence outer scale, m
    turb_v: float = 2.0         # speed carrying the eddies across the paths, m/s (time scale L / v)
    refr_wind: float = 0.0      # v1.7: wind at 10 m for refraction, m/s (0 = off; da_gen_prop.Refraction)
    refr_wind_dir_deg: float = 0.0  # direction the wind blows toward (array frame, deg from +x)
    refr_temp_b: float = 0.0    # temperature part of c(z) = c0 + b ln(z / z0), m/s (< 0: sunny-day lapse,
                                # about -0.3 .. -1; > 0: night inversion)
    refr_z0: float = 0.05       # ground roughness length, m
    absorption: bool = True     # ISO 9613-1 air absorption
    seed: int = 0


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
    loads = loads or kin.rotor_loads(spec, air, path.speed, opt.n_stations)
    hubs, spins = spec.hub_offsets()
    fsr = opt.fs_src
    dt = 1.0 / fsr

    # kinematics: emission grid, attitude, position (wander is part of the ground truth)
    tau = kin.emission_grid(spec, path, mics, duration, t_start, c, fsr)
    n = len(tau)
    state = kin.flight_state(spec, air, path, tau, loads, opt) if hasattr(path, "vel") else None
    att = kin.attitude(path, loads, opt, rng, tau, fsr, state)
    path = att.path
    trim = kin.trim_split(opt, path, state)

    t_grid = np.arange(t_start, t_start + duration, dt)
    n_m = len(mics)
    acc = {key: [np.zeros(len(t_grid)) for _ in range(n_m)] for key in ("G1", "G2", "G3", "I1", "I2", "I3")}
    acc["t_grid"] = t_grid
    truth = {"bpf_hz": [], "rpm": [], "thrust_n": loads.thrust, "torque_nm": loads.torque,
             "track": state is not None,
             "tilt_deg": float(np.degrees(loads.tilt)), "tip_mach": loads.omega * spec.radius / c}

    # source parameters and periodic distortion tables
    sp = src.source_params(spec, opt, path.speed)
    dist = src.periodic_distortion(spec, opt, sp)
    truth["harm_amp"], truth["harm_slope"] = sp.harm_amp, sp.harm_slope
    truth.update({"harm_lo_cut": sp.harm_lo_cut, "harm_hf_roll": sp.harm_hf_roll, "harm_hf_jitter": sp.harm_hf_jitter, "harm_hf_mod": sp.harm_hf_mod})
    truth.update({k_: getattr(opt, k_) for k_ in ("rpm_jitter", "rpm_common", "attitude_jitter", "wander", "load_mod_common")})
    truth["load_mod"] = sp.load_mod
    truth["turb_fwd"] = sp.turb_fwd
    truth["inplane"] = sp.inplane
    bfac = src.blade_factors(spec, opt, sp)
    truth["turbulence"] = sp.turbulence

    jit = kin.rpm_jitter_rms(spec, opt)
    e_common = kin.rpm_common_process(rng, n, fsr, opt, jit)
    m_common = src.load_mod_common(rng, n, fsr, opt, sp)
    for k in range(spec.n_rotors):
        hub_body = hubs[k]
        e = kin.rpm_process(rng, n, fsr, opt, jit, e_common)
        env = src.load_envelope(rng, n, fsr, opt, sp, m_common)
        omega = kin.rotor_speed(rng, spec, opt, loads, att, k, trim, e)
        truth["rpm"].append(float(omega.mean() * 60 / (2 * np.pi)))
        truth["bpf_hz"].append(float(omega.mean() * spec.blades / (2 * np.pi)))
        psi_k = kin.rotor_phase(rng, spins[k], omega, dt)
        hub = kin.hub_track(att, hub_body)
        arm_dir = np.arctan2(-hub_body[1], -hub_body[0])          # from the hub toward the body centre
        for b in range(spec.blades):
            psi = psi_k + 2 * np.pi * b / spec.blades
            radial, tang = kin.blade_frame(att, psi, spins[k])
            dpsi = np.angle(np.exp(1j * (psi - arm_dir)))
            turb, d, d_ip = src.blade_unsteady(rng, n, fsr, opt, sp, dist, dpsi, env)
            for i, r_i in enumerate(loads.stations):
                pos, vel, vip = kin.station_motion(att, hub, radial, r_i, dt)
                force, vol = src.station_force(spec, opt, loads, att, i, r_i, vip, dpsi, d, env, turb, tang, sp.inplane, d_ip)
                if sp.blade_var:
                    force = force * bfac[k, b]
                for m in range(n_m):
                    g = prop.observe(tau, pos, vel, force, vol, mics[m], c, rho, t_grid)
                    for key, val in zip(("G1", "G2", "G3"), g):
                        acc[key][m] += val
                    if opt.ground:
                        g = prop.observe(tau, pos, vel, force, vol, prop.image_mic(mics[m]), c, rho, t_grid)
                        for key, val in zip(("I1", "I2", "I3"), g):
                            acc[key][m] += val
        progress(f"  rotor {k + 1}/{spec.n_rotors} done")

    # propagation to the mics: pressure, air absorption, ground reflection, decimation
    turb = (prop.Turbulence(mics, (len(acc["t_grid"]) + 1) / fsr, opt, 2 if opt.ground else 1)
            if opt.turb_mu2 else None)
    out = [prop.mic_pressure(acc, m, mics, path, air, opt, dt, turb) for m in range(n_m)]
    # ground truth at 100 Hz of reception time (mic 0 and every mic's emission geometry)
    tt = np.arange(t_start, t_start + duration, 0.01)
    te = [prop._emission_time(path, mics[m], tt, c) for m in range(n_m)]
    truth.update({"t": tt, "pos_at_t": path.pos(tt), "emission_t": np.array(te),
                  "range_m": np.array([np.linalg.norm(path.pos(te[m]) - mics[m], axis=1) for m in range(n_m)]),
                  "mics": mics, "speed": path.speed, "c": c})
    return Result(np.array(out), opt.fs, t_start, truth)
