r"""
da_gen_src.py - generator stage SOURCE: the unsteady loads (and volumes) on every blade element.

Steady loads come from the kinematics stage (rotor_loads). On top of them, each blade
element's load is multiplied by:
  * dynamic pressure ratio q = |v_inplane|^2 / ((Omega r)^2 + V_inplane^2): advancing /
    retreating blade in forward flight, and Omega^2 for rpm changes;
  * periodic distortion 1 - sum_k a_k cos(k dpsi), dpsi = blade azimuth from its arm,
    a_k = harm_amp k^-harm_slope (fitted to Salford hovers); harmonics above the 8th blade
    harmonic get an extra roll-off, a random azimuth wander (tones -> broadband) and level
    bursts (v1.4);
  * slow drift of the unsteady part per rotor (load_mod, v1.2);
plus turbulence: sqrt(q) n_b(t), band-limited random, one process per blade (a gust w'
changes the angle of attack by w'/U, so the load change scales with U w').
Force on the fluid = -dT scale axis + dD scale (direction of blade motion).
Part of the generator (da_gen_*); see architecture.md.
"""
from dataclasses import dataclass

import numpy as np

from da_gen_util import _lowpass_noise, _slow_interp


@dataclass
class SourceParams:
    """Acoustic source values for one run: drone preset, overridden by Options where set."""
    harm_amp: float
    harm_slope: float
    harm_hf_roll: float
    harm_hf_jitter: float
    harm_hf_mod: float
    load_mod: float
    turbulence: float           # effective rms (forward-flight factor applied)
    turb_fwd: float
    harm_lo_cut: float = 0.0
    inplane: float = 0.0
    blade_var: float = 0.0
    hf_gain: float = 1.0        # amplitude factor on the high-order harmonics in forward flight (v1.7)


def source_params(spec, opt, speed):
    pick = lambda name: getattr(spec, name) if getattr(opt, name) is None else getattr(opt, name)  # noqa: E731
    turb = pick("turbulence")
    tf = pick("turb_fwd")
    turb *= 1.0 + (tf - 1.0) * min(speed / 15.0, 1.0)
    return SourceParams(pick("harm_amp"), pick("harm_slope"), pick("harm_hf_roll"), pick("harm_hf_jitter"),
                        pick("harm_hf_mod"), pick("load_mod"), turb, tf, pick("harm_lo_cut"),
                        pick("inplane"), pick("blade_var"),
                        10 ** (pick("harm_hf_fwd") * min(speed / 15.0, 1.0) / 20.0))


def blade_factors(spec, opt, sp):
    """1 + blade-to-blade load difference (pitch / track error, imbalance), per rotor and blade,
    mean 1 per rotor (v1.7): breaks the B-fold symmetry, so shaft-order tones appear between the
    blade-pass harmonics. Own random generator: the scene's other draws stay."""
    if not sp.blade_var:
        return np.ones((spec.n_rotors, spec.blades))
    rng = np.random.default_rng([int(opt.seed) & 0xFFFFFFFF, 0xB1ADE])
    d = rng.standard_normal((spec.n_rotors, spec.blades))
    d -= d.mean(axis=1, keepdims=True)
    d *= sp.blade_var / max(np.sqrt((1 - 1 / spec.blades)), 1e-9)
    return 1.0 + d


@dataclass
class Distortion:
    """Periodic loading distortion vs azimuth from the arm, as lookup tables."""
    x: np.ndarray = None        # azimuth grid (rad)
    lo: np.ndarray = None       # harmonics 1 .. 8 B (seen by the hover fit)
    hi: np.ndarray = None       # harmonics above (roll-off applied)
    ip: np.ndarray = None       # low-order part (blade-pass harmonics 1 .. inplane_kbpf) that gets the in-plane share


def periodic_distortion(spec, opt, sp):
    if not sp.harm_amp:
        return Distortion()
    x = np.linspace(-np.pi, np.pi, 8192, endpoint=False)
    kk = np.arange(1, opt.harm_kmax + 1)
    ak = sp.harm_amp * kk.astype(float) ** -sp.harm_slope
    if sp.harm_lo_cut:
        ak /= 1.0 + (sp.harm_lo_cut / kk) ** 2
    ksplit = 8 * spec.blades                      # the hover fit sees blade harmonics 1..8
    hi = kk > ksplit
    ak[hi] *= (kk[hi] / ksplit) ** (-sp.harm_hf_roll / 20.0 / np.log10(2.0))
    lo_y = -(ak[~hi, None] * np.cos(kk[~hi, None] * x[None, :])).sum(0)
    hi_y = -(ak[hi, None] * np.cos(kk[hi, None] * x[None, :])).sum(0)
    low = kk <= opt.inplane_kbpf * spec.blades
    ip_y = -(ak[low, None] * np.cos(kk[low, None] * x[None, :])).sum(0) if sp.inplane else None
    return Distortion(x, lo_y, hi_y, ip_y)


def load_mod_common(rng, n, fsr, opt, sp):
    """Slow load drift shared by all rotors, or 0. One random draw."""
    return _slow_interp(rng, n, fsr, opt.load_mod_band, 1.0) if sp.load_mod and opt.load_mod_common else 0.0


def load_envelope(rng, n, fsr, opt, sp, m_common):
    """1 + slow drift of this rotor's unsteady loading (>= 0), or 1. One random draw if on."""
    if not sp.load_mod:
        return 1.0
    g = _slow_interp(rng, n, fsr, opt.load_mod_band, 1.0)
    g = np.sqrt(1 - opt.load_mod_common) * g + np.sqrt(opt.load_mod_common) * m_common
    return np.clip(1.0 + sp.load_mod * g, 0.0, None)


def blade_unsteady(rng, n, fsr, opt, sp, dist, dpsi, env):
    """Turbulence (x env), periodic distortion, and its low-order part (for the in-plane share) of one
    blade. Random draws in order: turbulence, self-noise, high-order wander, high-order bursts."""
    turb = _lowpass_noise(rng, n, fsr, opt.turb_band[0], opt.turb_band[1], sp.turbulence)
    turb = (turb + _lowpass_noise(rng, n, fsr, opt.self_band[0], opt.self_band[1], opt.selfnoise)) * env
    d = np.interp(dpsi, dist.x, dist.lo, period=2 * np.pi) if dist.lo is not None else 0.0
    if dist.hi is not None:
        ph = dpsi + (_lowpass_noise(rng, n, fsr, 0, opt.harm_hf_jitter_band, sp.harm_hf_jitter)
                     if sp.harm_hf_jitter else 0.0)
        dh = np.interp(ph, dist.x, dist.hi, period=2 * np.pi)
        if sp.harm_hf_mod:
            dh = dh * np.exp(_lowpass_noise(rng, n, fsr, 0, opt.harm_hf_mod_band, sp.harm_hf_mod) - sp.harm_hf_mod ** 2)
        if sp.hf_gain != 1.0:
            dh = dh * sp.hf_gain
        d = d + dh
    d_ip = np.interp(dpsi, dist.x, dist.ip, period=2 * np.pi) if dist.ip is not None else 0.0
    return turb, d, d_ip


def station_force(spec, opt, loads, att, i, r_i, vip, dpsi, d, env, turb, tang, sp_inplane=0.0, d_ip=0.0):
    """Force on the fluid (n, 3) and volume of blade element i."""
    q = (vip ** 2).sum(1) / ((loads.omega * r_i) ** 2 + att.V_ip2)
    sigma = spec.arm_width / (2 * r_i)
    # steady + periodic loading scale with dynamic pressure q ~ U^2; a gust w' changes the
    # angle of attack by w'/U, so the turbulent load scales with U * w' ~ sqrt(q)
    scale = q * (1.0 - opt.arm_depth * np.exp(-0.5 * (dpsi / sigma) ** 2) + d * env) + np.sqrt(q) * turb
    if att.state is None:
        force = (-loads.dT[i] * scale)[:, None] * att.ax_t() + (loads.dD[i] * scale)[:, None] * tang
    else:                                         # Track (v1.7): thrust and torque from the flight state
        st = att.state
        force = (-loads.dT[i] * scale * st.thrust_factor)[:, None] * att.ax_t() \
            + (loads.dD[i] * scale * st.drag_factor)[:, None] * tang
    if sp_inplane:
        # the arm's potential field pushes the blade sideways once per pass: an in-plane share of the
        # LOW-ORDER periodic load (blade-pass harmonics 1..inplane_kbpf), radiating toward the horizon.
        # v1.5 applied it to the whole unsteady load (turbulence, high harmonics too), which brightened
        # the sound near overhead; v1.6 keeps it to the low orders.
        force = force + (sp_inplane * loads.dT[i] * q * d_ip * env)[:, None] * tang
    vol = loads.dV[i] if opt.thickness else 0.0
    return force, vol
