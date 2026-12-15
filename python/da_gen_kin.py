r"""
da_gen_kin.py - generator stage KINEMATICS: where the drone is, how it is oriented, how fast
its rotors turn, and where every blade element is.

  paths            Path (straight line, speed 0 = hover), flyover(), hover(), position wander
  attitude         heading, forward-flight tilt (nose down), roll/pitch wobble
  rotor loads      momentum theory + blade-element profile drag -> thrust, torque, rotor speed
  rotor speeds     forward-flight trim (rear rotors faster), static spread, dynamic jitter
  blade elements   position and velocity of each radial station on its helix

The flight state feeds the source stage (da_gen_src): rotor speed and attitude set the
blade loads, so movement and sound stay physically linked.
Part of the generator (da_gen_*); see architecture.md.
"""
from dataclasses import dataclass, replace

import numpy as np

from da_gen_drone import G
from da_gen_util import _lowpass_noise, _rot_y, _rot_z, _slow_interp, _slow_noise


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



# ---------------------------------------------------------------- flight state in a simulation
def emission_grid(spec, path, mics, duration, t_start, c, fsr):
    """Uniform emission-time grid long enough for the farthest mic (direct and image)."""
    probe = path.pos(np.array([t_start - 2.0, t_start + duration]))
    r_max = max(np.linalg.norm(m - q) for m in np.vstack([mics, mics * [1, 1, -1]]) for q in probe) + 2 * spec.arm
    return np.arange(t_start - r_max / c - 0.05, t_start + duration + 0.01, 1.0 / fsr)


@dataclass
class Attitude:
    path: object                # the path actually flown (wander included: ground truth)
    P: np.ndarray               # (n, 3) body position on the emission grid
    R: np.ndarray               # (3, 3) mean body rotation (heading, forward tilt)
    Rt: np.ndarray              # (n, 3, 3) body rotation with wobble, or None
    axis: np.ndarray            # (3,) mean rotor axis
    V_ip2: float                # squared in-plane flight speed

    def ax_t(self):
        return self.Rt[:, :, 2] if self.Rt is not None else self.axis[None, :]

    def frame_x_y(self):
        """Body x and y axes, per sample (n, 3) or broadcastable (1, 3)."""
        if self.Rt is not None:
            return self.Rt[:, :, 0], self.Rt[:, :, 1]
        return self.R[:, 0][None, :], self.R[:, 1][None, :]


def attitude(path, loads, opt, rng, tau, fsr):
    """Body attitude and position over the emission grid. Random draws (fixed order):
    position wander (x, y, z), then roll and pitch wobble."""
    n, dt = len(tau), 1.0 / fsr
    R = _rot_z(path.heading()) @ _rot_y(loads.tilt)
    axis = R @ np.array([0.0, 0.0, 1.0])
    V = np.tile(path.velocity, (n, 1))
    v_ip = V - np.outer(V @ axis, axis)
    V_ip2 = float((v_ip[0] ** 2).sum())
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
    return Attitude(path, P, R, Rt, axis, V_ip2)


def trim_split(opt, path):
    """Rear-minus-front rpm split / 2 in forward flight (pitch-moment balance)."""
    return opt.trim if opt.trim is not None else 0.02 * min(path.speed / 10.0, 1.5)


def rpm_jitter_rms(spec, opt):
    return opt.rpm_jitter if spec.rpm_jitter is None else spec.rpm_jitter


def rpm_common_process(rng, n, fsr, opt, jit):
    """Rpm fluctuation shared by all rotors (thrust control), or 0. One random draw."""
    return _lowpass_noise(rng, n, fsr, 0, opt.rpm_band, jit) if opt.rpm_common else 0.0


def rpm_process(rng, n, fsr, opt, jit, e_common):
    """This rotor's relative rpm fluctuation e_k(t). One random draw."""
    e = _lowpass_noise(rng, n, fsr, 0, opt.rpm_band, jit)
    if opt.rpm_common:
        e = np.sqrt(1 - opt.rpm_common) * e + np.sqrt(opt.rpm_common) * e_common
    return e


def rotor_speed(rng, spec, opt, loads, att, k, trim, e):
    """Omega_k(t) = Omega_0 (1 + trim_k + spread_k + e_k(t)); spread_k is one random draw."""
    hubs, _ = spec.hub_offsets()
    R = att.R
    front = (R @ hubs[k]) @ (R @ np.array([1.0, 0, 0]))
    tk = -trim if front > 0 else trim
    spread = spec.rpm_spread if opt.rpm_spread is None else opt.rpm_spread
    return loads.omega * (1.0 + tk + spread * rng.standard_normal() + e)


def rotor_phase(rng, spin, omega, dt):
    """Rotor azimuth psi_k(t) from a random start (one random draw)."""
    psi0 = rng.uniform(0, 2 * np.pi)
    return psi0 + spin * np.cumsum(omega) * dt


def hub_track(att, hub_body):
    return att.P + (att.Rt @ hub_body if att.Rt is not None else (att.R @ hub_body)[None, :])


def blade_frame(att, psi, spin):
    """Unit radial and tangential (direction of motion) vectors of a blade."""
    e1, e2 = att.frame_x_y()
    cp, sp_ = np.cos(psi), np.sin(psi)
    radial = cp[:, None] * e1 + sp_[:, None] * e2
    tang = spin * (-sp_[:, None] * e1 + cp[:, None] * e2)
    return radial, tang


def station_motion(att, hub, radial, r_i, dt):
    """Position, velocity and in-plane velocity of the blade element at radius r_i."""
    pos = hub + r_i * radial
    vel = np.gradient(pos, dt, axis=0)
    if att.Rt is not None:
        ax_t = att.Rt[:, :, 2]
        vip = vel - (vel * ax_t).sum(1)[:, None] * ax_t
    else:
        vip = vel - np.outer(vel @ att.axis, att.axis)
    return pos, vel, vip
