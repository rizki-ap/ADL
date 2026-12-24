r"""
da_gen_kin.py - generator stage KINEMATICS: where the drone is, how it is oriented, how fast
its rotors turn, and where every blade element is.

  paths            Path (straight line, speed 0 = hover), flyover(), hover(), position wander;
                   Track (any way-point path: turns, climbs, speed changes), circle(), climb() (v1.7)
  flight state     for a Track: thrust vector (acceleration, gravity, drag) -> rotor axis and
                   thrust; climb rate -> inflow -> rotor speed (momentum + blade-element theory)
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

    def __getattr__(self, name):                 # vel, acc, speed_t of a Track
        if name in ("vel", "acc", "speed_t") and hasattr(self.base, name):
            return getattr(self.base, name)
        raise AttributeError(name)


def hover(x, y, height, yaw_deg=0.0):
    return Path(np.array([x, y, height], float), np.zeros(3), np.deg2rad(yaw_deg))


class Track:
    """Any flight path through way-points (v1.7): position by a cubic spline through (t_k, xyz_k),
    velocity and acceleration from its derivatives. Turns, climbs, descents and speed changes are
    flown with the rotor physics that follows from them (flight_state): thrust vector from
    acceleration, gravity and body drag sets the rotor axis and thrust; the climb rate changes the
    inflow and so the rotor speed (momentum + blade-element theory); controller activity raises the
    rpm jitter. Same interface as Path, plus vel(t), acc(t), speed_t(t)."""

    def __init__(self, t, xyz, yaw_deg=None, smooth=None):
        from scipy.interpolate import CubicSpline, make_smoothing_spline
        t = np.asarray(t, float)
        xyz = np.asarray(xyz, float)
        if smooth:                                   # noisy logs (GPS): smoothing spline per axis
            lam = None if smooth is True else smooth   # True = generalised cross-validation
            self._sp = [make_smoothing_spline(t, xyz[:, j], lam=lam) for j in range(3)]
            self._d1 = [s.derivative(1) for s in self._sp]
            self._d2 = [s.derivative(2) for s in self._sp]
        else:
            cs = CubicSpline(t, xyz, axis=0, bc_type="natural")
            self._sp, self._d1, self._d2 = [cs], [cs.derivative(1)], [cs.derivative(2)]
        self.t0, self.t1 = float(t[0]), float(t[-1])
        self.yaw = np.deg2rad(yaw_deg) if yaw_deg is not None else 0.0
        tm = np.linspace(self.t0, self.t1, 200)
        self.velocity = self.vel(tm).mean(axis=0)     # mean velocity (Path compatibility)
        self.start = self.pos(0.0)[0]                 # position at t = 0 (Path compatibility)
        self._speed_mean = float(np.mean(np.linalg.norm(self.vel(tm)[:, :2], axis=1)))

    def _eval(self, parts, t):
        t = np.clip(np.atleast_1d(np.asarray(t, float)), self.t0, self.t1)
        if len(parts) == 1:
            return parts[0](t)
        return np.stack([p(t) for p in parts], 1)

    def pos(self, t):
        return self._eval(self._sp, t)

    def vel(self, t):
        return self._eval(self._d1, t)

    def acc(self, t):
        return self._eval(self._d2, t)

    def speed_t(self, t):
        return np.linalg.norm(self.vel(t)[:, :2], axis=1)

    @property
    def speed(self):
        return self._speed_mean

    def heading(self):
        return float(np.arctan2(self.velocity[1], self.velocity[0])) if self.speed > 0.1 else self.yaw


def circle(radius, height, speed, duration, center=(0.0, 0.0), phase_deg=0.0, ccw=True, n=400):
    """Orbit at constant height and speed around center (e.g. DDL's circles around the array)."""
    t = np.linspace(-2.0, duration + 2.0, n)
    w = speed / radius * (1 if ccw else -1)
    a = np.deg2rad(phase_deg) + w * t
    xyz = np.stack([center[0] + radius * np.cos(a), center[1] + radius * np.sin(a), np.full_like(t, height)], 1)
    return Track(t, xyz)


def climb(x, y, h0, h1, rate, hold=2.0, accel=0.3 * G):
    """Hover at h0, climb or descend to h1 at a constant |rate| m/s (trapezoid speed profile,
    |accel| at the start and end), hover again; time 0 = start of the climb."""
    rate = abs(rate) * np.sign(h1 - h0)
    ta = abs(rate) / accel
    dist = abs(h1 - h0)
    if dist < abs(rate) * ta:                    # short: triangle profile
        ta = np.sqrt(dist / accel)
        rate = np.sign(rate) * accel * ta
    tc = (dist - abs(rate) * ta) / abs(rate)
    t_end = 2 * ta + tc
    t = np.arange(-hold - 2.0, t_end + hold + 2.0 + 1e-9, 0.05)
    v = np.interp(t, [0, ta, ta + tc, t_end], [0, rate, rate, 0], left=0, right=0)
    z = h0 + np.concatenate([[0], np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(t))])
    return Track(t, np.stack([np.full_like(t, x), np.full_like(t, y), z], 1))


# ---------------------------------------------------------------- flight state of a Track
_DESCENT_FIT = (-1.125, -1.372, -1.718, -0.655)   # Leishman, Principles of Helicopter Aerodynamics, eq. 2.159
_LIFT_SLOPE = 5.73                                  # 1/rad


def induced_velocity(Vc, vh):
    """Momentum theory with the empirical vortex-ring fit: induced velocity for climb rate Vc (> 0 climb)
    and hover inflow vh (arrays)."""
    Vc, vh = np.broadcast_arrays(np.asarray(Vc, float), np.asarray(vh, float))
    x = Vc / vh
    vi = np.empty_like(x)
    up, lo = x >= 0, x <= -2
    mid = ~up & ~lo
    vi[up] = vh[up] * (-x[up] / 2 + np.sqrt(x[up] ** 2 / 4 + 1))
    k1, k2, k3, k4 = _DESCENT_FIT
    xm = x[mid]
    vi[mid] = vh[mid] * (1 + (k1 * xm + k2 * xm ** 2 + k3 * xm ** 3 + k4 * xm ** 4) / 1.15)
    vi[lo] = vh[lo] * (-x[lo] / 2 - np.sqrt(np.maximum(x[lo] ** 2 / 4 - 1, 0)))
    return vi


@dataclass
class FlightState:
    """Per emission-time sample (a Track only)."""
    axis: np.ndarray            # (n, 3) rotor axis = direction of the required thrust
    heading: np.ndarray         # (n,) rad
    omega: np.ndarray           # (n,) rotor speed before trim / spread / jitter
    thrust_factor: np.ndarray   # (n,) load factor on dT at the actual rotor speed (C_T(lambda) / C_T0)
    drag_factor: np.ndarray     # (n,) load factor on dD (torque incl. climb power) at the actual rotor speed
    speed: np.ndarray           # (n,) horizontal speed
    climb: np.ndarray           # (n,) vertical speed
    activity: np.ndarray        # (n,) controller activity (|a| / g and climb / hover inflow)


def vrs_loss(Vc, vh, v_hor, opt):
    """Empirical thrust loss at fixed rotor speed in the vortex-ring state (descent near the hover
    inflow; blown away by horizontal speed). Fitted on the WSU Air 3 descents (v1.7)."""
    x, mu = Vc / vh, v_hor / vh
    return opt.vrs_loss * np.exp(-((x - opt.vrs_x) / opt.vrs_w) ** 2) * np.exp(-(mu / opt.vrs_mu) ** 2)


def flight_state(spec, air, path, tau, loads, opt=None, dec=64):
    """Thrust, axis, rotor speed and load factors along a Track (v1.7)."""
    climb_gain = getattr(opt, "climb_gain", 1.0)
    ts = tau[::dec] if len(tau) > dec else tau
    ts = np.append(ts, tau[-1]) if ts[-1] != tau[-1] else ts
    v, a = path.vel(ts), path.acc(ts)
    vmag = np.linalg.norm(v, axis=1)
    Tvec = spec.mass * (a + np.array([0.0, 0.0, G])) + 0.5 * air.rho * spec.cda * vmag[:, None] * v
    Ttot = np.linalg.norm(Tvec, axis=1)
    axis = Tvec / Ttot[:, None]
    T = Ttot / spec.n_rotors
    A, R = spec.area(), spec.radius
    sp_h = np.linalg.norm(v[:, :2], axis=1)
    # heading: the flight direction when moving, the yaw when hovering, blended smoothly with speed
    # and yawing no faster than a real drone (low-pass, ~1 s): no jumps of the rotor positions
    wgt = np.clip((sp_h - 0.3) / 1.2, 0.0, 1.0)
    hv = wgt[:, None] * v[:, :2] / np.maximum(sp_h, 1e-9)[:, None] + (1 - wgt[:, None]) * np.array([np.cos(path.yaw), np.sin(path.yaw)])
    heading = np.unwrap(np.arctan2(hv[:, 1], hv[:, 0]))
    if len(ts) > 8:
        dts = float(np.median(np.diff(ts)))
        a1 = np.exp(-dts / 0.7)
        for _ in range(2):                          # forward-backward first-order low-pass
            for i in range(1, len(heading)):
                heading[i] = a1 * heading[i - 1] + (1 - a1) * heading[i]
            heading = heading[::-1].copy()
    # level flight at the local speed (the v1.6 model, constant C_T): reference rotor speed
    tilt_lvl = np.arctan2(0.5 * air.rho * sp_h ** 2 * spec.cda, spec.mass * G)
    T_lvl = spec.mass * G / (spec.n_rotors * np.cos(tilt_lvl))
    om_lvl = np.sqrt(T_lvl / (spec.ct * air.rho * A)) / R
    lam0 = np.sqrt(T_lvl / (2 * air.rho * A)) / (om_lvl * R)
    # climb: blade-element C_T(lambda) = C_T0 + sigma a / 4 (lambda0 - lambda), momentum inflow
    Vc = v[:, 2]
    vh = np.sqrt(T / (2 * air.rho * A))
    vi = induced_velocity(Vc, vh)
    # T / (rho A) = C_T(lambda) W^2 with W = Omega R, C_T = C_T0 + s (lambda0 - (Vc + vi) / W):
    # a W^2 - b W - c = 0 (closed form; vi from momentum theory does not depend on Omega)
    # climb_gain: effective share of the blade-element slope (twist, tip loss; fitted on WSU climbs)
    s_ = climb_gain * spec.solidity() * _LIFT_SLOPE / 4
    loss = vrs_loss(Vc, vh, sp_h, opt) if opt is not None else 0.0
    qa = spec.ct + s_ * lam0
    qb = s_ * (Vc + vi)
    qc = T / (air.rho * A) / (1.0 - loss)
    om = (qb + np.sqrt(qb ** 2 + 4 * qa * qc)) / (2 * qa) / R
    P0 = spec.solidity() * spec.cd0 / 8 * air.rho * A * (om * R) ** 3
    Q = (spec.kappa * T * vi + T * Vc + P0) / om
    r2 = (om / loads.omega) ** 2
    th_f = (T / loads.thrust) / r2
    dr_f = np.maximum(Q / loads.torque, 0.05) / r2
    act = np.sqrt((np.linalg.norm(a, axis=1) / G) ** 2 + (Vc / vh) ** 2) + 5.0 * loss
    idx = np.arange(len(tau))
    k = np.minimum(idx // dec, len(ts) - 1).astype(float) + (idx % dec) / dec
    k = np.minimum(k, len(ts) - 1)
    xi = np.arange(len(ts))
    I = lambda y: np.interp(k, xi, y)  # noqa: E731
    ax = np.stack([I(axis[:, j]) for j in range(3)], 1)
    ax /= np.linalg.norm(ax, axis=1)[:, None]
    return FlightState(ax, I(heading), I(om), I(th_f), I(dr_f), I(sp_h), I(Vc), I(act))


def rotations(axis, heading):
    """Body rotations (n, 3, 3): z = rotor axis, x = heading direction made orthogonal to it."""
    h = np.stack([np.cos(heading), np.sin(heading), np.zeros_like(heading)], 1)
    x = h - (h * axis).sum(1)[:, None] * axis
    x /= np.linalg.norm(x, axis=1)[:, None]
    y = np.cross(axis, x)
    return np.stack([x, y, axis], 2)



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
    state: object = None        # FlightState of a Track (v1.7), else None

    def ax_t(self):
        return self.Rt[:, :, 2] if self.Rt is not None else self.axis[None, :]

    def frame_x_y(self):
        """Body x and y axes, per sample (n, 3) or broadcastable (1, 3)."""
        if self.Rt is not None:
            return self.Rt[:, :, 0], self.Rt[:, :, 1]
        return self.R[:, 0][None, :], self.R[:, 1][None, :]


def attitude(path, loads, opt, rng, tau, fsr, state=None):
    """Body attitude and position over the emission grid. Random draws (fixed order):
    position wander (x, y, z), then roll and pitch wobble. state: FlightState of a Track."""
    n, dt = len(tau), 1.0 / fsr
    if state is None:
        R = _rot_z(path.heading()) @ _rot_y(loads.tilt)
        axis = R @ np.array([0.0, 0.0, 1.0])
        V = np.tile(path.velocity, (n, 1))
        v_ip = V - np.outer(V @ axis, axis)
        V_ip2 = float((v_ip[0] ** 2).sum())
        Rs = None
    else:
        Rs = rotations(state.axis, state.heading)
        R = Rs[n // 2]
        axis = R[:, 2]
        V = path.vel(tau[:: 64])
        ax = state.axis[:: 64][: len(V)]
        v_ip = V - (V * ax).sum(1)[:, None] * ax
        V_ip2 = float(np.mean((v_ip ** 2).sum(1)))
    if opt.wander:
        dec = 64                                               # make the slow processes at fsr / 64
        nw = n // dec + 2
        W = np.stack([_slow_noise(rng, nw, fsr // dec, opt.wander_band, opt.wander) for _ in range(3)], 1)
        tw = tau[0] + np.arange(nw) * dec * dt
        path = _Wandered(path, tw, W)
    P = path.pos(tau)
    Rt = Rs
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
        Rt = np.einsum("ij,njk->nik", R, Wb) if Rs is None else np.einsum("nij,njk->nik", Rs, Wb)
    return Attitude(path, P, R, Rt, axis, V_ip2, state)


def trim_split(opt, path, state=None):
    """Rear-minus-front rpm split / 2 in forward flight (pitch-moment balance); per sample on a Track."""
    if opt.trim is not None:
        return opt.trim
    if state is not None:
        return 0.02 * np.minimum(state.speed / 10.0, 1.5)
    return 0.02 * min(path.speed / 10.0, 1.5)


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
    if att.state is not None:                     # Track: rotor speed from the flight state; controller
        st = att.state                            # activity (accelerations, climb) raises the rpm jitter
        g = 1.0 + opt.rpm_ctrl * st.activity
        return st.omega * (1.0 + tk + (spread * rng.standard_normal() + e) * g)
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
