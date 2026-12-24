r"""
da_gen_prop.py - generator stage PROPAGATION: air, sound radiation and propagation to the mics.

  Air                 ISO 9613-1 air properties and absorption
  observe, pressure   compact FW-H (Farassat formulation 1) in retarded time: delay,
                      Doppler, 1/r spreading, convective amplification
  image_mic           ground reflection by an image receiver (mirrored in z = 0)
  Refraction          upwind / sunny-day shadow zone, engineering model (uncertainty band), v1.7
  Turbulence          scintillation and loss of coherence (direct / ground path, mic / mic), v1.7
  spherical_reflection  frequency-dependent ground (Delany-Bazley impedance, spherical-wave
                      reflection coefficient with the ground wave), v1.7
  mic_pressure        sums the direct and reflected paths for one mic, applies the
                      time-varying air absorption, decimates to the output rate
Part of the generator (da_gen_*); see architecture.md.
"""
import numpy as np
from scipy.signal import resample_poly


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



def image_mic(x):
    """Receiver mirrored in the ground plane z = 0 (image-source ground reflection)."""
    return x * np.array([1.0, 1.0, -1.0])


def ground_impedance(f, sigma_kpa):
    """Normalised surface impedance, Delany-Bazley (1970), flow resistivity sigma in kPa s / m^2
    (e^{-i w t} convention). Grass ~ 150-300, packed earth ~ 2000, asphalt ~ 20000+."""
    x = np.maximum(f, 1.0) / sigma_kpa
    return 1.0 + 9.08 * x ** -0.75 + 1j * 11.9 * x ** -0.73


def spherical_reflection(f, r2, cos_t, sigma_kpa, c):
    """Spherical-wave reflection coefficient Q = Rp + (1 - Rp) F(w) of a locally reacting ground
    (Rudnick / Attenborough): plane-wave coefficient plus the ground-wave term. r2: image path
    length, cos_t: cosine of the incidence angle from the normal = (z_s + z_r) / r2.
    Returned in numpy's e^{+i w t} convention (conjugate), ready to multiply an rfft spectrum."""
    from scipy.special import wofz
    beta = 1.0 / ground_impedance(f, sigma_kpa)
    rp = (cos_t - beta) / (cos_t + beta)
    k = 2 * np.pi * np.maximum(f, 1.0) / c
    w = np.sqrt(0.5j * k * r2) * (cos_t + beta)
    F = 1.0 + 1j * np.sqrt(np.pi) * w * wofz(w)
    q = rp + (1.0 - rp) * F
    return np.conj(q)


class Turbulence:
    """Atmospheric turbulence along each path (v1.7), Gaussian turbulence model (Daigle; Salomons,
    Computational Atmospheric Acoustics, ch. 8): refractive-index variance mu2, outer scale L,
    frozen eddies carried across the paths at speed v (time scale L / v).
      phase      a travel-time fluctuation per path, var = sqrt(pi) mu2 R L / c^2 (the same for all
                 frequencies, so it de-correlates the direct and ground paths and the array mics
                 above a frequency that falls with range)
      amplitude  log-amplitude chi(f, t) per path, var = 0.5 sqrt(pi) mu2 k^2 R L D / (1 + D),
                 D = R / (k L^2), saturating at 0.4 (Rayleigh fading); E|gain|^2 = 1
    Points of the field: each mic (direct path) and the foot of each mic (ground path); their
    correlation is exp(-(separation / L)^2). Own random generator: the scene's other draws stay."""
    F_NODES = 50.0 * 2.0 ** (np.arange(16) / 2.0)

    def __init__(self, mics, duration_s, opt, n_paths=2, dt_s=0.02):
        self.mu2, self.L, self.dt = opt.turb_mu2, opt.turb_L, dt_s
        rng = np.random.default_rng([int(opt.seed) & 0xFFFFFFFF, 0x7A3B])
        pts = [m for m in mics]
        if n_paths == 2:
            pts += [m * np.array([1.0, 1.0, 0.0]) for m in mics]
        pts = np.array(pts)
        d2 = ((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1)
        C = np.exp(-d2 / self.L ** 2) + 1e-9 * np.eye(len(pts))
        Lc = np.linalg.cholesky(C)
        n_t = int(np.ceil(duration_s / dt_s)) + 3
        a = np.exp(-dt_s * opt.turb_v / self.L)
        nf = len(self.F_NODES)

        def process(n_ch):
            w = rng.standard_normal((n_t, n_ch, len(pts)))
            x = np.empty_like(w)
            x[0] = w[0]
            for i in range(1, n_t):
                x[i] = a * x[i - 1] + np.sqrt(1 - a * a) * w[i]
            return np.einsum("pq,tcq->tcp", Lc, x)                # (t, ch, point)

        self.tau_u = process(1)[:, 0, :]                          # unit travel-time process
        chi = process(nf)
        sm = chi.copy()
        sm[:, 1:-1] = (0.25 * chi[:, :-2] + 0.5 * chi[:, 1:-1] + 0.25 * chi[:, 2:]) / np.sqrt(0.375)
        self.chi_u = sm                                           # unit variance at every node
        self.n_m = len(mics)

    def gain(self, point, t_s, f, r, c):
        """Complex gain (rfft convention) at time t_s for path point index, range r."""
        i = min(int(t_s / self.dt), len(self.tau_u) - 1)
        phi2 = np.sqrt(np.pi) * self.mu2 * r * self.L                # (c dtau)^2 variance, m^2
        dtau = self.tau_u[i, point] * np.sqrt(phi2) / c
        ff = np.maximum(f, 1.0)
        kf = 2 * np.pi * ff / c
        D = r / (kf * self.L ** 2)
        x = 0.5 * phi2 * kf ** 2 * D / (1 + D)
        s2 = 0.4 * (1 - np.exp(-x / 0.4))
        pos = np.clip(np.interp(np.log(ff), np.log(self.F_NODES), np.arange(len(self.F_NODES))), 0, len(self.F_NODES) - 1)
        i0 = np.minimum(pos.astype(int), len(self.F_NODES) - 2)
        w = pos - i0
        u = self.chi_u[i, :, point]
        unit = (1 - w) * u[i0] + w * u[i0 + 1]
        unit /= np.sqrt((1 - w) ** 2 + w ** 2 + 2 * w * (1 - w) * 0.667)   # adjacent nodes correlate ~0.67
        chi = unit * np.sqrt(s2) - s2                                        # E exp(2 chi) = 1
        return np.exp(chi - 2j * np.pi * f * dtau)


class Refraction:
    """Upward refraction (upwind, or a sunny-day temperature lapse) as an engineering model (v1.7):
    effective sound speed c(z) = c0 + b ln(z / z0), b = b_T + b_w cos(angle between the wind and
    the propagation), b_w = u* / kappa from the wind at 10 m (log profile). For b < 0 the ray that
    grazes the ground marks the shadow boundary, at horizontal distance
        d_s = x(h_s) + x(h_r),  x(h) = z0 sqrt(c0 / (2 |b|)) integral_0^ln(h/z0) e^u u^-1/2 du.
    Receivers beyond d_s get an excess attenuation growing with depth into the shadow and with
    frequency, A = A_max(f) (1 - exp(-(d / d_s - 0.9) / 0.4)), A_max = 25 (1 - exp(-f / 500)) dB
    (shadow-zone measurements, Wiener and Keast 1959; capped by turbulent scattering). b > 0
    (downwind, night inversion) is left at 0 dB. This is an uncertainty band, not a solved field."""

    def __init__(self, opt, c0):
        self.c0, self.z0 = c0, opt.refr_z0
        self.bw = opt.refr_wind / np.log(10.0 / opt.refr_z0)                  # u* / kappa
        self.bt = opt.refr_temp_b
        a = np.deg2rad(opt.refr_wind_dir_deg)
        self.wdir = np.array([np.cos(a), np.sin(a)])

    def _x(self, h, b):
        U = np.log(max(h, 1.01 * self.z0) / self.z0)
        u = np.linspace(0, U, 400)[1:]
        integ = 2 * np.sqrt(u[0]) + np.trapezoid(np.exp(u) / np.sqrt(u), u)
        return self.z0 * np.sqrt(self.c0 / (2 * abs(b))) * integ

    def shadow_distance(self, src, rcv):
        d = np.asarray(rcv[:2] - src[:2], float)
        dist = np.linalg.norm(d)
        cosw = (d @ self.wdir) / dist if dist > 0 else 0.0
        b = self.bt + self.bw * cosw
        if b >= -1e-6:
            return np.inf, dist
        return self._x(src[2], b) + self._x(rcv[2], b), dist

    def gain(self, src, rcv, f):
        ds, d = self.shadow_distance(src, rcv)
        if not np.isfinite(ds) or d < 0.9 * ds:
            return 1.0
        A = 25.0 * (1 - np.exp(-f / 500.0)) * (1 - np.exp(-(d / ds - 0.9) / 0.4))
        return 10 ** (-A / 20)


def mic_pressure(acc, m, mics, path, air, opt, dt, turb=None):
    """Pressure at mic m (Pa, at opt.fs): direct path + reflected path, each with ISO 9613-1
    absorption over its own range, from the accumulated FW-H brackets. Reflection: opt.ground
    (a constant coefficient) or, when opt.ground_sigma is set (v1.7), the spherical-wave
    reflection coefficient of a ground with that flow resistivity, following the geometry in time."""
    c, rho, fsr = air.c, air.rho, opt.fs_src
    t_mid = acc["t_grid"]
    pd_ = pressure(acc["G1"][m], acc["G2"][m], acc["G3"][m] if opt.thickness else 0.0, dt, c, rho)
    if turb is not None:
        rd = _range_at_reception(path, mics[m], t_mid, c)
        pd_ = _absorb(pd_, fsr, air, rd if opt.absorption else np.zeros_like(rd), turb=(turb, m, rd, t_mid))
    elif opt.absorption:
        pd_ = _absorb(pd_, fsr, air, _range_at_reception(path, mics[m], t_mid, c))
    p = pd_
    if opt.ground:
        img = image_mic(mics[m])
        pi_ = pressure(acc["I1"][m], acc["I2"][m], acc["I3"][m] if opt.thickness else 0.0, dt, c, rho)
        if getattr(opt, "ground_sigma", None):
            r2, cos_t = _image_geometry(path, img, t_mid, c)
            pi_ = _absorb(pi_, fsr, air, r2 if opt.absorption else np.zeros_like(r2),
                          ground=(r2, cos_t, opt.ground_sigma),
                          turb=(turb, turb.n_m + m, r2, t_mid) if turb is not None else None)
            p = p + pi_
        else:
            if turb is not None:
                r2 = _range_at_reception(path, img, t_mid, c)
                pi_ = _absorb(pi_, fsr, air, r2 if opt.absorption else np.zeros_like(r2),
                              turb=(turb, turb.n_m + m, r2, t_mid))
            elif opt.absorption:
                pi_ = _absorb(pi_, fsr, air, _range_at_reception(path, img, t_mid, c))
            p = p + opt.ground * pi_
    if getattr(opt, "refr_wind", 0.0) or getattr(opt, "refr_temp_b", 0.0):
        p = _refract(p, fsr, path, mics[m], t_mid, c, Refraction(opt, c))
    return resample_poly(p, opt.fs, fsr)


def _emission_time(path, x, t, c, it=20):
    te = t.copy()
    for _ in range(it):                       # fixed point: t_e = t - |x - y(t_e)| / c
        te = t - np.linalg.norm(path.pos(te) - x[None, :], axis=1) / c
    return te


def _range_at_reception(path, x, t, c):
    te = _emission_time(path, x, t[:: 256], c)
    r = np.linalg.norm(path.pos(te) - x[None, :], axis=1)
    return np.interp(np.arange(len(t)), np.arange(0, len(t), 256)[: len(r)], r)


def _refract(p, fs, path, x, t, c, refr, nfft=4096):
    """Time-varying shadow-zone attenuation (Refraction) on the received pressure."""
    hop = nfft // 4
    w = np.hanning(nfft + 1)[:-1]
    f = np.fft.rfftfreq(nfft, 1.0 / fs)
    te = _emission_time(path, x, t[::256], c)
    ys = path.pos(te)
    pad = np.concatenate([np.zeros(nfft), p, np.zeros(nfft)])
    out, norm = np.zeros_like(pad), np.zeros_like(pad)
    for s in range(0, len(pad) - nfft, hop):
        mid = min(max(s + nfft // 2 - nfft, 0), len(p) - 1)
        g = refr.gain(ys[min(mid // 256, len(ys) - 1)], x, f)
        seg = np.fft.irfft(np.fft.rfft(pad[s:s + nfft] * w) * g, nfft)
        out[s:s + nfft] += seg * w
        norm[s:s + nfft] += w ** 2
    return (out / np.maximum(norm, 1e-12))[nfft:nfft + len(p)]


def _image_geometry(path, img, t, c):
    """Image path length and incidence cosine at reception time t (image receiver img, z < 0)."""
    te = _emission_time(path, img, t[:: 256], c)
    y = path.pos(te)
    r = np.linalg.norm(y - img[None, :], axis=1)
    ct = np.clip((y[:, 2] - img[2]) / r, 1e-3, 1.0)
    idx = np.arange(0, len(t), 256)[: len(r)]
    k = np.arange(len(t))
    return np.interp(k, idx, r), np.interp(k, idx, ct)


def _absorb(p, fs, air, rng_m, nfft=4096, ground=None, turb=None):
    """Time-varying ISO 9613-1 absorption: STFT, gain 10^(-alpha(f) r(t) / 20), overlap-add.
    ground = (r2(t), cos_t(t), sigma_kpa): also the spherical-wave ground reflection.
    turb = (Turbulence, point, r(t), t_grid): also the turbulence gain of that path."""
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
        if ground is not None:
            g = g * spherical_reflection(f, ground[0][mid], ground[1][mid], ground[2], air.c)
        if turb is not None:
            T, pt, rr, tg = turb
            g = g * T.gain(pt, tg[mid] - tg[0], f, rr[mid], air.c)
        seg = np.fft.irfft(np.fft.rfft(pad[s:s + nfft] * w) * g, nfft)
        out[s:s + nfft] += seg * w
        norm[s:s + nfft] += w ** 2
    return (out / np.maximum(norm, 1e-12))[nfft:nfft + len(p)]
