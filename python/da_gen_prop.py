r"""
da_gen_prop.py - generator stage PROPAGATION: air, sound radiation and propagation to the mics.

  Air                 ISO 9613-1 air properties and absorption
  observe, pressure   compact FW-H (Farassat formulation 1) in retarded time: delay,
                      Doppler, 1/r spreading, convective amplification
  image_mic           ground reflection by an image receiver (mirrored in z = 0)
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


def mic_pressure(acc, m, mics, path, air, opt, dt):
    """Pressure at mic m (Pa, at opt.fs): direct path + opt.ground x reflected path, each with
    ISO 9613-1 absorption over its own range, from the accumulated FW-H brackets."""
    c, rho, fsr = air.c, air.rho, opt.fs_src
    t_mid = acc["t_grid"]
    pd_ = pressure(acc["G1"][m], acc["G2"][m], acc["G3"][m] if opt.thickness else 0.0, dt, c, rho)
    if opt.absorption:
        pd_ = _absorb(pd_, fsr, air, _range_at_reception(path, mics[m], t_mid, c))
    p = pd_
    if opt.ground:
        img = image_mic(mics[m])
        pi_ = pressure(acc["I1"][m], acc["I2"][m], acc["I3"][m] if opt.thickness else 0.0, dt, c, rho)
        if opt.absorption:
            pi_ = _absorb(pi_, fsr, air, _range_at_reception(path, img, t_mid, c))
        p = p + opt.ground * pi_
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
