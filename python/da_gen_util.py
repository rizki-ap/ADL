r"""
da_gen_util.py - generator helpers shared by the stages: band-limited random processes
and rotation matrices. Part of the generator (da_gen_*); see architecture.md.
"""
import numpy as np
from scipy.signal import butter, sosfilt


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

