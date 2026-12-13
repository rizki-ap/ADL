r"""
da_det_array.py - the microphone array the detector and locator are built for.

The array is described by a device file, device/mics/<name>.json (geometry, channel
map, capsule sensitivity and noise). The default target is the miniDSP UMA-8
(device/mics/uma8.json): 7 MEMS microphones, one in the centre and six on a 43 mm
circle, recorded in its 8-channel raw mode.

This module gives the detector and the locator what they need from it:
    load_array()               the array (positions, channel map, sensitivity)
    MicArray.detector_signal() which channel(s) the detector listens to
    MicArray.mic_signals()     the microphone channels of a multichannel file, in mic order
    MicArray.to_pascal()       digital full scale -> pascals (datasheet sensitivity)
    MicArray.max_tdoa_s, .alias_hz, .pairs
    gcc_phat()                 time difference between two microphones
    srp_phat()                 direction of arrival (azimuth, elevation) on a grid

It reads only device files and WAV files - never generator parameters.

Usage (from D:\GitHub\ADL):
    python python\da_det_array.py                      # print the default array
    python python\da_det_array.py rec.wav --doa        # direction of arrival per second
"""
import argparse
import itertools
import json
import os
from dataclasses import dataclass, field

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEVICE_DIR = os.path.join(ROOT, "device", "mics")
DEFAULT_ARRAY = "uma8"
C_SOUND = 343.0


@dataclass
class MicArray:
    name: str
    positions: np.ndarray            # (n_mics, 3) m, array frame
    channels: list                   # 1-based file channel of each microphone
    channels_in_file: int
    detector_channel: int            # 1-based file channel the detector uses
    sensitivity_dbfs: float          # dBFS at 94 dB SPL, 1 kHz (None: not calibrated)
    self_noise_dba: float            # dB(A) SPL
    full_scale_db_spl: float         # None: not calibrated
    record_fs: int
    axes: np.ndarray = None          # (n_mics, 3) unit pointing directions of directional mics, or None (omni)
    pattern_power: float = 1.0       # directivity weight (0.5 (1 + cos))^power toward a direction
    info: dict = field(default_factory=dict, repr=False)

    # ---- geometry
    @property
    def n_mics(self):
        return len(self.positions)

    @property
    def pairs(self):
        return list(itertools.combinations(range(self.n_mics), 2))

    @property
    def aperture_m(self):
        return max(np.linalg.norm(self.positions[i] - self.positions[j]) for i, j in self.pairs)

    @property
    def min_spacing_m(self):
        return min(np.linalg.norm(self.positions[i] - self.positions[j]) for i, j in self.pairs)

    @property
    def max_tdoa_s(self):
        return self.aperture_m / C_SOUND

    @property
    def alias_hz(self):
        """Above this frequency the closest pair can no longer tell directions apart unambiguously."""
        return C_SOUND / (2 * self.min_spacing_m)

    @property
    def planar(self):
        return float(np.ptp(self.positions[:, 2])) < 1e-6

    def delays(self, az, el, c=C_SOUND):
        """Arrival time of each mic relative to the origin for a far source at azimuth az,
        elevation el (rad, arrays allowed). Shape (..., n_mics)."""
        u = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1)
        return -(u @ self.positions.T) / c

    # ---- signals
    def mic_signals(self, xs):
        """xs: (n_samples, n_channels) from a WAV file. Returns (n_mics, n_samples) in mic
        order. Accepts the full raw file (channels_in_file) or a file holding only the
        microphone channels in mic order (n_mics channels, e.g. simulated)."""
        xs = np.asarray(xs)
        if xs.ndim == 1:
            raise ValueError("mono signal: the locator needs the microphone channels")
        n = xs.shape[1]
        if n == self.channels_in_file:
            return np.stack([xs[:, ch - 1] for ch in self.channels])
        if n == self.n_mics:
            return xs.T.copy()
        raise ValueError(f"{n} channels; {self.name} files have {self.channels_in_file} (raw) or {self.n_mics} (mics)")

    def detector_signal(self, xs):
        """The detector listens to one microphone (the centre one on the UMA-8): averaging
        a small array is harmless for the tones but comb-filters the 2-8 kHz band."""
        xs = np.asarray(xs)
        if xs.ndim == 1 or xs.shape[1] == 1:
            return xs.reshape(-1)
        k = self.channels.index(self.detector_channel)
        return self.mic_signals(xs)[k]

    def weights(self, u):
        """Per-mic weight for unit directions u (..., 3): 1 for omni mics; for directional
        mics a cardioid-like (0.5 (1 + cos angle))^power, so a mic pointing away from a
        candidate direction (whose phase is unreliable off-axis) counts little."""
        if self.axes is None:
            return np.ones(u.shape[:-1] + (self.n_mics,))
        return np.clip(0.5 * (1 + u @ self.axes.T), 0, 1) ** self.pattern_power

    def to_pascal(self, x_fs):
        """Digital full scale (+-1) -> pascals, using the datasheet sensitivity (calibrate!)."""
        if self.sensitivity_dbfs is None:
            raise ValueError(f"{self.name}: no calibrated sensitivity in the device file")
        pa_fs = 1.0 * 10 ** (-self.sensitivity_dbfs / 20.0)      # 1 Pa = 94 dB SPL at sensitivity dBFS
        return np.asarray(x_fs) * pa_fs

    def summary(self):
        return (f"{self.name}: {self.n_mics} mics, aperture {self.aperture_m * 1000:.0f} mm, "
                f"min spacing {self.min_spacing_m * 1000:.0f} mm, max TDOA {self.max_tdoa_s * 1e6:.0f} us "
                f"({self.max_tdoa_s * 16000:.1f} samples at 16 kHz), aliasing above {self.alias_hz:.0f} Hz, "
                f"{'planar' if self.planar else '3-D'}; sensitivity {self.sensitivity_dbfs} dBFS, "
                f"self-noise {self.self_noise_dba} dB(A), full scale {self.full_scale_db_spl} dB SPL; "
                f"detector uses channel {self.detector_channel}")


def array_path(name=DEFAULT_ARRAY):
    return name if name.endswith(".json") else os.path.join(DEVICE_DIR, name + ".json")


def load_array(name=DEFAULT_ARRAY):
    with open(array_path(name)) as f:
        d = json.load(f)
    cap = d["capsule"]
    axes = None
    if all("axis_az_deg" in m for m in d["mics"]):
        az = np.deg2rad([m["axis_az_deg"] for m in d["mics"]])
        el = np.deg2rad([m.get("axis_el_deg", 0.0) for m in d["mics"]])
        axes = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], 1)
    return MicArray(axes=axes, pattern_power=float(cap.get("pattern_power", 1.0)),name=d["name"], positions=np.array([m["xyz_m"] for m in d["mics"]], float),
                    channels=[m["ch"] for m in d["mics"]], channels_in_file=d["channels_in_file"],
                    detector_channel=d["detector_channel"], sensitivity_dbfs=cap["sensitivity_dbfs_at_94db_spl"],
                    self_noise_dba=cap["self_noise_dba_spl"], full_scale_db_spl=cap["full_scale_db_spl"],
                    record_fs=d["board"]["record_fs_hz"], info=d)


# ---------------------------------------------------------------- locator baseline
def _spectra(X, fs, nfft):
    return np.fft.rfft(X, nfft, axis=-1), np.fft.rfftfreq(nfft, 1 / fs)


def gcc_phat(x1, x2, fs, max_tau=None, band=None, interp=16):
    """Delay of x2 relative to x1 (s), by the phase transform. band: (lo, hi) Hz."""
    n = len(x1) + len(x2)
    nfft = 1 << int(np.ceil(np.log2(n)))
    (X, f) = _spectra(np.stack([x1, x2]), fs, nfft)
    R = X[1] * np.conj(X[0])
    R /= np.abs(R) + 1e-15
    if band:
        R[(f < band[0]) | (f > band[1])] = 0
    cc = np.fft.irfft(R, nfft * interp)
    m = nfft * interp // 2
    if max_tau is not None:
        m = min(int(interp * fs * max_tau) + 1, m)
    cc = np.concatenate([cc[-m:], cc[:m + 1]])
    return (np.argmax(np.abs(cc)) - m) / float(interp * fs)


def srp_phat(mics, arr, fs, band=(500.0, 4000.0), az_step=2.0, el_step=3.0, el_range=(0.0, 90.0), interp=8,
             directivity=True):
    """Steered response power with phase transform over an azimuth/elevation grid,
    computed as the sum over microphone pairs of their GCC-PHAT at the pair delay of
    each direction (same result as steering the spectra, much less memory).
    mics: (n_mics, n) one block (e.g. 1 s). Returns (az_deg, el_deg, power_map, az_grid, el_grid).
    A planar array cannot tell up from down: el_range defaults to the upper half-space
    (array lying flat, looking up).
    directivity: for arrays of directional mics (device file gives each mic's axis), each
    pair's contribution to a direction is weighted by both mics' pattern toward it."""
    n = mics.shape[1]
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    X, f = _spectra(mics * np.hanning(n)[None, :], fs, nfft)
    keep = (f >= band[0]) & (f <= band[1])
    az = np.deg2rad(np.arange(0.0, 360.0, az_step))
    el = np.deg2rad(np.arange(el_range[0], el_range[1] + 1e-9, el_step))
    A, E = np.meshgrid(az, el, indexing="ij")
    tau = arr.delays(A, E)                                          # (naz, nel, n_mics)
    W = None
    if directivity and arr.axes is not None:
        u = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1)
        W = arr.weights(u)
    P = np.zeros(A.shape)
    L = nfft * interp
    for i, j in arr.pairs:
        R = X[j] * np.conj(X[i])
        R = np.where(keep, R / (np.abs(R) + 1e-15), 0)
        cc = np.fft.irfft(R, L)                                     # lag k / (fs * interp)
        lag = (tau[..., j] - tau[..., i]) * fs * interp
        k0 = np.floor(lag).astype(int)
        w = lag - k0
        c_ = (1 - w) * cc[k0 % L] + w * cc[(k0 + 1) % L]
        P += c_ if W is None else W[..., i] * W[..., j] * c_
    i, j = np.unravel_index(np.argmax(P), P.shape)
    return np.rad2deg(az[i]), np.rad2deg(el[j]), P, np.rad2deg(az), np.rad2deg(el)


def main():
    ap = argparse.ArgumentParser(description="ADL microphone array: print it, or estimate directions in a recording")
    ap.add_argument("wav", nargs="?", help="multichannel recording (raw 8-channel UMA-8 file, or mic channels only)")
    ap.add_argument("--array", default=DEFAULT_ARRAY, help="device/mics/<name>.json (default uma8)")
    ap.add_argument("--doa", action="store_true", help="SRP-PHAT direction of arrival per block")
    ap.add_argument("--block", type=float, default=1.0, help="s")
    ap.add_argument("--band", default="500,3900", help="Hz, SRP-PHAT band (UMA-8: keep below its ~4 kHz aliasing)")
    ap.add_argument("--az-step", type=float, default=2.0, help="deg (use ~1 for large arrays)")
    ap.add_argument("--el-step", type=float, default=3.0, help="deg")
    a = ap.parse_args()
    arr = load_array(a.array)
    print(arr.summary())
    print("  status:", arr.info.get("geometry_status", ""))
    if not a.wav:
        return
    from da_det_audio import read_wav
    from scipy.signal import resample_poly
    xs, sr, _ = read_wav(a.wav)
    m = arr.mic_signals(xs)
    fs = 16000
    if sr != fs:
        g = np.gcd(int(sr), fs)
        m = resample_poly(m, fs // g, sr // g, axis=1)
    m = m - m.mean(1, keepdims=True)
    if a.doa:
        lo, hi = (float(v) for v in a.band.split(","))
        nb = int(a.block * fs)
        for s in range(0, m.shape[1] - nb + 1, nb):
            az, el, *_ = srp_phat(m[:, s:s + nb], arr, fs, band=(lo, hi), az_step=a.az_step, el_step=a.el_step)
            print(f"  t {s / fs:6.1f} s   azimuth {az:6.1f} deg   elevation {el:5.1f} deg")


if __name__ == "__main__":
    main()
