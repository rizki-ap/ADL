r"""
da_hw_mic.py - hardware model stage MICROPHONE: sound pressure (Pa) -> capsule output (digital full scale).

Part of the hardware model (da_hw_*), between the generator and the detector (architecture.md 3).
Reads only the device file (device/mics/<name>.json, "capsule" entry) and the pressure WAV.

  sensitivity   1 Pa (94 dB SPL) -> sensitivity_dbfs_at_94db_spl; full scale = 1.0
  tolerance     per-capsule gain offset, normal, sigma = sensitivity_tolerance_db / 2 (default 1 dB)
  roll-off      1st-order high-pass at the capsule's low-frequency roll-off (lfro_hz, or "<n> Hz LFRO"
                in the response text, else 30 Hz)
  self-noise    self_noise_dba_spl (A-weighted, SPL), spectrum white above 300 Hz with a 1/f rise below
                (typical MEMS); independent per capsule
  overload      hard clip at full scale (full_scale_db_spl; MEMS PDM capsules saturate there)
Random draws come from the hardware seed only (never the generator's).
"""
import json
import os
import re
from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfilt

HERE = os.path.dirname(os.path.abspath(__file__))
DEVICE_DIR = os.path.join(os.path.dirname(HERE), "device", "mics")


@dataclass
class Capsule:
    part: str = "generic MEMS"
    sens_dbfs: float = -36.0        # dBFS at 94 dB SPL
    tol_db: float = 1.0             # +- datasheet tolerance (taken as 2 sigma)
    noise_dba: float = 25.0         # self-noise, dB(A) SPL
    full_scale_db: float = 130.0    # dB SPL at 0 dBFS
    lfro_hz: float = 30.0

    @classmethod
    def from_device(cls, name, device_dir=DEVICE_DIR):
        d = json.load(open(os.path.join(device_dir, name + ".json")))
        c = d.get("capsule", {})
        lfro = c.get("lfro_hz")
        if lfro is None:
            m = re.search(r"(\d+(?:\.\d+)?)\s*Hz\s*LFRO", c.get("response", ""))
            lfro = float(m.group(1)) if m else 30.0
        sens = c.get("sensitivity_dbfs_at_94db_spl", -36.0)
        return cls(c.get("part", "generic MEMS"), sens, c.get("sensitivity_tolerance_db", 1.0),
                   c.get("self_noise_dba_spl", 25.0), c.get("full_scale_db_spl", 94.0 - sens), float(lfro))


def a_weight_db(f):
    f = np.maximum(np.asarray(f, float), 1e-3)
    ra = (12194.0 ** 2 * f ** 4) / ((f ** 2 + 20.6 ** 2) * np.sqrt((f ** 2 + 107.7 ** 2) * (f ** 2 + 737.9 ** 2))
                                    * (f ** 2 + 12194.0 ** 2))
    return 20 * np.log10(ra) + 2.0


def self_noise(rng, n_ch, n, fs, noise_dba, sens_dbfs):
    """Capsule self-noise in full-scale units, A-weighted level noise_dba SPL."""
    nf = int(2 ** np.ceil(np.log2(max(n, 2))))
    f = np.fft.rfftfreq(nf, 1.0 / fs)
    shape = np.sqrt(1.0 + 300.0 / np.maximum(f, 1.0))           # 1/f power below ~300 Hz
    shape[0] = 0.0
    spec = (rng.standard_normal((n_ch, len(f))) + 1j * rng.standard_normal((n_ch, len(f)))) * shape
    x = np.fft.irfft(spec, nf, axis=1)[:, :n]
    wa = 10 ** (a_weight_db(f) / 20)
    p_a = np.sqrt(np.sum((shape * wa) ** 2) / np.sum(shape ** 2))  # A-weighted / unweighted rms ratio
    target_pa = 2e-5 * 10 ** (noise_dba / 20) / p_a
    x *= target_pa / (np.std(x, axis=1, keepdims=True) + 1e-30)
    return x * 10 ** (sens_dbfs / 20)


def capsule_output(p_pa, fs, cap, seed=1, noise=True, clip=True):
    """(n_ch, n) pressure in Pa -> (n_ch, n) capsule output, full scale = 1.0. Returns (x, info)."""
    p = np.atleast_2d(np.asarray(p_pa, float))
    rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, 0x4D1C])
    gain_db = rng.normal(0.0, cap.tol_db / 2.0, p.shape[0])
    x = p * (10 ** ((cap.sens_dbfs + gain_db) / 20))[:, None]
    sos = butter(1, cap.lfro_hz, "highpass", fs=fs, output="sos")
    x = sosfilt(sos, x, axis=1)
    if noise:
        x = x + self_noise(rng, p.shape[0], p.shape[1], fs, cap.noise_dba, cap.sens_dbfs)
    n_clip = int((np.abs(x) > 1.0).sum()) if clip else 0
    if clip:
        x = np.clip(x, -1.0, 1.0)
    return x, {"capsule": cap.__dict__, "gain_offset_db": gain_db.tolist(), "clipped_samples": n_clip}
