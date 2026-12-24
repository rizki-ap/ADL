r"""
da_det_beam.py - beamformed detection: the combined detector on steered beams of a microphone array.

Detector side (da_det_*): reads the multichannel audio and the device file (device/mics/<name>.json:
microphone positions, the shared hardware description), nothing from the generator.

Why: one microphone hears the drone and the ambient noise alike. A delay-and-sum beam toward the
drone adds the drone coherently (x M in power) and the noise less so (diffuse ambient is partly
correlated between close mics at low frequency, wind and capsule noise are not), so the drone
stands out more: the array gain (~10 log10 M for incoherent noise, less for diffuse noise at
low frequency on a small aperture).
The drone's direction is unknown, so a fixed grid of beams is scanned (default 12 azimuths at
10 deg elevation: a 1.5 m aperture gives ~60 deg beams at 200 Hz, ~15 deg at 1 kHz). Every beam runs the narrowband route of da_det_combined.py with its own
site learning (the first minute); the random forest runs on the reference microphone.
  hit(t)   = rf_hit(reference mic) OR any beam's nb_hit
  ALARM    = 6 of the last 8 decisions
The beam with the highest narrowband score also gives a coarse direction.

Beamforming: frequency domain, whole signal, plane waves, c = 343 m/s, equal weights. On the FPGA
the same is done per STFT frame (the narrowband detector already computes the FFT).

Usage (from D:\GitHub\ADL):
    python python\da_det_beam.py rec.wav --array ring16 [--learn-s 60]
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from da_det_combined import CombinedConfig, CombinedDetector  # noqa: E402

C_SOUND = 343.0


def device_positions(name):
    """Microphone positions (M, 3) in the device file's frame, in the device's channel order."""
    p = name if name.endswith(".json") else os.path.join(ROOT, "device", "mics", name + ".json")
    with open(p) as f:
        d = json.load(f)
    return np.array([m["xyz_m"] for m in d["mics"]], float)


def look_directions(n_az=12, els=(10.0,)):
    az = np.arange(n_az) * 360.0 / n_az
    A, E = np.meshgrid(az, els, indexing="ij")
    return np.stack([A.ravel(), E.ravel()], 1)                    # (n, 2) degrees


def unit(az_deg, el_deg):
    a, e = np.deg2rad(az_deg), np.deg2rad(el_deg)
    return np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], -1)


def beams(x, pos, dirs, fs=16000):
    """Delay-and-sum beams. x: (M, n) samples; returns (n_dirs, n)."""
    X = np.fft.rfft(x, axis=1)
    f = np.fft.rfftfreq(x.shape[1], 1 / fs)
    U = unit(dirs[:, 0], dirs[:, 1])                               # (D, 3)
    tau = U @ pos.T / C_SOUND                                       # (D, M): lead of mic m for direction d
    out = np.empty((len(dirs), x.shape[1]))
    for i in range(len(dirs)):
        ph = np.exp(-2j * np.pi * f[None, :] * tau[i][:, None])    # delay the early mics
        out[i] = np.fft.irfft((X * ph).mean(axis=0), x.shape[1])
    return out


class BeamDetector:
    def __init__(self, positions, models=None, dirs=None, ref=0, cfg=None, s2_model=None, s2_threshold=None, fs=16000):
        self.pos = np.asarray(positions, float)
        self.dirs = look_directions() if dirs is None else np.asarray(dirs, float)
        self.ref, self.fs = ref, fs
        self.cfg = cfg or CombinedConfig()
        self.ref_det = CombinedDetector(models, s2_model, s2_threshold, self.cfg)
        self.beam_det = [CombinedDetector(models, s2_model, s2_threshold, self.cfg) for _ in range(len(self.dirs))]

    def learn(self, x_bg):
        self.ref_det.learn(x_bg[self.ref])
        for det, b in zip(self.beam_det, beams(x_bg, self.pos, self.dirs, self.fs)):
            det.adapt.learn(b)                      # narrowband map + threshold per beam
            det.learned = True
            det.s2_th = min(det.cfg.s2_site, det.s2_th0)
        return self

    def save_state(self):
        return [(d.adapt.mu.copy(), d.adapt.sd.copy()) for d in [self.ref_det] + self.beam_det]

    def load_state(self, state):
        for d, (mu, sd) in zip([self.ref_det] + self.beam_det, state):
            d.adapt.mu, d.adapt.sd = mu.copy(), sd.copy()

    def detect(self, x):
        c = self.cfg
        r0 = self.ref_det.detect(x[self.ref])
        t = r0["t"]
        nb_any = np.zeros(len(t), bool)
        best = np.full(len(t), -np.inf)
        best_dir = np.zeros((len(t), 2))
        for det, b, d in zip(self.beam_det, beams(x, self.pos, self.dirs, self.fs), self.dirs):
            r = det.detect(b, use_rf=False)
            if len(r["t"]) != len(t):
                continue
            nb_any |= r["nb_hit"]
            m = r["nb_score"] > best
            best[m] = r["nb_score"][m]
            best_dir[m] = d
        hit = r0["rf_hit"] | nb_any
        cs = np.concatenate([[0], np.cumsum(hit)])
        k = np.arange(1, len(hit) + 1)
        alarm = (cs[k] - cs[np.maximum(k - c.n, 0)]) >= c.m if len(hit) else hit
        return {"t": t, "hit": hit, "alarm": alarm, "rf_hit": r0["rf_hit"], "nb_hit_beams": nb_any,
                "nb_hit_ref": r0["nb_hit"], "best_score": best, "best_dir": best_dir}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("wav")
    ap.add_argument("--array", required=True, help="device/mics/<name>.json (channel order = file channels)")
    ap.add_argument("--learn-s", type=float, default=60.0)
    a = ap.parse_args()
    import soundfile as sf
    from scipy.signal import resample_poly
    x, fs = sf.read(a.wav, always_2d=True)
    x = x.T
    if fs != 16000:
        x = resample_poly(x, 16000, fs, axis=1)
    pos = device_positions(a.array)
    x = x[:len(pos)]
    det = BeamDetector(pos)
    n = int(a.learn_s * 16000)
    det.learn(x[:, :n])
    r = det.detect(x[:, n:])
    for i in range(len(r["t"])):
        print(f"{r['t'][i] + n / 16000:7.1f} s  best beam az {r['best_dir'][i, 0]:5.1f} el {r['best_dir'][i, 1]:4.1f}  "
              f"score {r['best_score'][i]:5.1f}  {'ALARM' if r['alarm'][i] else ('hit' if r['hit'][i] else '')}")


if __name__ == "__main__":
    main()
