r"""
da_det_narrowband.py - narrowband detector: blade-pass harmonic series tracked over several seconds.

Detector side (da_det_*): reads only the audio, never generator parameters or truth.

Why: a multirotor's sound is a harmonic series k * BPF (BPF ~ 100-700 Hz) that drifts slowly
(rpm changes, Doppler). The 1 s random forest (da_det_detect.py) looks at broadband features and
needs about +1 dB band SNR. Tones that stay in narrow bins for seconds can be found well below
that: the noise in a 4 Hz bin is ~30 dB below the noise in 50-4000 Hz.

Method (all integer-friendly operations: FFT, median, max, add; FPGA plan in architecture.md):
  1. frames of 4096 samples (0.256 s, 3.9 Hz bins), hop 0.128 s, Hann; power spectrum P
  2. whiten: W = P / (running median of P over +-100 Hz / ln 2) -> mean 1 in noise; excess
     E = min(W, w_cap) - 1 (the cap keeps one loud tone, e.g. a bird, from dominating)
  3. harmonic energy for every candidate f0 (f0_min..f0_max, 0.25 % steps): sum of E over the
     bins within +-1.5 % of each of the first 8 harmonics k*f0 in the band (the 4-6 rotors' slightly different
     rpm split each harmonic into close lines), divided by sqrt(number of bins), then standardised
     across all candidates of the frame (median / MAD): harmonicity, not general peakiness
  4. tracking: frames averaged in 0.5 s steps; dynamic programming over the last T seconds; f0 may
     move by <= drift per step;
     each step capped at z_cap (persistence over loudness), score = sum along the best track /
     sqrt(steps). Noise: a few
     (the best of many tracks); a drone: grows with sqrt(T) x its per-bin SNR
Decision every hop_out (default 0.5 s) on the last T s; threshold set for a target false-alarm
rate on drone-free recordings (ana_det_narrowband.py).

CLI (from D:\GitHub\ADL):
    python python\da_det_narrowband.py rec.wav [--T 4] [--plot]
"""
import argparse
import os
import sys
from dataclasses import asdict, dataclass

import numpy as np
from scipy.ndimage import maximum_filter1d, median_filter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


@dataclass
class NBConfig:
    fs: int = 16000
    nfft: int = 4096            # 0.256 s at 16 kHz, 3.9 Hz bins
    hop: int = 2048             # 0.128 s
    f_lo: float = 80.0          # analysed band (Hz)
    f_hi: float = 4000.0
    whiten_hz: float = 100.0    # half-width of the running median used as the noise floor
    w_cap: float = 20.0         # cap of the whitened power (one loud tone must not dominate)
    log_step: float = 0.0025    # candidate f0 grid step (0.25 %)
    tol: float = 0.015          # harmonic tolerance (+-1.5 %)
    f0_min: float = 90.0        # BPF search range (Hz)
    f0_max: float = 700.0
    n_min: int = 4              # minimum number of harmonics in the band
    k_max: int = 8              # harmonics used (tuned: the first 8 carry most of the tonal SNR at range)
    T: float = 5.0              # integration time (s)
    avg: int = 4                # frames averaged into one tracking step (4 x 0.128 s = 0.5 s)
    drift: float = 0.005        # max f0 change per step (0.5 % per 0.5 s = 1 %/s; Doppler of a drone
                                # 200 m away changes ~0.3 %/s, a close 15 m/s pass ~2 %/s for a moment)
    hop_out: float = 0.5        # decision interval (s)
    z_cap: float = 6.0          # cap of each 0.5 s step's statistic: a loud short tonal event (horn, bell)
                                # cannot outscore a weak drone that is there for the whole T

    def to_dict(self):
        return asdict(self)


class NarrowbandDetector:
    def __init__(self, cfg=None):
        self.cfg = c = cfg or NBConfig()
        self.f = np.fft.rfftfreq(c.nfft, 1 / c.fs)
        self.win = np.hanning(c.nfft)
        # candidates and the FFT-bin range of each harmonic (+-tol, at least +-1 bin)
        df = self.f[1] - self.f[0]
        self.f0 = np.exp(np.arange(np.log(c.f0_min), np.log(c.f0_max), c.log_step))
        ks = np.arange(1, c.k_max + 1)
        fk = self.f0[:, None] * ks[None, :]                                   # (n_f0, K)
        half = np.maximum(c.tol * fk, 1.01 * df)
        self.h_lo = np.clip(np.ceil((fk - half) / df), 0, len(self.f) - 1).astype(int)
        self.h_hi = np.clip(np.floor((fk + half) / df) + 1, 0, len(self.f)).astype(int)
        self.h_on = ((fk >= c.f_lo) & (fk < c.f_hi)).astype(float)
        nb = (self.h_hi - self.h_lo) * self.h_on
        self.h_norm = np.sqrt(np.maximum(nb.sum(axis=1), 1.0))
        self.h_valid = self.h_on.sum(axis=1) >= c.n_min
        half_n = np.maximum(c.tol / 3 * fk, 1.01 * df)                         # narrow core (+-0.5 %)
        self.n_lo = np.clip(np.ceil((fk - half_n) / df), 0, len(self.f) - 1).astype(int)
        self.n_hi = np.clip(np.floor((fk + half_n) / df) + 1, 0, len(self.f)).astype(int)
        self.drift_n = max(1, int(round(c.drift / c.log_step)))
        self.med_n = int(2 * c.whiten_hz / df) | 1

    # -------------------------------------------------------------- per frame
    def frame_scores(self, x):
        """Harmonic energy statistic per frame, ~N(0,1) in noise: (n_frames, n_f0), frame times (s)."""
        c = self.cfg
        x = np.asarray(x, float)
        if len(x) < c.nfft:
            x = np.pad(x, (0, c.nfft - len(x)))
        n = 1 + (len(x) - c.nfft) // c.hop
        fr = np.lib.stride_tricks.sliding_window_view(x, c.nfft)[::c.hop][:n] * self.win
        P = np.abs(np.fft.rfft(fr, axis=1)) ** 2 + 1e-30
        B = median_filter(P, size=(1, self.med_n), mode="nearest") / np.log(2.0)   # median of exp(1) = ln 2
        E = np.minimum(P / B, c.w_cap) - 1.0                                     # excess, mean ~0 in noise
        C = np.concatenate([np.zeros((n, 1)), np.cumsum(E, axis=1)], axis=1)
        self._C = C                                                              # kept for features()
        S = (C[:, self.h_hi] - C[:, self.h_lo]) * self.h_on                      # (n, n_f0, K)
        Z = S.sum(axis=2) / self.h_norm
        # harmonicity, not peakiness: standardise across the candidates of each frame (median / MAD),
        # so a spectrum that is peaky everywhere (speech, birds, rain) does not score for every f0
        v = self.h_valid
        med = np.median(Z[:, v], axis=1, keepdims=True)
        mad = np.median(np.abs(Z[:, v] - med), axis=1, keepdims=True) * 1.4826 + 1e-9
        Z = (Z - med) / mad
        Z[:, ~v] = -10.0
        t = (np.arange(n) * c.hop + c.nfft / 2) / c.fs
        return Z, t

    # -------------------------------------------------------------- tracking
    def track(self, Z, drift_n=None):
        """Best f0 track through Z (steps x candidates): (score along it, f0 indices)."""
        dn = self.drift_n if drift_n is None else drift_n
        n, m = Z.shape
        D = Z[0].copy()
        back = np.zeros((n, m), int)
        for i in range(1, n):
            Dm = maximum_filter1d(D, 2 * dn + 1, mode="nearest")
            back[i] = self._argmax_window(D, dn)          # argmax within the window (back-pointer)
            D = Z[i] + Dm
        j = int(np.argmax(D))
        best = D[j] / np.sqrt(n)
        path = [j]
        for i in range(n - 1, 0, -1):
            j = back[i][j]
            path.append(j)
        return float(best), np.array(path[::-1])

    def _argmax_window(self, D, w):
        m = len(D)
        Dp = np.concatenate([np.full(w, -np.inf), D, np.full(w, -np.inf)])
        win = np.lib.stride_tricks.sliding_window_view(Dp, 2 * w + 1)[:m]
        return np.arange(m) - w + np.argmax(win, axis=1)

    # -------------------------------------------------------------- decisions
    def scores(self, x):
        """Decision statistic every hop_out s on the last T s: (times, score, f0 at the end of the track)."""
        c = self.cfg
        Z, tf = self.frame_scores(x)
        a = max(1, c.avg)
        nb = len(tf) // a
        if nb < 2:
            return np.zeros(0), np.zeros(0), np.zeros(0)
        Z = Z[:nb * a].reshape(nb, a, -1).sum(axis=1) / np.sqrt(a)
        Z = np.minimum(Z, c.z_cap)
        tf = tf[:nb * a].reshape(nb, a)[:, -1]
        nT = max(2, int(round(c.T * c.fs / (c.hop * a))))
        step = max(1, int(round(c.hop_out * c.fs / (c.hop * a))))
        out_t, out_s, out_f = [], [], []
        for e in range(nT, len(tf) + 1, step):
            s, path = self.track(Z[e - nT:e])
            out_t.append(tf[e - 1])
            out_s.append(s)
            out_f.append(self.f0[path[-1]])
        if not out_t and len(tf) >= 2:                         # shorter than T: one decision on all frames
            s, path = self.track(Z)
            out_t, out_s, out_f = [tf[-1]], [s], [self.f0[path[-1]]]
        return np.array(out_t), np.array(out_s), np.array(out_f)


    # -------------------------------------------------------------- track features (stage 2)
    FEATURES = (["score", "log_f0", "f0_jitter", "f0_slope", "persist_min", "persist_cv", "n_harm_sig",
                 "odd_even", "core_frac", "sub_ratio", "k_centroid"] + [f"harm{k}" for k in range(1, 9)]
                + ["hum_dist", "score_fast", "fast_gain"])

    def features(self, x, mu=None, sd=None):
        """Per decision (every hop_out on the last T s): times, score, f0, feature matrix (n, len(FEATURES)).
        mu, sd: a learned background map (da_det_adapt.py); the track is then chosen on the site-standardised
        statistic, so a steady machine does not capture it (the harmonic features still come from the raw spectrum)."""
        c = self.cfg
        Zf, tf = self.frame_scores(x)
        C = self._C
        a = max(1, c.avg)
        nb = len(tf) // a
        if nb < 2:
            return np.zeros(0), np.zeros(0), np.zeros(0), np.zeros((0, len(self.FEATURES)))
        Zb = Zf[:nb * a].reshape(nb, a, -1).sum(axis=1) / np.sqrt(a)
        if mu is not None:
            Zb = (Zb - mu) / sd
            Zb[:, ~self.h_valid] = -10.0
        Zb = np.minimum(Zb, c.z_cap)
        tb = tf[:nb * a].reshape(nb, a)[:, -1]
        nT = max(2, int(round(c.T * c.fs / (c.hop * a))))
        step = max(1, int(round(c.hop_out * c.fs / (c.hop * a))))
        ends = list(range(nT, nb + 1, step)) or [nb]
        T_, S_, F_, X_ = [], [], [], []
        K = c.k_max
        for e in ends:
            b0 = max(0, e - nT)
            score, path = self.track(Zb[b0:e])
            fr = np.arange(b0 * a, e * a)                                  # frames of this window
            j = np.repeat(path, a)                                          # candidate per frame
            hk = (C[fr[:, None], self.h_hi[j]] - C[fr[:, None], self.h_lo[j]]) * self.h_on[j]   # (frames, K)
            core = (C[fr[:, None], self.n_hi[j]] - C[fr[:, None], self.n_lo[j]]) * self.h_on[j]
            nbins = np.maximum((self.h_hi[j] - self.h_lo[j]) * self.h_on[j], 1)
            h = hk.mean(axis=0) / np.sqrt(nbins.mean(axis=0))              # per-harmonic excess (z-like)
            hp = np.maximum(h, 0)
            prof = hp / (hp.sum() + 1e-9)
            f0p = self.f0[path]
            lf = np.log(f0p)
            steps = Zb[b0:e][np.arange(len(path)), path]
            js = int(np.argmin(np.abs(self.f0 - f0p[-1] / 2)))             # subharmonic candidate
            sub = float(np.mean(Zb[b0:e][:, js])) / (float(np.mean(steps)) + 1e-9) if self.f0[0] <= f0p[-1] / 2 else 0.0
            kk = np.arange(1, K + 1)
            # mains hum: harmonic lines on multiples of 50 or 60 Hz (distance of f0 to the nearest one, %)
            fm = float(np.median(f0p))
            hum = min(abs(fm / (b * max(1, round(fm / b))) - 1) for b in (50.0, 60.0)) * 100
            # fast tracker (4x drift): close flyovers sweep the BPF faster than the slow tracker follows
            score_fast, _ = self.track(Zb[b0:e], drift_n=4 * self.drift_n)
            feats = [score, float(np.mean(lf)), float(np.std(np.diff(lf))) if len(lf) > 2 else 0.0,
                     float(np.polyfit(np.arange(len(lf)), lf, 1)[0]) if len(lf) > 2 else 0.0,
                     float(np.min(steps) / c.z_cap), float(np.std(steps) / (abs(np.mean(steps)) + 1e-9)),
                     float(np.sum(h > 3.0)), float(hp[0::2].sum() / (hp[1::2].sum() + 1e-9)),
                     float(np.clip(core.sum() / (np.abs(hk).sum() + 1e-9), -1, 1)), sub,
                     float((prof * kk).sum())] + list(prof) + [hum, score_fast, score_fast - score]
            T_.append(tb[e - 1])
            S_.append(score)
            F_.append(f0p[-1])
            X_.append(feats)
        return np.array(T_), np.array(S_), np.array(F_), np.array(X_, float)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("wav")
    ap.add_argument("--T", type=float, default=NBConfig.T)
    ap.add_argument("--threshold", type=float, default=None, help="decision threshold (default from models/narrowband.json)")
    ap.add_argument("--channel", type=int, default=0)
    a = ap.parse_args()
    from da_det_audio import load
    x, fs = load(a.wav)
    if x.ndim > 1:
        x = x[:, a.channel] if x.shape[0] > x.shape[1] else x[a.channel]
    det = NarrowbandDetector(NBConfig(T=a.T))
    th = a.threshold
    if th is None:
        import json
        p = os.path.join(os.path.dirname(HERE), "models", "narrowband.json")
        th = json.load(open(p))["threshold"] if os.path.exists(p) else float("nan")
    t, s, f0 = det.scores(x)
    for ti, si, fi in zip(t, s, f0):
        flag = "DRONE" if si > th else ""
        print(f"{ti:7.2f} s  score {si:6.2f}  BPF {fi:6.1f} Hz  {flag}")


if __name__ == "__main__":
    main()
