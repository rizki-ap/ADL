"""Feature extraction, written to map onto the FPGA front-end.

Per STFT frame (2048-point FFT at 16 kHz = 128 ms, hop 512 = 32 ms; same FFT
size as the GSL `fft_2048` core):
  * log-mel energies, 40 bands 50-4000 Hz, normalised by the frame mean
    (level-independent, so dBFS and pascal recordings can be mixed)
  * whitened harmonic comb -> blade-pass-frequency estimate f0 and a
    harmonicity score: the log spectrum minus its local floor (moving mean
    over +-8 bins = +-62 Hz), clipped to 0..30 dB, then averaged over the
    first 4 harmonics of each candidate f0 (+-1 bin tolerance). Whitening
    stops broadband/low-frequency noise from scoring as "harmonic".
  * spectral flatness, centroid and low-band energy ratio (< 1.5 kHz)
Before framing, a one-pole DC blocker (~5 Hz) removes offset and infrasound, the
same filter as the FPGA input (verilog/rtl/adl_dcblock.v).
Per analysis window (default 1 s, 0.5 s hop) the frame values are summarised
(mean / std / percentiles) into one fixed-length vector for the classifier.

Every operation is a multiply-add, a table lookup (log) or a compare, so the
same chain can be built in fixed point in the FPGA.
"""

from dataclasses import asdict, dataclass

import numpy as np
from scipy.signal import lfilter

from da_det_audio import FS


@dataclass
class FeatureConfig:
    fs: int = FS
    n_fft: int = 2048
    hop: int = 512
    n_mels: int = 40
    fmin: float = 50.0
    fmax: float = 4000.0
    n_mfcc: int = 13
    f0_min: float = 60.0           # blade-pass search range (Hz)
    f0_max: float = 500.0
    n_harm: int = 4                # harmonics in the comb
    floor_bins: int = 17           # moving-mean width for the spectral floor
    dc_k: int = 9                  # DC blocker y = x - x[-1] + (1 - 2^-k) y[-1], ~5 Hz (0 = off);
                                   # identical to the FPGA's adl_dcblock.v
    low_band_hz: float = 1500.0
    win_s: float = 1.0             # analysis window
    hop_s: float = 0.5

    def to_dict(self):
        return asdict(self)


def _mel(f):
    return 2595.0 * np.log10(1.0 + f / 700.0)


def _imel(m):
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


class FeatureExtractor:
    def __init__(self, cfg=None):
        self.cfg = cfg or FeatureConfig()
        c = self.cfg
        self.freqs = np.fft.rfftfreq(c.n_fft, 1.0 / c.fs)
        self.window = np.hanning(c.n_fft).astype(np.float32)
        # triangular mel filter bank
        edges = _imel(np.linspace(_mel(c.fmin), _mel(c.fmax), c.n_mels + 2))
        fb = np.zeros((c.n_mels, len(self.freqs)), np.float32)
        for b in range(c.n_mels):
            lo, ce, hi = edges[b], edges[b + 1], edges[b + 2]
            up = (self.freqs - lo) / (ce - lo)
            dn = (hi - self.freqs) / (hi - ce)
            fb[b] = np.clip(np.minimum(up, dn), 0, None)
        self.melfb = fb
        # DCT-II matrix for MFCC
        n = np.arange(c.n_mels)
        self.dct = np.cos(np.pi / c.n_mels * (n[None, :] + 0.5) * np.arange(c.n_mfcc)[:, None]).astype(np.float32)
        self.band = (self.freqs >= c.fmin) & (self.freqs <= c.fmax)
        self.low = (self.freqs >= c.fmin) & (self.freqs < c.low_band_hz)
        # HPS: candidate f0 bins and the bins of their harmonics
        df = c.fs / c.n_fft
        k0 = np.arange(int(np.ceil(c.f0_min / df)), int(c.f0_max / df) + 1)
        self.f0_bins = k0
        self.harm_idx = np.stack([np.minimum(k0 * h, len(self.freqs) - 1) for h in range(1, c.n_harm + 1)])
        self.frame_names = (["mel%02d" % i for i in range(c.n_mels)]
                            + ["mfcc%02d" % i for i in range(c.n_mfcc)]
                            + ["harmonicity_db", "f0_hz", "flatness", "centroid_hz", "lowband_ratio", "level_db"])

    # ------------------------------------------------------------------ frames
    def frames(self, x):
        """Frame-level features, shape (n_frames, n_frame_features)."""
        c = self.cfg
        if c.dc_k:
            a = 1.0 - 2.0 ** -c.dc_k
            x = lfilter([1.0, -1.0], [1.0, -a], x)
        if len(x) < c.n_fft:
            x = np.pad(x, (0, c.n_fft - len(x)))
        n = 1 + (len(x) - c.n_fft) // c.hop
        idx = np.arange(c.n_fft)[None, :] + c.hop * np.arange(n)[:, None]
        X = np.fft.rfft(x[idx] * self.window, axis=1)
        P = (X.real ** 2 + X.imag ** 2).astype(np.float32) + 1e-12   # power spectrum

        # log-mel, normalised by the frame mean -> level independent
        lm = np.log(P @ self.melfb.T + 1e-10)
        lm_rel = lm - lm.mean(axis=1, keepdims=True)
        mfcc = lm @ self.dct.T

        # whitened harmonic comb (adds, one moving sum, compares, clips)
        L = 10.0 * np.log10(P)
        k = c.floor_bins
        cs = np.cumsum(np.pad(L, ((0, 0), (k // 2 + 1, k // 2)), mode="edge"), axis=1)
        floor = (cs[:, k:] - cs[:, :-k]) / k
        W = np.clip(L - floor, 0.0, 30.0)
        W = np.maximum(W, np.maximum(np.roll(W, 1, axis=1), np.roll(W, -1, axis=1)))
        comb = W[:, self.harm_idx].mean(axis=1)                         # (n, n_f0)
        best = comb.argmax(axis=1)
        f0 = self.f0_bins[best] * c.fs / c.n_fft
        harmonicity = comb.max(axis=1)

        Pb = P[:, self.band]
        flat = np.exp(np.log(Pb).mean(axis=1)) / Pb.mean(axis=1)
        cent = (Pb * self.freqs[self.band]).sum(axis=1) / Pb.sum(axis=1)
        lowr = P[:, self.low].sum(axis=1) / Pb.sum(axis=1)
        level = 10 * np.log10(P.sum(axis=1) / (c.n_fft * (self.window ** 2).sum()) + 1e-20)
        return np.column_stack([lm_rel, mfcc, harmonicity, f0, flat, cent, lowr, level]).astype(np.float32)

    # ----------------------------------------------------------------- windows
    def window_starts(self, n_frames):
        c = self.cfg
        per = max(1, int(round(c.win_s * c.fs / c.hop)))
        step = max(1, int(round(c.hop_s * c.fs / c.hop)))
        if n_frames <= per:
            return [0], per
        return list(range(0, n_frames - per + 1, step)), per

    def summarise(self, F):
        """One window of frame features -> one vector (and its names)."""
        c = self.cfg
        nm = c.n_mels
        mel = F[:, :nm]
        mf = F[:, nm:nm + c.n_mfcc]
        h, f0, fl, ce, lo, lev = (F[:, nm + c.n_mfcc + i] for i in range(6))
        df0 = np.abs(np.diff(f0)) if len(f0) > 1 else np.zeros(1)
        v = np.concatenate([
            mel.mean(0), mel.std(0),
            mf[:, 1:].mean(0), mf[:, 1:].std(0),                 # skip c0 (level)
            [h.mean(), h.std(), np.percentile(h, 90), np.median(f0), np.median(df0),
             np.mean(df0 < 2.5 * c.fs / c.n_fft),                 # f0 stability (fraction of steady frames)
             fl.mean(), fl.std(), ce.mean(), ce.std(), lo.mean(), lev.std()],
        ])
        return v.astype(np.float32)

    def window_names(self):
        c = self.cfg
        return (["mel%02d_mean" % i for i in range(c.n_mels)] + ["mel%02d_std" % i for i in range(c.n_mels)]
                + ["mfcc%02d_mean" % i for i in range(1, c.n_mfcc)] + ["mfcc%02d_std" % i for i in range(1, c.n_mfcc)]
                + ["harm_mean", "harm_std", "harm_p90", "f0_median", "f0_step_median", "f0_steady_frac",
                   "flat_mean", "flat_std", "centroid_mean", "centroid_std", "lowband_mean", "level_std"])

    def windows(self, x):
        """Window feature matrix (n_windows, n_features), window start times (s),
        and per-window mean level in dB (for weak labelling)."""
        F = self.frames(x)
        starts, per = self.window_starts(len(F))
        V = np.stack([self.summarise(F[s:s + per]) for s in starts])
        lev = np.array([F[s:s + per, -1].mean() for s in starts])
        t = np.array(starts) * self.cfg.hop / self.cfg.fs
        return V, t, lev


# index of the stage-1 score inside the window vector
def harm_index(extractor):
    return extractor.window_names().index("harm_mean")
