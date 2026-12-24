r"""
da_det_adapt.py - site-adaptive narrowband detector: learns the background during the first minute.

Detector side (da_det_*): reads only audio.

At start-up the deployment site is unknown: it may have a generator, an air conditioner, mains hum,
insects, traffic. The detector assumes the FIRST MINUTE after start-up holds no drone and learns
from it:
  1. a background map: mean and spread of the narrowband statistic for every candidate BPF
     (stationary machines and hum show up as candidates with a high mean);
  2. later steps are standardised against that map, so a stationary tone source is cancelled while a
     drone (new f0, or the same f0 but much stronger, with rpm jitter and Doppler drift) stands out;
  3. a site threshold: the highest decision score seen in the learning minute plus a margin, never
     below a floor (the threshold for clean background).
API: learn(x_bg) then detect(x); run(x) does both on one recording (first learn_s seconds, then
the rest). After learning, the map keeps adapting slowly (time constant tau, default 10 min) but only while the
detector is clearly quiet (score below half the threshold), so a drone that approaches slowly is not
learned as background. Re-learning (operator button, or a scheduled restart) resets it.

Risk: a drone already present during the learning minute is learned as background at its f0; it is
detected again once it moves (Doppler, rpm) or comes closer. The learning minute is reported, and the
learned map can be inspected (strongest background lines).

Usage (from D:\GitHub\ADL):
    python python\da_det_adapt.py rec.wav [--learn-s 60]
"""
import argparse
import os
import sys
from dataclasses import dataclass

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from da_det_narrowband import NarrowbandDetector, NBConfig  # noqa: E402


@dataclass
class AdaptConfig:
    learn_s: float = 60.0        # start-up period assumed drone-free (s)
    margin: float = 1.5          # site threshold = max learned score + margin
    th_floor: float = 6.5        # never below this (clean-background threshold, ~99.9 % of noise decisions)
    sd_floor: float = 1.0        # spread floor of the background map (do not amplify quiet candidates)
    tau_s: float = 600.0         # adaptation time constant after learning (s)
    quiet_frac: float = 0.5      # adapt only while score < quiet_frac x threshold


class AdaptiveNarrowband:
    def __init__(self, nb_cfg=None, cfg=None):
        self.nb = NarrowbandDetector(nb_cfg or NBConfig())
        self.cfg = cfg or AdaptConfig()
        c = self.nb.cfg
        self.step_s = c.hop * max(1, c.avg) / c.fs
        self.nT = max(2, int(round(c.T / self.step_s)))
        self.every = max(1, int(round(c.hop_out / self.step_s)))
        self.mu = self.sd = None
        self.threshold = None

    def _steps(self, x):
        c = self.nb.cfg
        Z, tf = self.nb.frame_scores(x)
        a = max(1, c.avg)
        n = len(tf) // a
        return Z[:n * a].reshape(n, a, -1).sum(axis=1) / np.sqrt(a), tf[:n * a].reshape(n, a)[:, -1]

    def learn(self, x_bg):
        """Learn the background map and the site threshold from drone-free audio (the first minute)."""
        a = self.cfg
        Zs, _ = self._steps(x_bg)
        self.mu = Zs.mean(axis=0)
        self.sd = np.maximum(Zs.std(axis=0), a.sd_floor)
        scores = self._decisions(Zs, adapt=False)[1]
        self.threshold = max(a.th_floor, (float(np.max(scores)) if len(scores) else 0.0) + a.margin)
        self.learn_max = float(np.max(scores)) if len(scores) else float("nan")
        return self.threshold

    def _decisions(self, Zs, adapt=True, ts=None):
        c, a = self.nb.cfg, self.cfg
        alpha = self.step_s / a.tau_s
        buf, T, S, F = [], [], [], []
        for i in range(len(Zs)):
            z = np.minimum((Zs[i] - self.mu) / self.sd, c.z_cap)
            z[~self.nb.h_valid] = -10.0
            buf.append(z)
            if len(buf) > self.nT:
                buf.pop(0)
            if len(buf) == self.nT and i % self.every == 0:
                s, path = self.nb.track(np.array(buf))
                T.append(ts[i] if ts is not None else i * self.step_s)
                S.append(s)
                F.append(self.nb.f0[path[-1]])
            if adapt and self.threshold is not None and S and S[-1] < a.quiet_frac * self.threshold:
                d = Zs[i] - self.mu
                self.mu += alpha * d
                self.sd = np.maximum(np.sqrt((1 - alpha) * self.sd ** 2 + alpha * d ** 2), a.sd_floor)
        return np.array(T), np.array(S), np.array(F)

    def detect(self, x, adapt=True):
        """Decisions on x with the learned map (call learn() first): t, score, f0, alarm."""
        Zs, ts = self._steps(x)
        t, s, f = self._decisions(Zs, adapt=adapt, ts=ts)
        return {"t": t, "score": s, "f0": f, "alarm": s > self.threshold, "threshold": self.threshold}

    def run(self, x, adapt=True):
        """Learn on the first learn_s seconds, then detect on the rest. Times are from the start of x."""
        c = self.nb.cfg
        n = int(self.cfg.learn_s * c.fs)
        self.learn(x[:n])
        r = self.detect(x[n:], adapt=adapt)
        r["t"] = r["t"] + n / c.fs
        r["learning"] = np.zeros(len(r["t"]), bool)
        return r

    def background_lines(self, k=5):
        """Strongest learned background candidates: (f0 Hz, mean statistic)."""
        if self.mu is None:
            return []
        m = np.where(self.nb.h_valid, self.mu, -np.inf)
        j = np.argsort(m)[::-1][:k]
        return [(float(self.nb.f0[i]), float(self.mu[i])) for i in j]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("wav")
    ap.add_argument("--learn-s", type=float, default=60.0)
    a = ap.parse_args()
    from da_det_audio import load
    x, fs = load(a.wav)
    x = np.asarray(x, float)
    if x.ndim > 1:
        x = x[:, 0]
    det = AdaptiveNarrowband(cfg=AdaptConfig(learn_s=a.learn_s))
    r = det.run(x)
    print(f"learned {a.learn_s:.0f} s; site threshold {r['threshold']:.2f}; strongest background lines: "
          + ", ".join(f"{f:.0f} Hz ({m:.1f})" for f, m in det.background_lines()))
    for t, s, f, al in zip(r["t"], r["score"], r["f0"], r["alarm"]):
        print(f"{t:7.1f} s  score {s:6.2f}  BPF {f:6.1f} Hz  {'DRONE' if al else ''}")


if __name__ == "__main__":
    main()
