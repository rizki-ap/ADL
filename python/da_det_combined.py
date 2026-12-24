r"""
da_det_combined.py - the combined detector: random forest + site-adaptive narrowband + stage 2 + persistence.

Detector side (da_det_*): reads only audio.

  random forest (da_det_detect.py model)   strong at short range, 1 s windows
  narrowband stage 1, site-adaptive          harmonic track over 5 s, standardised against the
    (da_det_adapt.py)                        background learned in the first minute
  narrowband stage 2 (da_det_nb_train.py)    is the tracked series a drone?
Per decision (every 0.5 s):
  rf_hit  = random-forest probability (max over the 1 s windows of the last second) > its threshold (>= 0.95)
  nb_hit  = site-adaptive narrowband score > its site threshold  AND  stage-2 probability > its site threshold
  hit     = rf_hit OR nb_hit
  ALARM   = at least m of the last n decisions are hits (default 6 of 8: 4 s)
Site learning (learn(), the first minute after start-up, assumed drone-free) sets three thresholds:
  narrowband: highest learned score + margin (da_det_adapt.py)
  random forest: max(0.95, highest learned probability + 0.02)
  stage 2: 0.8 (the site map already cancels what was there at start-up; stage 2 only rejects new
           non-drone sounds). Without learning: 0.9
Operating point (18 Dec sweep over thresholds and persistence, ana_det_combined.py tests A-C, E):
~4 % of loud drone-free events (ESC-50 / DADS no-drone at 0 dB band SNR) cause an alarm; the random
forest at its own 0.58 let ~20 % of them alarm, so it only counts when very sure (0.95).
Without learning (learn() not called) the generic thresholds are used and the narrowband score is
not standardised (threshold 6.5, clean background).

Usage (from D:\GitHub\ADL):
    python python\da_det_combined.py rec.wav [--learn-s 60]
"""
import argparse
import json
import os
import sys
from dataclasses import dataclass

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from da_det_adapt import AdaptConfig, AdaptiveNarrowband  # noqa: E402
from da_det_narrowband import NarrowbandDetector  # noqa: E402


@dataclass
class CombinedConfig:
    m: int = 6                    # alarm when m of the last n decisions are hits (6 of 8: 4 s)
    n: int = 8
    nb_fixed_th: float = 6.5      # narrowband threshold without site learning
    s2_generic: float = 0.9       # stage-2 threshold without site learning (generic model threshold if lower)
    s2_site: float = 0.8          # stage-2 threshold after site learning
    rf_floor: float = 0.95        # random-forest threshold (its own 0.58 lets ~20 % of loud non-drone events alarm)
    rf_margin: float = 0.02


class CombinedDetector:
    def __init__(self, models=None, s2_model=None, s2_threshold=None, cfg=None, adapt_cfg=None):
        import joblib
        from da_det_features import FeatureConfig, FeatureExtractor
        models = models or os.path.join(ROOT, "models")
        self.cfg = cfg or CombinedConfig()
        rf = joblib.load(os.path.join(models, "detector_rf.joblib"))
        self.rf_model, self.rf_th0 = rf["model"], rf["stage2_threshold"]
        self.rf_ex = FeatureExtractor(FeatureConfig(**rf["feature_config"]))
        if s2_model is None:
            s2 = joblib.load(os.path.join(models, "narrowband_cls.joblib"))
            s2_model, s2_threshold = s2["model"], s2["threshold"]
        self.s2_model, self.s2_th0 = s2_model, s2_threshold
        self.adapt = AdaptiveNarrowband(cfg=adapt_cfg or AdaptConfig())
        self.nb = NarrowbandDetector(self.adapt.nb.cfg)
        self.learned = False
        self.rf_th, self.s2_th = max(self.rf_th0, self.cfg.rf_floor), min(self.s2_th0, self.cfg.s2_generic)

    # ------------------------------------------------------------ parts
    def _rf(self, x):
        V, tw, _ = self.rf_ex.windows(x)
        p = self.rf_model.predict_proba(V)[:, 1] if len(V) else np.zeros(0)
        return np.asarray(tw, float), p

    def _s2(self, x):
        t, s, f0, F = self.nb.features(x)
        p = self.s2_model.predict_proba(F)[:, 1] if len(F) else np.zeros(0)
        return t, s, f0, p

    # ------------------------------------------------------------ site learning
    def learn(self, x_bg):
        c = self.cfg
        self.adapt.learn(x_bg)
        _, prf = self._rf(x_bg)
        _, _, _, ps2 = self._s2(x_bg)
        self.rf_th = min(0.995, max(self.rf_th0, c.rf_floor, (prf.max() if len(prf) else 0) + c.rf_margin))
        # the site map already cancels what was there at start-up, so stage 2 only has to reject NEW
        # non-drone sounds: a lower bar (s2_site). (Choosing the stage-2 track on the site-standardised
        # statistic was tried: it moves the features away from training and loses most drones.)
        self.s2_learn_max = float(ps2.max()) if len(ps2) else 0.0
        self.s2_th = min(c.s2_site, self.s2_th0)
        self.learned = True
        return {"nb": self.adapt.threshold, "rf": self.rf_th, "s2": self.s2_th}

    # ------------------------------------------------------------ detection
    def detect(self, x, use_rf=True):
        """Per decision: t, nb_score, nb_hit, s2_p, rf_p, rf_hit, hit, alarm (arrays) + thresholds.
        use_rf=False skips the random forest (beams: it runs once on the reference microphone)."""
        c = self.cfg
        t2, s_raw, f0, ps2 = self._s2(x)
        if self.learned:
            r = self.adapt.detect(x)
            t, nbs, nb_th = r["t"], r["score"], self.adapt.threshold
        else:
            t, nbs, nb_th = t2, s_raw, c.nb_fixed_th
        if len(t) == 0:
            z = np.zeros(0)
            return {"t": z, "nb_score": z, "s2_p": z, "rf_p": z, "nb_hit": z.astype(bool), "rf_hit": z.astype(bool),
                    "hit": z.astype(bool), "alarm": z.astype(bool), "f0": z, "thresholds": {}}
        j = np.clip(np.searchsorted(t2, t), 0, len(t2) - 1) if len(t2) else np.zeros(len(t), int)
        p2 = ps2[j] if len(ps2) else np.zeros(len(t))
        tw, prf = self._rf(x) if use_rf else (np.zeros(0), np.zeros(0))
        rfp = np.array([prf[(tw + 0.5 > ti - 1.0) & (tw + 0.5 <= ti)].max()
                        if np.any((tw + 0.5 > ti - 1.0) & (tw + 0.5 <= ti)) else 0.0 for ti in t])
        nb_hit = (nbs > nb_th) & (p2 > self.s2_th)
        rf_hit = rfp > self.rf_th
        hit = nb_hit | rf_hit
        cs = np.concatenate([[0], np.cumsum(hit)])
        k = np.arange(1, len(hit) + 1)
        alarm = (cs[k] - cs[np.maximum(k - c.n, 0)]) >= c.m
        return {"t": t, "nb_score": nbs, "s2_p": p2, "rf_p": rfp, "nb_hit": nb_hit, "rf_hit": rf_hit, "hit": hit,
                "alarm": alarm, "f0": f0[j] if len(f0) else np.zeros(len(t)),
                "thresholds": {"nb": nb_th, "s2": self.s2_th, "rf": self.rf_th}}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("wav")
    ap.add_argument("--learn-s", type=float, default=60.0, help="start-up seconds learned as background (0 = none)")
    a = ap.parse_args()
    from da_det_audio import load
    x, fs = load(a.wav)
    x = np.asarray(x, float)
    if x.ndim > 1:
        x = x[:, 0]
    det = CombinedDetector()
    n = int(a.learn_s * fs)
    if n:
        print("site thresholds:", json.dumps({k: round(v, 3) for k, v in det.learn(x[:n]).items()}))
    r = det.detect(x[n:])
    for i in range(len(r["t"])):
        print(f"{r['t'][i] + n / fs:7.1f} s  nb {r['nb_score'][i]:5.1f}  s2 {r['s2_p'][i]:.2f}  rf {r['rf_p'][i]:.2f}  "
              f"BPF {r['f0'][i]:6.1f}  {'ALARM' if r['alarm'][i] else ('hit' if r['hit'][i] else '')}")


if __name__ == "__main__":
    main()
