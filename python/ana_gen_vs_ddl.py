r"""
ana_gen_vs_ddl.py - the generator against DDL (Surrey): Mini 2 to 150 m, Phantom 4 Pro to 250 m, at 30 m altitude.

Analysis script (generator vs real). DDL labels every 0.1 s clip with the drone's horizontal range,
bearing and altitude (util_ddl_index.py condenses it into 1 s spectra, averaged over the 8 mics:
dataset/DDL-surrey/derived/ddl_blocks.npz). All flights are at ~30 m altitude, so the long-range
blocks are at low elevation: 250 m is 7 deg, 150 m is 11 deg, the regime that sets the detection range.

For each drone and range bin:
  real       up to --max-blocks 1 s blocks from the bin
  generated  the preset ('mini2' or 'phantom4') hovering at the bin's range and 30 m, microphone at
             --mic-height (the DDL array height is not published; default 1.5 m), air 15 C / 70 %
  measured   blade-pass harmonics 1-10 above the local floor (same estimator as ana_gen_vs_wsu.py)
DDL is not calibrated: one offset per drone is fitted on the 15-35 m bins (elevation 40-63 deg);
everything farther out tests how the generator's tones fall off with range and elevation. Hidden
tones are scored as "visible or not" against the real floor, for real and generated alike.

Outputs: python/gen_fig/<tag>.json / .png.
Usage (from D:\GitHub\ADL):
    python python\ana_gen_vs_ddl.py                       (presets)
    python python\ana_gen_vs_ddl.py --opt inplane=0 --tag ddl_compare_inplane0
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
from scipy.signal import welch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from ana_gen_vs_wsu import harmonics  # noqa: E402

DRONES = {"MINI": ("mini2", [8, 15, 25, 35, 50, 65, 80, 100, 120, 150]),
          "PRO4": ("phantom4", [8, 15, 25, 35, 50, 65, 80, 100, 130, 160, 200, 250])}
K = 10
ALT = 30.0


def f0_search(f, S, f_nom):
    best, f0b = -np.inf, f_nom
    L = np.log(S + 1e-30)
    for f0 in np.arange(0.8 * f_nom, 1.25 * f_nom, 0.5):
        sc = 0.0
        for k in range(1, 7):
            m = np.abs(f - k * f0) <= max(4.0, 0.012 * k * f0)
            ring = (np.abs(f - k * f0) > 0.03 * k * f0) & (np.abs(f - k * f0) < 0.12 * k * f0)
            if m.any() and ring.any():
                sc += L[m].max() - np.median(L[ring])
        if sc > best:
            best, f0b = sc, f0
    return f0b


def simulate(job):
    preset, d, mic_h, opts, seed = job
    import da_gen_physic as phys
    res = phys.simulate(phys.PRESETS[preset], phys.hover(d, 0.0, ALT), np.array([[0.0, 0.0, mic_h]]), 3.0,
                        phys.Air(15.0, 70.0), phys.Options(seed=seed, **opts), progress=lambda *a: None)
    return res.p[0], float(np.mean(res.truth["bpf_hz"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--blocks", default=os.path.join(ROOT, "dataset", "DDL-surrey", "derived", "ddl_blocks.npz"))
    ap.add_argument("--mic-height", type=float, default=1.5)
    ap.add_argument("--max-blocks", type=int, default=80)
    ap.add_argument("--opt", action="append", default=[], help="generator option key=value (both drones)")
    ap.add_argument("--tag", default="ddl_compare")
    ap.add_argument("--fig", default=os.path.join(HERE, "gen_fig"))
    a = ap.parse_args()
    opts = {k: float(v) for k, v in (o.split("=", 1) for o in a.opt)}
    z = np.load(a.blocks)
    f, P = z["f"], z["psd"].astype(np.float64)
    fs, nper = int(z["fs"]), int(z["nperseg"])
    rng_all, drone_all = z["range_m"], z["drone"]

    jobs, keys = [], []
    for code, (preset, edges) in DRONES.items():
        for lo, hi in zip(edges[:-1], edges[1:]):
            jobs.append((preset, float(np.sqrt(lo * hi)), a.mic_height, opts, int(lo)))
            keys.append((code, lo, hi))
    with Pool(2) as pool:
        sims = dict(zip(keys, pool.map(simulate, jobs, chunksize=1)))

    rng = np.random.default_rng(0)
    out = {}
    for code, (preset, edges) in DRONES.items():
        rows = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            idx = np.where((drone_all == code) & (rng_all >= lo) & (rng_all < hi))[0]
            if len(idx) == 0:
                continue
            if len(idx) > a.max_blocks:
                idx = np.sort(rng.choice(idx, a.max_blocks, replace=False))
            pg, bpf = sims[(code, lo, hi)]
            gen = []
            for b in range(3):
                _, Sg = welch(pg[b * fs:(b + 1) * fs], fs, nperseg=nper, noverlap=nper // 2)
                hg, _ = harmonics(f, Sg, f0_search(f, Sg, bpf), K)
                gen.append(hg)
            for j, i in enumerate(idx):
                S = P[i]
                hr, fl = harmonics(f, S, f0_search(f, S, bpf), K)
                d = float(rng_all[i])
                rows.append({"bin": [lo, hi], "range_m": d, "elev_deg": float(np.degrees(np.arctan2(ALT - a.mic_height, d))),
                             "harm_real": hr.tolist(), "harm_floor": fl.tolist(), "harm_gen": gen[j % 3].tolist()})
        out[code] = {"preset": preset, "rows": rows}

    def db(x):
        return 10 * np.log10(np.maximum(np.asarray(x, float), 1e-30))

    summary = {"options": opts, "mic_height_m": a.mic_height}
    for code in out:
        R = out[code]["rows"]
        hr = db([r["harm_real"] for r in R])
        hg = db([r["harm_gen"] for r in R])
        fl = db([r["harm_floor"] for r in R])
        rr = np.array([r["range_m"] for r in R])
        vis_r = hr > fl + 6
        near = (rr >= 15) & (rr < 35)
        cal = float(np.median((hr - hg)[near][vis_r[near]]))
        hgc = hg + cal
        vis_g = hgc > fl + 6
        both = vis_r & vis_g
        out[code]["calibration_db"] = cal
        summary[code] = {"preset": out[code]["preset"], "calibration_db": cal, "bins": {}}
        print(f"\n{code} -> preset {out[code]['preset']}, calibration {cal:.1f} dB, options {opts or 'preset'}")
        print("  range m    elev    n   harmonics 1-8 visible real / gen   real - gen (both visible)")
        for lo, hi in zip(DRONES[code][1][:-1], DRONES[code][1][1:]):
            m = (rr >= lo) & (rr < hi)
            if not m.any():
                continue
            el = float(np.degrees(np.arctan2(ALT - a.mic_height, np.sqrt(lo * hi))))
            vr, vg = float(vis_r[m, :8].mean()), float(vis_g[m, :8].mean())
            dd = (hr - hgc)[m][both[m]]
            dt = float(np.median(dd)) if dd.size >= 5 else None
            summary[code]["bins"][f"{lo}-{hi}"] = {"elev_deg": el, "n": int(m.sum()), "visible": [vr, vg], "tone_db": dt}
            print(f"  {lo:3d}-{hi:<4d} {el:5.0f}  {m.sum():4d}       {vr:.2f} / {vg:.2f}                  "
                  + (f"{dt:+5.1f}" if dt is not None else "    ."))
        far = rr >= 65
        summary[code]["far_visible"] = [float(vis_r[far, :8].mean()), float(vis_g[far, :8].mean())]
        print(f"  beyond 65 m: visible real {summary[code]['far_visible'][0]:.2f} / generated {summary[code]['far_visible'][1]:.2f}")
    os.makedirs(a.fig, exist_ok=True)
    with open(os.path.join(a.fig, a.tag + ".json"), "w") as fo:
        json.dump({"summary": summary, "data": out}, fo)
    plot(out, summary, os.path.join(a.fig, a.tag + ".png"), opts)
    print(f"\nWrote {os.path.join(a.fig, a.tag)}.json / .png")


def plot(out, summary, fn, opts):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), squeeze=False)
    for ax, code in zip(axs[0], out):
        b = summary[code]["bins"]
        el = [v["elev_deg"] for v in b.values()]
        ax.plot(el, [v["visible"][0] for v in b.values()], "o-", color="#2a6fdb", label="real")
        ax.plot(el, [v["visible"][1] for v in b.values()], "s--", color="#e07a1f", label="generated")
        for (k, v), e in zip(b.items(), el):
            ax.annotate(k.split("-")[0] + " m", (e, v["visible"][0]), fontsize=6, xytext=(2, 4), textcoords="offset points")
        ax.set_xscale("log")
        ax.set_xticks([7, 10, 20, 40, 70])
        ax.set_xticklabels(["7", "10", "20", "40", "70"])
        ax.minorticks_off()
        ax.set_ylim(-0.05, 1.05)
        ax.set_xlabel("elevation (deg)  [30 m altitude; range labels at points]")
        ax.set_ylabel("share of harmonics 1-8 visible")
        ax.set_title(f"{code} ({out[code]['preset']})", fontsize=10)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axs[0][0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"Generator vs DDL (Surrey): blade-pass tones by elevation; {opts or 'presets'}", fontsize=10)
    fig.tight_layout()
    fig.savefig(fn, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
