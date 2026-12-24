r"""
ana_gen_vs_wsu.py - the generator against a real flight at 8-130 m: Western Sydney test_1 (DJI Air 3).

Analysis script (uses both the generator and real data). For every 1 s block of the flight:
  real       9 microphones (3 legs x heights 1.12 / 0.77 / 0.42 m), PSD averaged over them
  generated  the same block re-created: the drone's GPS track (array pose from ana_loc_wsu.py;
             v1.7: the track itself, so climbs, descents and braking are flown with the rotor
             physics; --straight = one straight segment per block, the v1.6 method), preset 'air3', 3 microphones
             (one leg, same heights), air 25 C / 60 %, grass ground 0.8
Measured on both with the same estimator:
  * blade-pass harmonics k = 1..10: power within +-2.5 % of k*f0 above the local floor
    (f0 searched per block, so rpm changes and Doppler are followed)
  * band levels (1/3 octave) of the generated drone + the measured background
The recording is not calibrated: one offset (real units -> Pa) is fitted on the blocks closer
than 25 m; everything else (how levels change with range and elevation, the harmonic shape)
is a test of the generator. The recorder floor is flat at high frequencies, so harmonics are
only scored where they stand >= 6 dB above the local floor.

Blocks with the drone below 5 m (take-off, landing: idle rotors, ground effect) are left out.
Because hidden tones cannot be scored, far-range levels are also compared as "how often is a
tone visible" (real vs generated against the same floor), and 1/3-octave bands only where the
generated drone is >= 6 dB above the measured background.

Outputs: python/gen_fig/wsu_compare.json / .png (harmonic levels vs range, residuals vs elevation).
Usage (from D:\GitHub\ADL):  python python\ana_gen_vs_wsu.py [--opt key=value ...]
  --opt passes generator options (da_gen_scene.Options), e.g. --opt inplane=0.5
  --tag names the outputs (default wsu_compare); --cache keeps the generated blocks.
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
import ana_loc_wsu as W  # noqa: E402

FS = 16000
REAL_IDX = [0, 1, 2, 6, 7, 8, 12, 13, 14]      # rings 1, 3, 5 (h 1.12, 0.77, 0.42 m) on legs 0/-120/-240
SIM_IDX = [0, 6, 12]                           # leg 0, same heights
K_MAX = 10
NPER = 4096


def psd(x):
    f, S = welch(x, FS, nperseg=NPER, noverlap=NPER // 2, axis=-1)
    return f, np.atleast_2d(S).mean(0)


def harmonics(f, S, f0, k_max=K_MAX):
    """Power (above the local floor) and floor of harmonics k*f0, k = 1..k_max."""
    out, floor = [], []
    df = f[1] - f[0]
    for k in range(1, k_max + 1):
        fc = k * f0
        w = max(6.0, 0.025 * fc)
        win = np.abs(f - fc) <= w
        ring = (np.abs(f - fc) > 1.6 * w) & (np.abs(f - fc) <= max(40.0, 0.15 * fc))
        fl = np.median(S[ring]) if ring.any() else np.nan
        out.append(max(S[win].sum() - fl * win.sum(), 0.0) * df)
        floor.append(fl * win.sum() * df)
    return np.array(out), np.array(floor)


def estimate_f0(f, S, lo=140.0, hi=235.0):
    best, f0b = -np.inf, None
    L = np.log(S + 1e-30)
    for f0 in np.arange(lo, hi, 0.25):
        sc = 0.0
        for k in range(1, 9):
            m = np.abs(f - k * f0) <= max(3.0, 0.012 * k * f0)
            ring = (np.abs(f - k * f0) > 0.03 * k * f0) & (np.abs(f - k * f0) < 0.12 * k * f0)
            if m.any() and ring.any():
                sc += L[m].max() - np.median(L[ring])
        if sc > best:
            best, f0b = sc, f0
    return f0b


def third_octaves(f, S, lo=50, hi=6300):
    cs = 1000 * 2.0 ** (np.arange(-13, 9) / 3)
    cs = cs[(cs >= lo) & (cs <= hi)]
    df = f[1] - f[0]
    return cs, np.array([S[(f >= c / 2 ** (1 / 6)) & (f < c * 2 ** (1 / 6))].sum() * df for c in cs])


# ---------------------------------------------------------------- generated blocks
def sim_block(job):
    i, start, vel, yaw, mics, opts, cache, track = job
    fn = os.path.join(cache, f"b{i:03d}.npz") if cache else None
    if fn and os.path.exists(fn):
        z = np.load(fn)
        return z["p"], float(z["bpf"])
    import da_gen_physic as phys
    from da_gen_kin import Path, Track
    opt = phys.Options(seed=i, **opts)
    if track is not None:                          # v1.7: the GPS track itself (climbs, turns, braking)
        tt, xyz = np.array(track[0]), np.array(track[1])
        path = Track(tt, xyz, yaw_deg=np.degrees(yaw), smooth=0.1)
    else:
        path = Path(np.array(start), np.array(vel), yaw)
    res = phys.simulate(phys.PRESETS["air3"], path, np.array(mics), 1.0,
                        phys.Air(25, 60), opt, progress=lambda *a: None)
    if fn:
        np.savez(fn, p=res.p, bpf=np.mean(res.truth["bpf_hz"]))
    return res.p, float(np.mean(res.truth["bpf_hz"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--folder", default=os.path.join(ROOT, "dataset", "wsu"))
    ap.add_argument("--prefix", default="WSU_20241011_0349PM_f5_")
    ap.add_argument("--pose", default="-8.5,0,-1", help="array east, north (m), rotation (deg) from ana_loc_wsu")
    ap.add_argument("--opt", action="append", default=[], help="generator option key=value")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--cache", default=None, help="folder for the generated blocks (reuse between runs)")
    ap.add_argument("--tag", default="wsu_compare")
    ap.add_argument("--straight", action="store_true",
                    help="re-create each block as a straight segment (v1.6 method) instead of the GPS track")
    ap.add_argument("--fig", default=os.path.join(HERE, "gen_fig"))
    a = ap.parse_args()
    opts = {}
    for o in a.opt:
        k, v = o.split("=", 1)
        opts[k] = None if v == "none" else (v.lower() == "true" if v.lower() in ("true", "false") else float(v))
    E0, N0, psi = (float(v) for v in a.pose.split(","))

    P = json.load(open(os.path.join(a.folder, a.prefix + "alignment_params.json")))
    wavs = [W.find(a.folder, a.prefix, k) for k in (1, 2, 3, 4)]
    t_log, D_log = W.read_log(os.path.join(a.folder, a.prefix + "Flight-Airdata.csv"))
    pos = W.positions(P["mic_array"])
    skip, t0csv = P["skip_seconds"], t_log[P["start_index_csv"]]
    corr = P["corrections_samples"]
    c, s = np.cos(np.radians(-psi)), np.sin(np.radians(-psi))

    def to_array(v):            # take-off frame (E, N, up) -> array frame, z = height above ground
        v = np.atleast_2d(v) - np.array([E0, N0, 0.0])
        return np.stack([c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1], v[:, 2]], 1)

    # background: motors off, before take-off
    bg_blocks = [psd(W.load_block(wavs, corr, t, 1.0)[REAL_IDX])[1] for t in np.arange(40.0, 79.0, 1.0)]
    f, _ = psd(np.zeros(FS))
    bg = np.median(np.array(bg_blocks), 0)

    t_end = skip + (t_log[-1] - t0csv) - 2
    blocks = np.arange(skip, t_end, 1.0)
    jobs, geo = [], []
    centre = np.array([0.0, 0.0, float(np.mean(pos[:, 2]))])
    for i, ta in enumerate(blocks):
        tl = ta - skip + t0csv                                      # log time of the block start (reception)
        Dp = np.array([np.interp(tl, t_log, D_log[:, j]) for j in range(3)])
        Dv = (np.array([np.interp(tl + 0.6, t_log, D_log[:, j]) for j in range(3)])
              - np.array([np.interp(tl + 0.4, t_log, D_log[:, j]) for j in range(3)])) / 0.2
        start = to_array(Dp)[0]
        vel = to_array(Dv + np.array([E0, N0, 0.0]))[0]             # rotate only
        start[2] = max(start[2], 0.3)
        r_vec = start + 0.5 * vel - centre
        rng = float(np.linalg.norm(r_vec))
        el = float(np.degrees(np.arcsin(r_vec[2] / rng)))
        yaw = float(np.arctan2(vel[1], vel[0])) if np.linalg.norm(vel[:2]) > 0.3 else 0.0
        track = None
        if not a.straight:
            m = (t_log > tl - 4) & (t_log < tl + 5)
            track = ((t_log[m] - tl).tolist(), to_array(D_log[m]).tolist())
            track[1][:] = [[x, y, max(z, 0.3)] for x, y, z in track[1]]
        jobs.append((i, start.tolist(), vel.tolist(), yaw, pos[SIM_IDX].tolist(), opts,
                     a.cache, track))
        geo.append((ta, rng, el, float(np.linalg.norm(vel[:2])), float(vel[2])))
    if a.cache:
        os.makedirs(a.cache, exist_ok=True)
    print(f"[wsu] {len(jobs)} blocks, generating ...", flush=True)
    with Pool(a.workers) as pool:
        sims = pool.map(sim_block, jobs, chunksize=2)

    rows = []
    for (ta, rng, el, vh, vz), (p_sim, bpf) in zip(geo, sims):
        fr, Sr = psd(W.load_block(wavs, corr, ta, 1.0)[REAL_IDX])
        _, Sg = psd(p_sim)
        f0r = estimate_f0(fr, Sr)
        f0g = estimate_f0(fr, Sg + 1e-14 * bg / bg.max())
        hr, flr = harmonics(fr, Sr, f0r)
        hg, _ = harmonics(fr, Sg, f0g)
        cs, tr = third_octaves(fr, Sr)
        _, tg = third_octaves(fr, Sg)
        _, tb = third_octaves(fr, bg)
        rows.append({"t_rec_s": float(ta), "range_m": rng, "elev_deg": el, "v_h": vh, "v_z": vz,
                     "f0_real": f0r, "f0_gen": f0g, "bpf_gen_truth": bpf,
                     "harm_real": hr.tolist(), "harm_floor": flr.tolist(), "harm_gen": hg.tolist(),
                     "third_real": tr.tolist(), "third_gen": tg.tolist(), "third_bg": tb.tolist()})

    # calibration: one offset (real units -> Pa), from near blocks, harmonics 1-6 above the floor
    def db(x):
        return 10 * np.log10(np.maximum(np.asarray(x, float), 1e-30))
    for r in rows:
        r["height_m"] = r["range_m"] * np.sin(np.radians(r["elev_deg"]))
    rows = [r for r in rows if r["height_m"] >= 5.0]            # take-off / landing (idle rotors, ground effect) out
    near = [r for r in rows if r["range_m"] < 25]
    d = []
    for r in near:
        hr, hg, fl = np.array(r["harm_real"]), np.array(r["harm_gen"]), np.array(r["harm_floor"])
        ok = (hr > 4 * fl) & (hg > 0)
        d += list((db(hr) - db(hg))[ok][:6])
    cal = float(np.median(d))
    print(f"[wsu] calibration offset {cal:.1f} dB (real units re Pa, {len(d)} harmonics from {len(near)} near blocks)")

    # residuals: real - generated (after calibration), per harmonic, vs range and elevation
    res_all = []
    for r in rows:
        hr, hg, fl = np.array(r["harm_real"]), np.array(r["harm_gen"]), np.array(r["harm_floor"])
        ok = (hr > 4 * fl) & (hg > 0)
        rr = np.where(ok, db(hr) - cal - db(hg), np.nan)
        r["harm_resid_db"] = rr.tolist()
        r["harm_real_db_pa"] = (db(hr) - cal).tolist()
        r["harm_gen_db_pa"] = db(hg).tolist()
        r["harm_floor_db_pa"] = (db(fl) - cal).tolist()
        res_all.append(rr)
    R = np.array(res_all)
    rngs = np.array([r["range_m"] for r in rows])
    els = np.array([r["elev_deg"] for r in rows])
    summary = {"calibration_db": cal, "by_range": {}, "by_elevation": {}, "options": opts}
    print("\nHarmonic level, real - generated (dB, median; blank = below the floor)")
    print("range m   n   " + " ".join(f"k{k:<4d}" for k in range(1, K_MAX + 1)))
    for lo, hi in ((0, 25), (25, 50), (50, 80), (80, 140)):
        m = (rngs >= lo) & (rngs < hi)
        med = [np.nanmedian(R[m, k]) if np.isfinite(R[m, k]).sum() >= 3 else np.nan for k in range(K_MAX)]
        summary["by_range"][f"{lo}-{hi}"] = {"n": int(m.sum()), "median_db": med,
                                            "scored": [int(np.isfinite(R[m, k]).sum()) for k in range(K_MAX)]}
        print(f"{lo:3d}-{hi:<4d} {m.sum():3d}   " + " ".join(f"{v:5.1f}" if np.isfinite(v) else "    ." for v in med))
    print("elev deg")
    for lo, hi in ((0, 30), (30, 45), (45, 60), (60, 75), (75, 91)):
        m = (els >= lo) & (els < hi)
        med = [np.nanmedian(R[m, k]) if np.isfinite(R[m, k]).sum() >= 3 else np.nan for k in range(K_MAX)]
        summary["by_elevation"][f"{lo}-{hi}"] = {"n": int(m.sum()), "median_db": med}
        print(f"{lo:3d}-{hi:<4d} {m.sum():3d}   " + " ".join(f"{v:5.1f}" if np.isfinite(v) else "    ." for v in med))
    # blade-pass frequency against climb rate (blocks < 40 m, where both estimates are reliable)
    vz_ = np.array([r["v_z"] for r in rows])
    vh_ = np.array([r["v_h"] for r in rows])
    f0r_ = np.array([r["f0_real"] for r in rows])
    f0g_ = np.array([r["f0_gen"] for r in rows])
    summary["f0_by_climb"] = {}
    print("\nBlade-pass frequency vs climb rate (blocks < 40 m, horizontal speed < 1 m/s), median Hz real / generated")
    for lo, hi in ((-9, -2.5), (-2.5, -0.75), (-0.75, 0.75), (0.75, 4), (4, 9)):
        m = (vz_ >= lo) & (vz_ < hi) & (rngs < 40) & (vh_ < 1)
        if m.sum() >= 2:
            fr_, fg_ = float(np.median(f0r_[m])), float(np.median(f0g_[m]))
            summary["f0_by_climb"][f"{lo}..{hi}"] = {"n": int(m.sum()), "real": fr_, "gen": fg_}
            print(f"  v_z {lo:+5.2f}..{hi:+5.2f} m/s  n {m.sum():3d}  {fr_:6.1f} / {fg_:6.1f}")
    tot = np.nanmedian(R[:, :6], axis=1)
    fin = np.isfinite(tot)
    if fin.sum() > 5:
        sl = np.polyfit(np.log10(rngs[fin]), tot[fin], 1)[0]
        summary["resid_slope_db_per_decade_range"] = float(sl)
        print(f"\nresidual (harmonics 1-6) vs range: {sl:+.1f} dB per decade (0 = generator decays like the real drone)")
    # censored check: how often a tone stands >= 6 dB above the real floor, real vs generated
    hr_ = np.array([r["harm_real_db_pa"] for r in rows])
    hg_ = np.array([r["harm_gen_db_pa"] for r in rows])
    fl_ = np.array([r["harm_floor_db_pa"] for r in rows])
    vis_r, vis_g = hr_ > fl_ + 6, hg_ > fl_ + 6
    summary["tone_visible"] = {}
    print("\nBlocks with any of harmonics 1-6 visible (>= 6 dB above the floor), real / generated")
    for lo, hi in ((0, 25), (25, 50), (50, 80), (80, 140)):
        m = (rngs >= lo) & (rngs < hi)
        if m.any():
            vr, vg = float(vis_r[m, :6].any(1).mean()), float(vis_g[m, :6].any(1).mean())
            summary["tone_visible"][f"{lo}-{hi}"] = [vr, vg]
            print(f"  {lo:3d}-{hi:<4d} {vr:.2f} / {vg:.2f}")
    # 1/3-octave levels where the generated drone is >= 6 dB above the background (background-robust)
    db_ = lambda x: 10 * np.log10(np.asarray(x) + 1e-30)  # noqa: E731
    tr_ = np.array([r["third_real"] for r in rows]) * 10 ** (-cal / 10)
    tg_ = np.array([r["third_gen"] for r in rows])
    tb_ = np.array([r["third_bg"] for r in rows]) * 10 ** (-cal / 10)
    diff = db_(tr_) - db_(tg_ + tb_)
    ok = db_(tg_) - db_(tb_) >= 6
    band = [float(np.median(diff[ok[:, j], j])) if ok[:, j].sum() >= 5 else None for j in range(len(cs))]
    summary["third_octave_real_minus_gen_db"] = dict(zip([f"{c:.0f}" for c in cs], band))
    print("\n1/3 octave, real - (generated + background), blocks where the drone is >= 6 dB above background:")
    print("  " + " ".join(f"{c:>6.0f}" for c in cs))
    print("  " + " ".join(f"{b:6.1f}" if b is not None else "     ." for b in band))
    os.makedirs(a.fig, exist_ok=True)
    with open(os.path.join(a.fig, a.tag + ".json"), "w") as fo:
        json.dump({"summary": summary, "third_octave_centres": cs.tolist(), "rows": rows}, fo)
    plot(rows, R, cal, os.path.join(a.fig, a.tag + ".png"), a.tag)
    print(f"[wsu] Wrote {os.path.join(a.fig, a.tag)}.json / .png")


def plot(rows, R, cal, fn, tag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.array([r["range_m"] for r in rows])
    el = np.array([r["elev_deg"] for r in rows])
    hr = np.array([r["harm_real_db_pa"] for r in rows])
    hg = np.array([r["harm_gen_db_pa"] for r in rows])
    hg[hg < -200] = np.nan
    fl = np.array([r["harm_floor_db_pa"] for r in rows])
    fig, axs = plt.subplots(2, 3, figsize=(13, 7))
    for ax, k in zip(axs[0], (1, 3, 6)):
        ok = np.isfinite(R[:, k - 1])
        ax.scatter(rng, hg[:, k - 1], s=9, color="#e07a1f", label="generated")
        ax.scatter(rng[ok], hr[ok, k - 1], s=9, color="#2a6fdb", label="real (above floor)")
        ax.scatter(rng[~ok], fl[~ok, k - 1], s=6, color="0.7", marker="v", label="real floor (tone hidden)")
        ax.set_xscale("log")
        ax.set_xlabel("slant range (m)")
        ax.set_ylabel(f"harmonic {k} level (dB re 1 Pa², calibrated)")
        ax.set_title(f"blade-pass harmonic {k}", fontsize=9)
        ax.grid(alpha=0.25)
    axs[0][0].legend(frameon=False, fontsize=7)
    tot = np.nanmedian(R[:, :6], axis=1)
    ax = axs[1][0]
    sc = ax.scatter(rng, tot, c=el, s=12, cmap="viridis", vmin=0, vmax=90)
    ax.axhline(0, color="0.5", lw=0.7)
    ax.set_xscale("log")
    ax.set_xlabel("slant range (m)")
    ax.set_ylabel("real - generated, harmonics 1-6 (dB)")
    fig.colorbar(sc, ax=ax, label="elevation (deg)")
    ax.grid(alpha=0.25)
    ax = axs[1][1]
    ax.scatter(el, tot, c=np.log10(rng), s=12, cmap="magma")
    ax.axhline(0, color="0.5", lw=0.7)
    ax.set_xlabel("elevation (deg)")
    ax.set_ylabel("real - generated, harmonics 1-6 (dB)")
    ax.grid(alpha=0.25)
    ax = axs[1][2]
    for lo, hi, col in ((0, 25, "#2a6fdb"), (25, 50, "#2e9e5b"), (50, 140, "#c63d5d")):
        m = (rng >= lo) & (rng < hi)
        med = [np.nanmedian(R[m, k]) if np.isfinite(R[m, k]).sum() >= 3 else np.nan for k in range(R.shape[1])]
        ax.plot(range(1, R.shape[1] + 1), med, "o-", color=col, label=f"{lo}-{hi} m")
    ax.axhline(0, color="0.5", lw=0.7)
    ax.set_xlabel("harmonic k")
    ax.set_ylabel("real - generated (dB, median)")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)
    for a_ in axs.flat:
        a_.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"Generator vs Western Sydney flight (DJI Air 3, 8-130 m), {tag}; calibration {cal:.1f} dB", fontsize=10)
    fig.tight_layout()
    fig.savefig(fn, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
