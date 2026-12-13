r"""
ana_gen_fit_hover.py - fit the generator's periodic loading and rpm spread to real hovers.

A drone hovering straight above a microphone is the cleanest view of its tones.
Below the rotors (on the rotor axis) the steady loads radiate nothing, so every
blade-pass harmonic heard there comes from loading that varies with azimuth, the
inflow distortion fixed to the airframe. The generator models it as
    blade load x (1 - sum_k a_k cos(k dpsi)),  a_k = harm_amp * k^-harm_slope
and on the axis, harmonic m of the blade-pass frequency comes only from the
loading harmonic k = m B. So the measured tone ladder gives a_k directly.

Steps per drone (Salford hovers at 10 m above the centre microphone M5, ground plate):
  1. measure the real blade-pass frequency (harmonic sum), the width of its
     peak (rpm spread) and the tone ladder (level of each harmonic above the
     broadband floor) with ladder()
  2. set the thrust coefficient C_T so the generator's hover rpm gives that BPF
  3. simulate with a flat reference loading a_k = 0.02 and measure its ladder the same way
  4. a_mB = 0.02 * 10^((L_real - L_sim) / 20) for harmonics clearly above the floor;
     fit log a_k = log harm_amp - harm_slope log k
  5. simulate again with the fit and report the residual per harmonic

Usage (from D:\GitHub\ADL):  python python\ana_gen_fit_hover.py [--fig python\gen_fig]
Prints the values to put into da_gen_physic.PRESETS and writes gen_fig\hover_fit.json / .png.
"""
import argparse
import json
import os
import sys

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly, welch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import da_gen_physic as phys  # noqa: E402

FS = 16000
CASES = [  # preset, mass (kg), Salford hover files (M5, centre)
    ("mini", None, ["46212081_Ed_3p_10_H00_N_C_nw_ev1_M5", "Ed_3p_10_H00_N_C_nw_ev2_M5", "Ed_3p_10_H00_N_C_nw_ev3_M5"]),
    ("m300", None, ["Ed_M3_10_H00_N_C_nw_ev1_M5"]),
    ("h520e", 1.983, ["Ed_Yn_10_H00_Y_C_nw_ev1_M5"]),
]
A_REF = 0.02
N_HARM = 8


def psd(x, fs):
    f, P = welch(x, fs, nperseg=8192, noverlap=6144)
    return f, P


def find_bpf(f, P, lo=50.0, hi=400.0, nh=6, tol=0.08):
    """Blade-pass frequency: the rotors of a hovering drone run at slightly different
    rpm (yaw and balance control), so each harmonic is a cluster of lines. Score each
    candidate by the ENERGY within +-tol of its harmonics relative to the surrounding
    level, then take the power-weighted centre of the first harmonic's cluster.
    lo/hi: search range (set around the generator's own hover BPF)."""
    cand = np.arange(lo, hi, 0.25)
    score = []
    for c in cand:
        s = 0.0
        for m in range(1, nh + 1):
            w = (f > m * c * (1 - tol)) & (f < m * c * (1 + tol))
            ref = (f > m * c * 0.75) & (f < m * c * 1.25)
            if w.any():
                s += np.log10(P[w].mean()) - np.log10(np.median(P[ref]))
        score.append(s)
    c = float(cand[int(np.argmax(score))])
    w = (f > c * (1 - tol)) & (f < c * (1 + tol))
    p = (P[w] - np.median(P[(f > c * 0.75) & (f < c * 1.25)])).clip(0)
    return float((f[w] * p).sum() / p.sum()) if p.sum() > 0 else c


def ladder(x, fs, bpf, nh=N_HARM, half=0.09):
    """Tone power of harmonics 1..nh: power within +-half*f of m*bpf minus the broadband
    floor (median level between harmonics times the bandwidth). Returns dB SPL (nan if below floor)
    and the relative spectral width of the first harmonic (rpm spread)."""
    f, P = psd(x, fs)
    df = f[1] - f[0]
    out = []
    for m in range(1, nh + 1):
        fc = m * bpf
        band = (f > fc * (1 - half)) & (f < fc * (1 + half))
        gaps = ((f > (m - 0.5) * bpf * 0.97) & (f < (m - 0.5) * bpf * 1.03)) | \
               ((f > (m + 0.5) * bpf * 0.97) & (f < (m + 0.5) * bpf * 1.03))
        floor = np.percentile(P[gaps], 20) if gaps.any() else 0.0
        tone = (P[band] - floor).clip(0).sum() * df
        out.append(10 * np.log10(tone / 4e-10) if tone > 3 * floor * df * band.sum() * 0.1 else np.nan)
    band = (f > bpf * (1 - half)) & (f < bpf * (1 + half))
    w = (P[band] - np.median(P[band])).clip(0)
    width = float(np.sqrt((w * (f[band] - bpf) ** 2).sum() / (w.sum() + 1e-30)) / bpf)
    return np.array(out), width


def floor_db(x, fs, bpf, lo=100.0, hi=1500.0):
    """Broadband level between the tones: median PSD at (m + 0.5) BPF, in dB re (20 uPa)^2/Hz."""
    f, P = psd(x, fs)
    vals = [np.percentile(P[(f > (m + 0.5) * bpf * 0.97) & (f < (m + 0.5) * bpf * 1.03)], 20)
            for m in range(1, 40) if lo < (m + 0.5) * bpf < hi]
    return 10 * np.log10(np.median(vals) / 4e-10)


def sim_hover(name, mass, ct, amp, slope, spread, seconds=8.0, seed=0, turb=None):
    spec = phys.PRESETS[name]
    spec = phys.replace(spec, ct=ct, harm_amp=amp, harm_slope=slope, rpm_spread=spread,
                        **({"mass": mass} if mass else {}), **({"turbulence": turb} if turb is not None else {}))
    air = phys.Air(10.0, 80.0)
    mic = np.array([[0.0, 0.0, 0.01]])
    opt = phys.Options(ground=1.0, seed=seed)
    res = phys.simulate(spec, phys.hover(0.0, 0.0, 10.0), mic, seconds, air, opt, progress=lambda *a: None)
    return res.p[0], res.truth


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--salford", default=os.path.join(ROOT, "dataset", "salford", "wav"))
    ap.add_argument("--fig", default=os.path.join(HERE, "gen_fig"))
    a = ap.parse_args()
    os.makedirs(a.fig, exist_ok=True)
    report = {}
    for name, mass, files in CASES:
        files = [fn for fn in files if os.path.exists(os.path.join(a.salford, fn + ".wav"))]
        if not files:
            print(f"{name}: no hover file found, skipped")
            continue
        # ---- 1. real
        lads, bpfs, widths = [], [], []
        for fn in files:
            x, fs = sf.read(os.path.join(a.salford, fn + ".wav"))
            x = resample_poly(x, FS, fs)
            f, P = psd(x, FS)
            spec0 = phys.PRESETS[name] if not mass else phys.replace(phys.PRESETS[name], mass=mass)
            b0 = phys.rotor_loads(spec0, phys.Air(10.0, 80.0), 0.0).bpf_hz()
            b = find_bpf(f, P, 0.7 * b0, 1.4 * b0)
            L, w = ladder(x, FS, b)
            lads.append(L)
            bpfs.append(b)
            widths.append(w)
            print(f"{name}: {fn}: BPF {b:.1f} Hz, width {w:.1%}, ladder " + " ".join(f"{v:.0f}" for v in L))
        L_real = 10 * np.log10(np.nanmean(10 ** (np.array(lads) / 10), axis=0))
        fl_real = float(np.median([floor_db(resample_poly(sf.read(os.path.join(a.salford, fn + ".wav"))[0], FS,
                                                                  sf.info(os.path.join(a.salford, fn + ".wav")).samplerate), FS, b)
                                   for fn, b in zip(files, bpfs)]))
        bpf = float(np.median(bpfs))
        spread = float(np.median(widths))
        # ---- 2. C_T from the BPF
        spec = phys.PRESETS[name]
        if mass:
            spec = phys.replace(spec, mass=mass)
        L0 = phys.rotor_loads(spec, phys.Air(10.0, 80.0), 0.0)
        ct = spec.ct * (L0.bpf_hz() / bpf) ** 2
        # ---- 3. reference simulation (flat loading spectrum): turbulence from the floor, then tones
        T_REF = 0.01
        x_ref, _ = sim_hover(name, mass, ct, 0.0, 0.0, spread, turb=T_REF)
        turb = T_REF * 10 ** ((fl_real - floor_db(x_ref, FS, bpf)) / 20)
        x_ref, _ = sim_hover(name, mass, ct, A_REF, 0.0, spread, turb=turb)
        L_ref, _ = ladder(x_ref, FS, bpf)
        # ---- 4. per-harmonic amplitude, power-law fit
        k = np.arange(1, N_HARM + 1) * spec.blades
        ok = np.isfinite(L_real) & np.isfinite(L_ref)
        a_k = A_REF * 10 ** ((L_real - L_ref) / 20)
        slope, logA = np.polyfit(np.log(k[ok]), np.log(a_k[ok]), 1)
        amp, nsl = float(np.exp(logA)), float(-slope)
        # ---- 5. check
        x_fit, tr = sim_hover(name, mass, ct, amp, nsl, spread, seed=1, turb=turb)
        L_fit, w_fit = ladder(x_fit, FS, bpf)
        fl_fit = floor_db(x_fit, FS, bpf)
        res = L_fit - L_real
        print(f"  -> ct {ct:.4f} (BPF {bpf:.1f} Hz), harm_amp {amp:.4f}, harm_slope {nsl:.2f}, "
              f"rpm_spread {spread:.3f}, turbulence {turb:.4f} (floor real {fl_real:.1f}, generated {fl_fit:.1f} dB/Hz)")
        print("     harmonic      " + "".join(f"{m:>6d}" for m in range(1, N_HARM + 1)))
        print("     real dB       " + "".join(f"{v:6.1f}" for v in L_real))
        print("     generated dB  " + "".join(f"{v:6.1f}" for v in L_fit))
        print(f"     residual rms {np.sqrt(np.nanmean(res[ok] ** 2)):.1f} dB; peak width real {spread:.1%}, generated {w_fit:.1%}")
        report[name] = {"files": files, "bpf_hz": bpf, "ct": ct, "harm_amp": amp, "harm_slope": nsl,
                        "rpm_spread": spread, "turbulence": float(turb), "floor_real_db_hz": fl_real,
                        "floor_fit_db_hz": fl_fit, "ladder_real_db": L_real.tolist(), "ladder_fit_db": L_fit.tolist(),
                        "a_k_measured": {int(kk): float(v) for kk, v, o in zip(k, a_k, ok) if o},
                        "residual_rms_db": float(np.sqrt(np.nanmean(res[ok] ** 2)))}
    with open(os.path.join(a.fig, "hover_fit.json"), "w") as f:
        json.dump(report, f, indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, len(report), figsize=(3.6 * len(report), 3.4), sharey=True)
    for ax, (name, r) in zip(np.atleast_1d(axs), report.items()):
        m = np.arange(1, N_HARM + 1)
        ax.plot(m, r["ladder_real_db"], "o-", color="#8a8f98", label="real hover")
        ax.plot(m, r["ladder_fit_db"], "s--", color="#2a6fdb", label="generator, fitted")
        ax.set_xlabel("harmonic of the blade-pass frequency")
        ax.set_title(f"{name}: BPF {r['bpf_hz']:.0f} Hz, a_k = {r['harm_amp']:.3f} k^-{r['harm_slope']:.2f}", fontsize=8)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    np.atleast_1d(axs)[0].set_ylabel("tone level above the floor (dB SPL)")
    np.atleast_1d(axs)[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(a.fig, "hover_fit.png"), dpi=130)
    print(f"Wrote {a.fig}/hover_fit.json and hover_fit.png")


if __name__ == "__main__":
    main()
