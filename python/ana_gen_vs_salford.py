r"""
ana_gen_vs_salford.py - generated vs real drone flyovers (Salford DroneNoise).

For each Salford drone, the generator recreates the measured flyover: 10 m
height, 15 m/s, straight over the centre microphone M5 on a ground plate
(microphone 1 cm above a hard ground, reflection coefficient 1). Compared at
the closest approach (loudest 1 s in 100-4000 Hz):
    * octave-band levels 63 Hz - 4 kHz (dB SPL, absolute: the Salford files are in Pa)
    * spectrograms side by side
With --fit it also grid-searches the three unsteady-loading amplitudes of
da_gen_physic.Options (arm_depth, turbulence, selfnoise), which the steady
theory cannot predict, for the best octave-band agreement (125 Hz - 2 kHz).

Usage (from D:\GitHub\ADL):
    python python\ana_gen_vs_salford.py [--fit] [--fig python\gen_fig]
Needs dataset\salford\wav (M5 of the first flyover of each drone).
"""
import argparse
import itertools
import os
import sys

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfiltfilt, spectrogram

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import da_gen_physic as phys  # noqa: E402

FS = 16000
OCT = np.array([63, 125, 250, 500, 1000, 2000, 4000])
CASES = [("m300", None, "Ed_M3_10_F15_N_E_dw_ev1_M5"), ("mini", None, "Ed_3p_10_F15_N_W_dw_ev1_M5"),
         ("fpv", None, "Ed_Fp_10_F15_N_W_dw_ev1_M5"), ("h520e", 1.983, "Ed_Yn_10_F15_Y_W_dw_ev1_M5")]


def peak_segment(x, fs, win=1.0):
    sos = butter(4, [100, 4000], "bandpass", fs=fs, output="sos")
    y = sosfiltfilt(sos, x) ** 2
    n = int(win * fs)
    c = np.convolve(y, np.ones(n) / n, "valid")
    i = int(np.argmax(c))
    return x[i:i + n], (i + n / 2) / fs


def octave_levels(seg, fs):
    w = np.hanning(len(seg))
    S = np.abs(np.fft.rfft(seg * w)) ** 2 * 2 / (fs * (w ** 2).sum())        # one-sided PSD, Pa^2/Hz
    f = np.fft.rfftfreq(len(seg), 1.0 / fs)
    df = f[1]
    return np.array([10 * np.log10(S[(f >= fc / 2 ** 0.5) & (f < min(fc * 2 ** 0.5, fs / 2))].sum() * df / 4e-10 + 1e-12)
                     for fc in OCT])


def simulate(name, mass, opt, duration=6.0):
    spec = phys.PRESETS[name]
    if mass:
        spec = phys.replace(spec, mass=mass)
    air = phys.Air(10.0, 80.0)
    mic = np.array([[0.0, 0.0, 0.01]])
    res = phys.simulate(spec, phys.flyover(10.0, 15.0, duration), mic, duration, air, opt, progress=lambda *a: None)
    return res.p[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--salford", default=os.path.join(ROOT, "dataset", "salford", "wav"))
    ap.add_argument("--fig", default=os.path.join(HERE, "gen_fig"))
    ap.add_argument("--fit", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.fig, exist_ok=True)
    real, real_x = {}, {}
    for name, mass, fn in CASES:
        path = os.path.join(a.salford, fn + ".wav")
        if not os.path.exists(path):
            print(f"  {fn}.wav not found, skipped")
            continue
        x, fs = sf.read(path)
        x = resample_poly(x, FS, fs)
        real_x[name] = x
        real[name] = octave_levels(peak_segment(x, FS)[0], FS)
    cases = [c for c in CASES if c[0] in real]

    if a.fit:
        print("Grid search (arm_depth, turbulence, selfnoise); rms of the 125 Hz - 2 kHz octave differences:")
        best = None
        for arm, tu, sn in itertools.product([0.05, 0.10, 0.15], [0.01, 0.02, 0.03], [0.0, 0.01, 0.02]):
            opt = phys.Options(ground=1.0, arm_depth=arm, turbulence=tu, selfnoise=sn)
            d = np.concatenate([octave_levels(peak_segment(simulate(n, m, opt, 4.0), FS)[0], FS)[1:6] - real[n][1:6]
                                for n, m, _ in cases])
            e = float(np.sqrt(np.mean(d ** 2)))
            print(f"  arm {arm:.2f}  turbulence {tu:.2f}  selfnoise {sn:.2f}: {e:5.1f} dB")
            if best is None or e < best[0]:
                best = (e, arm, tu, sn)
        print(f"best: arm_depth {best[1]}, turbulence {best[2]}, selfnoise {best[3]} ({best[0]:.1f} dB rms)")

    opt = phys.Options(ground=1.0)
    print(f"\nDefaults: arm_depth {opt.arm_depth}, turbulence {opt.turbulence}, selfnoise {opt.selfnoise}")
    print("Octave-band levels at the closest approach, generated minus real (dB):")
    print("  drone   " + "".join(f"{f:>7d}" for f in OCT) + "   total 100-4000 Hz")
    sims, diffs = {}, []
    for name, mass, fn in cases:
        p = simulate(name, mass, opt)
        sims[name] = p
        g = octave_levels(peak_segment(p, FS)[0], FS)
        d = g - real[name]
        diffs.append(d[1:6])
        tot = lambda L: 10 * np.log10(np.sum(10 ** (L[1:7] / 10)))  # noqa: E731
        print(f"  {name:7s} " + "".join(f"{v:+7.1f}" for v in d) +
              f"   real {tot(real[name]):.1f}, generated {tot(g):.1f} dB SPL")
    e = np.concatenate(diffs)
    print(f"  rms over 125 Hz - 2 kHz and {len(cases)} drones: {np.sqrt(np.mean(e ** 2)):.1f} dB")

    # ---- figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, len(cases), figsize=(3.2 * len(cases), 3.2), sharey=True)
    for ax, (name, mass, fn) in zip(np.atleast_1d(axs), cases):
        g = octave_levels(peak_segment(sims[name], FS)[0], FS)
        x = np.arange(len(OCT))
        ax.bar(x - 0.2, real[name], 0.4, color="#8a8f98", label="real (Salford)")
        ax.bar(x + 0.2, g, 0.4, color="#2a6fdb", label="generated")
        ax.set_xticks(x, [str(f) if f < 1000 else f"{f // 1000}k" for f in OCT], fontsize=7)
        ax.set_title(f"{name} ({fn[3:5]})", fontsize=9)
        ax.grid(alpha=0.25, axis="y")
        ax.spines[["top", "right"]].set_visible(False)
    np.atleast_1d(axs)[0].set_ylabel("octave band level (dB SPL)")
    np.atleast_1d(axs)[0].legend(frameon=False, fontsize=7)
    fig.suptitle("Closest approach of a 15 m/s flyover at 10 m, ground-plate microphone", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(a.fig, "salford_octaves.png"), dpi=130)
    plt.close(fig)

    fig, axs = plt.subplots(2, 2, figsize=(10, 6), sharey=True)
    for col, name in enumerate([n for n in ("m300", "mini") if n in sims]):
        xr = real_x[name]
        _, tpk = peak_segment(xr, FS)
        xr = xr[max(0, int((tpk - 3) * FS)):int((tpk + 3) * FS)]
        for row, (x, lab) in enumerate([(xr, "real"), (sims[name], "generated")]):
            f, t, S = spectrogram(x, FS, nperseg=2048, noverlap=1536)
            L = 10 * np.log10(S / 4e-10 + 1e-12)
            ax = axs[row, col]
            ax.pcolormesh(t, f, L, shading="auto", cmap="magma", vmin=np.percentile(L, 50), vmax=L.max())
            ax.set_ylim(0, 3000)
            ax.set_title(f"{name}: {lab}", fontsize=9)
            ax.set_xlabel("time (s)", fontsize=8)
        axs[0, col].set_ylabel("Hz")
        axs[1, col].set_ylabel("Hz")
    fig.tight_layout()
    fig.savefig(os.path.join(a.fig, "salford_spectrograms.png"), dpi=110)
    print(f"Wrote {a.fig}/salford_octaves.png and salford_spectrograms.png")


if __name__ == "__main__":
    main()
