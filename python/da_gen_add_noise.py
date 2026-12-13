r"""
da_gen_add_noise.py - generator stage 2: add the ENVIRONMENT to a clean drone signal.

Reads <name>_clean.wav and <name>_clean.json from stage 1 and writes
    <name>_noisy.wav    float32 pascals, same channels
    <name>_noisy.json   the stage-1 metadata + every noise parameter and the SNR reached

Noise layers (any combination, --layers):
    real    segments of real no-drone recordings (--noise-glob), e.g. the DADS
            no-drone clips or ESC-50; each channel gets its own segment
            (incoherent between microphones) unless --coherent
    pink    1/f noise, common to all microphones with an independent part
            (--pink-coherence)
    diffuse pink ambient noise as an isotropic field (64 plane waves over the sphere, each
            delayed per microphone from the positions in the _clean.json): the physical
            inter-mic coherence. Use it for arrays and the locator
    wind    gusty low-frequency noise, independent per microphone (wind on the
            windscreen): band 2-200 Hz, slow amplitude modulation
    floor   microphone self-noise, white, --floor-db dB SPL in 50-8000 Hz. Default: the
            self-noise of the target microphone (--mic, default uma8: Knowles
            SPH1668LM4H-1, 28.5 dB(A) -> 29 dB SPL flat); --mic none to leave it out
    infra   wind-pressure fluctuation below ~50 Hz (--infra-db): turbulent pressure on the
            microphone / ground plate: flat below 2 Hz, f^-2.5 above, steep cut above 40 Hz,
            with slow log-normal gusts (fitted to Salford). Below the detector band, but
            it dominates the raw level of real outdoor recordings (Salford: 1-50 Hz power
            11-16 dB above the 50-4000 Hz background on breezy days, 15-21 dB below on calm).
            Level is relative to the 50-4000 Hz noise, so it does not change the SNR.

Level: set by --snr, the drone-to-noise ratio in the 50-4000 Hz band, drone
power taken in its loudest 1 s at microphone 0 (flyover: closest approach),
noise power over the whole file. Layer weights (--weights) set how the noise
power is shared between the layers before the SNR scaling. Without --snr the
layers keep absolute levels (--level-db, dB SPL in 50-4000 Hz).

Real recordings have arbitrary units, so a 'real' layer is always rescaled
to its share of the target level.

Examples (from D:\GitHub\ADL):
    python python\da_gen_add_noise.py dataset\synth\mavic_fly_clean.wav --layers real,wind --snr 0 ^
        --noise-glob "dataset\DADS\dev\DADS_0_*.wav"
    python python\da_gen_add_noise.py dataset\synth\mavic_fly_clean.wav --layers pink,floor --snr -5 -o dataset\synth\mavic_fly_m5
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt, sosfiltfilt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from da_gen_clean_signal import jsonable, write_wav  # noqa: E402


def read_wav(path):
    """Any WAV as float, mono mix -> (x, fs). Generator-side reader (no detector imports)."""
    import soundfile as sf
    x, fs = sf.read(path, always_2d=True)
    return x.mean(axis=1), fs


def band_power(x, fs, lo=50.0, hi=4000.0):
    sos = butter(4, [lo, min(hi, 0.45 * fs)], "bandpass", fs=fs, output="sos")
    return float(np.mean(sosfiltfilt(sos, x) ** 2))


def loudest_band_power(x, fs, win=1.0, lo=50.0, hi=4000.0):
    sos = butter(4, [lo, min(hi, 0.45 * fs)], "bandpass", fs=fs, output="sos")
    y = sosfiltfilt(sos, x) ** 2
    n = int(win * fs)
    if len(y) <= n:
        return float(y.mean()), 0.0
    c = np.convolve(y, np.ones(n) / n, "valid")
    i = int(np.argmax(c))
    return float(c[i]), (i + n / 2) / fs


def pink(rng, n):
    X = np.fft.rfft(rng.standard_normal(n))
    f = np.arange(len(X))
    X[1:] /= np.sqrt(f[1:])
    X[0] = 0
    return np.fft.irfft(X, n)


def layer_real(rng, files, n, fs, ch, coherent):
    used = []
    out = np.zeros((ch, n))
    base = None
    for c in range(ch):
        if coherent and base is not None:
            out[c] = base
            continue
        seg = np.zeros(0)
        while len(seg) < n:                                   # concatenate random clips until long enough
            f = files[rng.integers(len(files))]
            x, fsx = read_wav(f)
            if fsx != fs:
                x = resample_poly(x, fs, fsx)
            x = x - x.mean()
            if np.std(x) == 0:
                continue
            start = int(rng.integers(0, max(1, len(x) - 1)))
            part = np.concatenate([x[start:], x[:start]])
            used.append({"channel": c, "file": os.path.relpath(f), "offset_s": start / fs})
            seg = np.concatenate([seg, part / np.std(part)])
        out[c] = seg[:n]
        base = out[c]
    return out, used


def layer_pink(rng, n, ch, coherence):
    common = pink(rng, n)
    out = np.stack([np.sqrt(coherence) * common + np.sqrt(1 - coherence) * pink(rng, n) for _ in range(ch)])
    return out / out.std()


def layer_wind(rng, n, fs, ch):
    sos = butter(2, [2.0, 200.0], "bandpass", fs=fs, output="sos")
    sos_g = butter(1, 0.3, "lowpass", fs=fs, output="sos")
    out = []
    for _ in range(ch):
        gust = np.exp(1.2 * sosfilt(sos_g, rng.standard_normal(n + fs))[fs:] / 0.03)   # log-normal gusts
        out.append(sosfilt(sos, rng.standard_normal(n + fs))[fs:] * gust)
    out = np.stack(out)
    return out / out.std()


def layer_infra(rng, n, fs, ch, fc=2.0, beta=2.5, f_cut=40.0, gust=0.5, gust_band=0.1, coherence=0.0):
    """Wind-pressure infrasound, unit power in 1-50 Hz per channel (see module doc).
    Power spectrum (1 + (f/fc)^2)^(-beta/2), cut steeply above f_cut; gust: rms (neper) of a
    log-normal amplitude envelope of bandwidth gust_band Hz. Defaults fitted to the breezy
    Salford flyovers (3p, Fp, Yn at M5): 20-50 Hz power 11 dB below 1-20 Hz, slope
    -10..-14 dB/decade over 2-20 Hz after the detector's DC blocker, std of the <20 Hz
    frame level 4.6-5.4 dB."""
    def one():
        m = n + 20 * fs
        f = np.fft.rfftfreq(m, 1 / fs)
        h = (1 + (f / fc) ** 2) ** (-beta / 4) / np.sqrt(1 + (f / f_cut) ** 8)
        h[f < 0.2] = 0.0
        x = np.fft.irfft(np.fft.rfft(rng.standard_normal(m)) * h, m)
        g = sosfilt(butter(1, gust_band, "lowpass", fs=fs, output="sos"), rng.standard_normal(m))
        g = g / (g.std() + 1e-12) * gust
        return (x * np.exp(g - gust ** 2))[20 * fs:]
    common = one() if coherence > 0 else 0.0
    out = np.stack([np.sqrt(coherence) * common + np.sqrt(1 - coherence) * one() for _ in range(ch)])
    return out / np.sqrt(band_power(out[0], fs, 1.0, 50.0))


def layer_diffuse(rng, n, fs, positions, k_dirs=64, c=343.0):
    """Pink ambient noise as a diffuse (isotropic) field: k_dirs independent pink sources
    spread evenly over the sphere (Fibonacci points), each arriving at every microphone
    with its plane-wave delay. Gives the physical inter-mic coherence sin(kd)/(kd):
    near 1 for close mics at low frequency, falling with frequency - unlike a common
    component (zero delay on all mics), which a direction finder sees as a source
    straight overhead. Unit band power per channel."""
    P = np.asarray(positions, float)
    P = P - P.mean(0)
    i = np.arange(k_dirs) + 0.5
    z = 1 - 2 * i / k_dirs
    phi = np.pi * (1 + 5 ** 0.5) * i
    U = np.stack([np.sqrt(1 - z ** 2) * np.cos(phi), np.sqrt(1 - z ** 2) * np.sin(phi), z], 1)
    f = np.fft.rfftfreq(n, 1 / fs)
    out = np.zeros((len(P), n))
    for u in U:
        S = np.fft.rfft(layer_pink(rng, n, 1, 0.0)[0])
        tau = -(P @ u) / c
        out += np.fft.irfft(S[None, :] * np.exp(-2j * np.pi * f[None, :] * tau[:, None]), n)
    return out / np.sqrt(band_power(out[0], fs))


def layer_floor(rng, n, fs, ch, level_db):
    x = rng.standard_normal((ch, n))
    p = band_power(x[0], fs, 50.0, min(8000.0, 0.45 * fs))
    return x * (2e-5 * 10 ** (level_db / 20.0)) / np.sqrt(p)


def main(argv=None):
    ap = argparse.ArgumentParser(description="ADL generator stage 2: add environment noise to a _clean.wav")
    ap.add_argument("clean", help="<name>_clean.wav from da_gen_clean_signal.py (its .json must be next to it)")
    ap.add_argument("--layers", default="real,wind",
                    help="comma list of: real, pink, diffuse, wind (+ floor via --floor-db). For arrays and the "
                         "locator use diffuse (isotropic ambient field with physical inter-mic coherence)")
    ap.add_argument("--weights", default=None, help="power share of each layer, e.g. 0.7,0.3 (default equal)")
    ap.add_argument("--snr", type=float, default=None, help="dB, drone (loudest 1 s, mic 0) to noise, 50-4000 Hz")
    ap.add_argument("--level-db", type=float, default=50.0, help="noise level without --snr, dB SPL in 50-4000 Hz")
    ap.add_argument("--noise-glob", default=None, help="WAV files for the 'real' layer (no drone in them!)")
    ap.add_argument("--coherent", action="store_true", help="'real' layer: same segment on every channel")
    ap.add_argument("--pink-coherence", type=float, default=0.5, help="share of the pink noise common to all mics")
    ap.add_argument("--floor-db", type=float, default=None, help="add microphone self-noise, dB SPL in 50-8000 Hz")
    ap.add_argument("--mic", default="uma8",
                    help="device/mics/<name>.json whose capsule self-noise is added as the floor when --floor-db is "
                         "not given (default uma8); 'none' = no floor")
    ap.add_argument("--infra-db", type=float, default=None,
                    help="add wind-pressure infrasound: its 1-50 Hz power in dB relative to the 50-4000 Hz noise "
                         "(Salford: +11..+16 breezy, -15..-21 calm)")
    ap.add_argument("--infra-coherence", type=float, default=0.0, help="share of the infrasound common to all mics")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("-o", "--out", help="output name without _noisy.wav (default: input name)")
    a = ap.parse_args(argv)

    base = a.clean[:-len("_clean.wav")] if a.clean.endswith("_clean.wav") else os.path.splitext(a.clean)[0]
    with open(base + "_clean.json") as f:
        meta = json.load(f)
    import soundfile as sf
    p, fs = sf.read(a.clean, always_2d=True)
    p = p.T
    ch, n = p.shape
    rng = np.random.default_rng(a.seed)
    layers = [s.strip() for s in a.layers.split(",") if s.strip()]
    w = [float(v) for v in a.weights.split(",")] if a.weights else [1.0] * len(layers)
    if len(w) != len(layers):
        sys.exit("--weights needs one value per layer")
    w = np.array(w) / sum(w)

    info = {"layers": [], "seed": a.seed, "snr_definition": "10 log10(P_drone / P_noise), 50-4000 Hz; "
            "P_drone: loudest 1 s at mic 0; P_noise: whole file at mic 0"}
    noise = np.zeros_like(p)
    for name, share in zip(layers, w):
        if name == "real":
            if not a.noise_glob:
                sys.exit("layer 'real' needs --noise-glob")
            files = sorted(glob.glob(a.noise_glob))
            if not files:
                sys.exit(f"no files match {a.noise_glob}")
            x, used = layer_real(rng, files, n, fs, ch, a.coherent)
            info["layers"].append({"layer": "real", "share": share, "glob": a.noise_glob, "segments": used,
                                   "coherent": a.coherent})
        elif name == "pink":
            x = layer_pink(rng, n, ch, a.pink_coherence)
            info["layers"].append({"layer": "pink", "share": share, "coherence": a.pink_coherence})
        elif name == "diffuse":
            pos = meta.get("mics", {}).get("positions_m")
            if pos is None or len(pos) != ch:
                sys.exit("layer 'diffuse' needs the microphone positions in the _clean.json")
            x = layer_diffuse(rng, n, fs, pos)
            info["layers"].append({"layer": "diffuse", "share": share,
                                   "model": "pink, 64 plane waves evenly over the sphere (isotropic field)"})
        elif name == "wind":
            x = layer_wind(rng, n, fs, ch)
            info["layers"].append({"layer": "wind", "share": share})
        else:
            sys.exit(f"unknown layer {name}")
        x = x / np.sqrt(band_power(x[0], fs))                  # unit band power at mic 0
        noise += np.sqrt(share) * x

    p_drone, t_peak = loudest_band_power(p[0], fs)
    if a.snr is not None:
        target = p_drone / 10 ** (a.snr / 10.0)
        info["target_snr_db"] = a.snr
    else:
        target = (2e-5) ** 2 * 10 ** (a.level_db / 10.0)
        info["target_level_db"] = a.level_db
    if layers:
        noise *= np.sqrt(target / band_power(noise[0], fs))
    floor_db = a.floor_db
    if floor_db is None and a.mic != "none":
        from da_gen_physic import device_mics
        cap = device_mics(a.mic)["capsule"]
        floor_db = cap["self_noise_dba_spl"] + 0.5          # A-weighted -> flat 50-8000 Hz, white noise
        info["floor_from"] = f"device/mics/{a.mic}.json: {cap['part']} self-noise {cap['self_noise_dba_spl']} dB(A)"
    if floor_db is not None:
        noise += layer_floor(rng, n, fs, ch, floor_db)
        info["floor_db_spl"] = floor_db
    pn = band_power(noise[0], fs)
    if a.infra_db is not None:
        ref = pn if pn > 0 else (2e-5) ** 2 * 10 ** (a.level_db / 10.0)
        noise += layer_infra(rng, n, fs, ch, coherence=a.infra_coherence) * np.sqrt(ref * 10 ** (a.infra_db / 10.0))
        info["infra"] = {"db_re_band_noise": a.infra_db, "coherence": a.infra_coherence,
                         "model": "(1+(f/2)^2)^-1.25, cut 40 Hz, log-normal gusts 0.5 Np at 0.1 Hz"}
    info.update({"drone_peak_band_db_spl": 10 * np.log10(p_drone / 4e-10), "drone_peak_t_s": t_peak,
                 "noise_band_db_spl": 10 * np.log10(pn / 4e-10) if pn > 0 else None,
                 "snr_db": 10 * np.log10(p_drone / pn) if pn > 0 else None})
    out = (a.out or base) + "_noisy"
    write_wav(out + ".wav", p + noise, fs)
    meta.update({"stage": "noisy", "noise": info, "wav": os.path.basename(out + ".wav"),
                 "clean_wav": os.path.basename(a.clean),
                 "noise_command": " ".join([os.path.basename(sys.argv[0])] + (argv if argv is not None else sys.argv[1:]))})
    with open(out + ".json", "w") as f:
        json.dump(jsonable(meta), f, indent=1)
    print(f"[Gen Stage 2] layers {', '.join(layers) or '-'}{' + floor' if a.floor_db is not None else ''}: "
          f"noise {info['noise_band_db_spl']:.1f} dB SPL, drone peak {info['drone_peak_band_db_spl']:.1f} dB SPL, "
          f"SNR {info['snr_db']:.1f} dB")
    print(f"[Gen Stage 2] Wrote {out}.wav\n[Gen Stage 2] Wrote {out}.json")


if __name__ == "__main__":
    main()
