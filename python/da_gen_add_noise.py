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
    wind    gusty low-frequency noise, independent per microphone (wind on the
            windscreen): band 2-200 Hz, slow amplitude modulation
    floor   microphone self-noise, white, --floor-db dB SPL in 50-8000 Hz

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


def layer_floor(rng, n, fs, ch, level_db):
    x = rng.standard_normal((ch, n))
    p = band_power(x[0], fs, 50.0, min(8000.0, 0.45 * fs))
    return x * (2e-5 * 10 ** (level_db / 20.0)) / np.sqrt(p)


def main(argv=None):
    ap = argparse.ArgumentParser(description="ADL generator stage 2: add environment noise to a _clean.wav")
    ap.add_argument("clean", help="<name>_clean.wav from da_gen_clean_signal.py (its .json must be next to it)")
    ap.add_argument("--layers", default="real,wind", help="comma list of: real, pink, wind (+ floor via --floor-db)")
    ap.add_argument("--weights", default=None, help="power share of each layer, e.g. 0.7,0.3 (default equal)")
    ap.add_argument("--snr", type=float, default=None, help="dB, drone (loudest 1 s, mic 0) to noise, 50-4000 Hz")
    ap.add_argument("--level-db", type=float, default=50.0, help="noise level without --snr, dB SPL in 50-4000 Hz")
    ap.add_argument("--noise-glob", default=None, help="WAV files for the 'real' layer (no drone in them!)")
    ap.add_argument("--coherent", action="store_true", help="'real' layer: same segment on every channel")
    ap.add_argument("--pink-coherence", type=float, default=0.5, help="share of the pink noise common to all mics")
    ap.add_argument("--floor-db", type=float, default=None, help="add microphone self-noise, dB SPL in 50-8000 Hz")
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
    if a.floor_db is not None:
        noise += layer_floor(rng, n, fs, ch, a.floor_db)
        info["floor_db_spl"] = a.floor_db
    pn = band_power(noise[0], fs)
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
