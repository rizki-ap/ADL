r"""
da_gen_env.py - generator stage ENVIRONMENT: noise layers in pascals.

  pink      1/f noise, part common to all mics (coherence)
  diffuse   pink ambient noise as an isotropic field: plane waves from 64 directions,
            each delayed per mic - the physical inter-mic coherence (use for arrays)
  wind      gusty 2-200 Hz noise on each windscreen, independent per mic
  infra     wind-pressure infrasound below ~50 Hz (fitted to Salford), independent per mic
  real      segments of real no-drone recordings
  floor     microphone self-noise (white), dB SPL in 50-8000 Hz
Levels: band_power / loudest_band_power in 50-4000 Hz (the SNR definition).
Deterministic sources (other drones, a road) belong in the scene; this stage adds random fields.
Part of the generator (da_gen_*); see architecture.md.
"""
import os
from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt, sosfiltfilt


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


# ---------------------------------------------------------------- the environment stage
@dataclass
class EnvSpec:
    """Noise added to the drone signal. Levels in 50-4000 Hz at mic 0 (the SNR definition)."""
    layers: tuple = ("real", "wind")   # real, pink, diffuse, wind
    weights: tuple = ()                # power share of each layer (empty = equal)
    snr_db: float = None               # drone (loudest 1 s, mic 0) to noise; None = use level_db
    level_db: float = 50.0             # noise level when snr_db is None, dB SPL
    noise_glob: str = None             # WAV files for the 'real' layer (no drone in them)
    coherent: bool = False             # 'real': same segment on every channel
    pink_coherence: float = 0.5        # share of the pink noise common to all mics
    floor_db: float = None             # microphone self-noise, dB SPL 50-8000 Hz; None = from floor_mic
    floor_mic: str = "uma8"            # device/mics/<name>.json for the floor; "none" = no floor
    infra_db: float = None             # 1-50 Hz infrasound power re the 50-4000 Hz noise; None = off
    infra_coherence: float = 0.0
    seed: int = 1


def capsule_floor_db(name):
    """Flat 50-8000 Hz floor (dB SPL) from the capsule self-noise in device/mics/<name>.json."""
    from da_gen_array import device_mics
    cap = device_mics(name)["capsule"]
    return cap["self_noise_dba_spl"] + 0.5, f"device/mics/{name}.json: {cap['part']} self-noise {cap['self_noise_dba_spl']} dB(A)"


def environment(p, fs, env, positions=None):
    """Noise (same shape as p, Pa) for the drone signal p (n_mics, n), and a description of it.
    positions: mic positions (n_mics, 3), needed by the 'diffuse' layer."""
    import glob as _glob
    ch, n = p.shape
    rng = np.random.default_rng(env.seed)
    layers = [s for s in env.layers if s]
    w = list(env.weights) if env.weights else [1.0] * len(layers)
    if len(w) != len(layers):
        raise ValueError("environment weights need one value per layer")
    w = np.array(w, float) / sum(w) if layers else np.array([])

    info = {"layers": [], "seed": env.seed, "snr_definition": "10 log10(P_drone / P_noise), 50-4000 Hz; "
            "P_drone: loudest 1 s at mic 0; P_noise: whole file at mic 0"}
    noise = np.zeros_like(p)
    for name, share in zip(layers, w):
        if name == "real":
            if not env.noise_glob:
                raise ValueError("layer 'real' needs noise_glob")
            files = sorted(_glob.glob(env.noise_glob))
            if not files:
                raise ValueError(f"no files match {env.noise_glob}")
            x, used = layer_real(rng, files, n, fs, ch, env.coherent)
            info["layers"].append({"layer": "real", "share": share, "glob": env.noise_glob, "segments": used,
                                   "coherent": env.coherent})
        elif name == "pink":
            x = layer_pink(rng, n, ch, env.pink_coherence)
            info["layers"].append({"layer": "pink", "share": share, "coherence": env.pink_coherence})
        elif name == "diffuse":
            if positions is None or len(positions) != ch:
                raise ValueError("layer 'diffuse' needs the microphone positions")
            x = layer_diffuse(rng, n, fs, positions)
            info["layers"].append({"layer": "diffuse", "share": share,
                                   "model": "pink, 64 plane waves evenly over the sphere (isotropic field)"})
        elif name == "wind":
            x = layer_wind(rng, n, fs, ch)
            info["layers"].append({"layer": "wind", "share": share})
        else:
            raise ValueError(f"unknown layer {name}")
        x = x / np.sqrt(band_power(x[0], fs))                  # unit band power at mic 0
        noise += np.sqrt(share) * x

    p_drone, t_peak = loudest_band_power(p[0], fs)
    if env.snr_db is not None:
        target = p_drone / 10 ** (env.snr_db / 10.0)
        info["target_snr_db"] = env.snr_db
    else:
        target = (2e-5) ** 2 * 10 ** (env.level_db / 10.0)
        info["target_level_db"] = env.level_db
    if layers:
        noise *= np.sqrt(target / band_power(noise[0], fs))
    floor_db = env.floor_db
    if floor_db is None and env.floor_mic and env.floor_mic != "none":
        floor_db, info["floor_from"] = capsule_floor_db(env.floor_mic)
    if floor_db is not None:
        noise += layer_floor(rng, n, fs, ch, floor_db)
        info["floor_db_spl"] = floor_db
    pn = band_power(noise[0], fs)
    if env.infra_db is not None:
        ref = pn if pn > 0 else (2e-5) ** 2 * 10 ** (env.level_db / 10.0)
        noise += layer_infra(rng, n, fs, ch, coherence=env.infra_coherence) * np.sqrt(ref * 10 ** (env.infra_db / 10.0))
        info["infra"] = {"db_re_band_noise": env.infra_db, "coherence": env.infra_coherence,
                         "model": "(1+(f/2)^2)^-1.25, cut 40 Hz, log-normal gusts 0.5 Np at 0.1 Hz"}
    info.update({"drone_peak_band_db_spl": 10 * np.log10(p_drone / 4e-10), "drone_peak_t_s": t_peak,
                 "noise_band_db_spl": 10 * np.log10(pn / 4e-10) if pn > 0 else None,
                 "snr_db": 10 * np.log10(p_drone / pn) if pn > 0 else None})
    return noise, info
