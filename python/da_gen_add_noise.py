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
import json
import os
import sys


HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from da_gen_io import jsonable, write_wav  # noqa: E402
from da_gen_env import (EnvSpec, band_power, environment, layer_diffuse, layer_floor, layer_infra,  # noqa: E402,F401
                         layer_pink, layer_real, layer_wind, loudest_band_power, pink, read_wav)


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
    layers = tuple(s.strip() for s in a.layers.split(",") if s.strip())
    env = EnvSpec(layers=layers, weights=tuple(float(v) for v in a.weights.split(",")) if a.weights else (),
                  snr_db=a.snr, level_db=a.level_db, noise_glob=a.noise_glob, coherent=a.coherent,
                  pink_coherence=a.pink_coherence, floor_db=a.floor_db, floor_mic=a.mic, infra_db=a.infra_db,
                  infra_coherence=a.infra_coherence, seed=a.seed)
    try:
        noise, info = environment(p, fs, env, meta.get("mics", {}).get("positions_m"))
    except ValueError as e:
        sys.exit(str(e))
    out = (a.out or base) + "_noisy"
    write_wav(out + ".wav", p + noise, fs)
    meta.update({"stage": "noisy", "noise": info, "wav": os.path.basename(out + ".wav"),
                 "clean_wav": os.path.basename(a.clean),
                 "noise_command": " ".join([os.path.basename(sys.argv[0])] + (argv if argv is not None else sys.argv[1:]))})
    with open(out + ".json", "w") as f:
        json.dump(jsonable(meta), f, indent=1)
    print(f"[Gen Stage 2] layers {', '.join(layers) or '-'}{' + floor' if 'floor_db_spl' in info else ''}: "
          f"noise {info['noise_band_db_spl']:.1f} dB SPL, drone peak {info['drone_peak_band_db_spl']:.1f} dB SPL, "
          f"SNR {info['snr_db']:.1f} dB")
    print(f"[Gen Stage 2] Wrote {out}.wav\n[Gen Stage 2] Wrote {out}.json")


if __name__ == "__main__":
    main()
