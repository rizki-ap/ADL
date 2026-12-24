r"""
da_hw_run.py - hardware model front end: <name>_pa.wav (Pa, from the generator) -> <name>.wav (counts) + <name>_hw.json.

    capsule (da_hw_mic: sensitivity, tolerance, roll-off, self-noise, overload)
    -> converter (da_hw_adc: PDM front end response, s16; or --bitexact through verilog/model)

Reads only the pressure WAV and the device file; never the generator's JSON. The _hw.json holds
the hardware settings and the random gain offsets drawn, nothing about the scene.

Usage (from D:\GitHub\ADL):
    python python\da_hw_run.py out\scene_pa.wav --device ring16 [--seed 1] [--bitexact] [--no-noise]
"""
import argparse
import json
import os
import sys

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import da_hw_adc as adc  # noqa: E402
import da_hw_mic as mic  # noqa: E402


def run(p_pa, fs, device, seed=1, exact=False, noise=True):
    cap = mic.Capsule.from_device(device)
    bits = 16 if exact else int(json.load(open(os.path.join(mic.DEVICE_DIR, device + ".json"))).get("board", {}).get("bits", 16))
    x, info = mic.capsule_output(p_pa, fs, cap, seed, noise)
    y = adc.bitexact(x, fs) if exact else adc.fast(x, fs, bits)
    info.update({"device": device, "seed": seed, "converter": "bitexact" if exact else "fast", "fs": adc.FS_OUT,
                 "bits": bits, "format": f"int{bits} counts, 2^{bits - 1} = full scale"})
    return y, info


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("wav")
    ap.add_argument("--device", default="uma8")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--bitexact", action="store_true")
    ap.add_argument("--no-noise", action="store_true")
    a = ap.parse_args()
    p, fs = sf.read(a.wav, always_2d=True)
    y, info = run(p.T, fs, a.device, a.seed, a.bitexact, not a.no_noise)
    base = a.wav[:-7] if a.wav.endswith("_pa.wav") else os.path.splitext(a.wav)[0]
    sf.write(base + ".wav", (y.astype(np.int32) << (32 - info["bits"])).T if info["bits"] > 16 else y.T,
             adc.FS_OUT, subtype="PCM_24" if info["bits"] > 16 else "PCM_16")
    with open(base + "_hw.json", "w") as f:
        json.dump(info, f, indent=1)
    lev = 20 * np.log10(np.sqrt(np.mean(y.astype(float) ** 2)) / 2.0 ** (info["bits"] - 1) + 1e-12)
    print(f"[HW] {a.device}: wrote {base}.wav ({y.shape[0]} ch, {lev:.1f} dBFS rms, "
          f"{info['clipped_samples']} clipped) + {os.path.basename(base)}_hw.json")


if __name__ == "__main__":
    main()
