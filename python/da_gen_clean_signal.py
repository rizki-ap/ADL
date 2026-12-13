r"""
da_gen_clean_signal.py - generator stage 1: physics only, no noise.

A multirotor drone (preset or custom) hovers or flies a straight line past one
or more microphones. Output, like GSL's gs_gen_clean_signal.py:
    <name>_clean.wav    float32, actual pascals (not normalised), one channel per microphone
    <name>_clean.json   every parameter used + ground truth (drone track, ranges,
                        arrival delays, rpm / blade-pass frequency per rotor)

The .json is ground truth: only generator stages, analysis (ana_*) and tests
(test_*) may read it, never a detector (da_det_*) file.

Examples (from D:\GitHub\ADL):
    python python\da_gen_clean_signal.py --drone mavic --path flyover --height 10 --speed 15 -o dataset\synth\mavic_fly
    python python\da_gen_clean_signal.py --drone m300 --path hover --height 30 --offset 50 --duration 10
    python python\da_gen_clean_signal.py --drone fpv --path flyover --speed 25 --mics salford --plot
    python python\da_gen_clean_signal.py --list
"""
import argparse
import datetime
import json
import os
import sys
from dataclasses import asdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import da_gen_physic as phys  # noqa: E402

VERSION = "1.0 (12 Dec 2026)"


def write_wav(path, p, fs):
    import soundfile as sf
    sf.write(path, np.asarray(p, np.float32).T, fs, subtype="FLOAT")


def jsonable(v):
    if isinstance(v, dict):
        return {k: jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [jsonable(x) for x in v]
    if isinstance(v, np.ndarray):
        return jsonable(v.tolist())
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else round(float(v), 6)
    if isinstance(v, np.integer):
        return int(v)
    return v


def main(argv=None):
    ap = argparse.ArgumentParser(description="ADL generator stage 1: physics-based drone sound (no noise)")
    ap.add_argument("--drone", default="mavic", help="preset: " + ", ".join(phys.PRESETS))
    ap.add_argument("--mass", type=float, help="override take-off mass (kg), e.g. with payload")
    ap.add_argument("--path", choices=["hover", "flyover"], default="flyover")
    ap.add_argument("--height", type=float, default=10.0, help="m above ground")
    ap.add_argument("--speed", type=float, default=15.0, help="m/s (flyover)")
    ap.add_argument("--offset", type=float, default=0.0,
                    help="m: flyover - lateral offset of the track from the microphones; hover - horizontal distance")
    ap.add_argument("--heading", type=float, default=0.0, help="deg, flight direction (0 = +x)")
    ap.add_argument("--duration", type=float, default=10.0, help="s of audio (flyover: closest approach in the middle)")
    ap.add_argument("--mics", default="uma8",
                    help="uma8 (default: the miniDSP UMA-8, device/mics/uma8.json) or another device file name | "
                         "single | salford | lineN:d (N mics, d m apart across the track)")
    ap.add_argument("--array-heading", type=float, default=0.0,
                    help="deg: device arrays only - rotation of the array's x axis from the flight direction")
    ap.add_argument("--mic-height", type=float, default=1.2, help="m (0.01 = ground plate, as Salford)")
    ap.add_argument("--ground", type=float, default=0.8, help="reflection coefficient, 0 = free field")
    ap.add_argument("--no-absorption", action="store_true")
    ap.add_argument("--no-thickness", action="store_true")
    ap.add_argument("--temp", type=float, default=15.0, help="air temperature, deg C")
    ap.add_argument("--rh", type=float, default=70.0, help="relative humidity, %%")
    ap.add_argument("--arm-depth", type=float, default=phys.Options.arm_depth)
    ap.add_argument("--turbulence", type=float, default=phys.Options.turbulence)
    ap.add_argument("--selfnoise", type=float, default=phys.Options.selfnoise)
    ap.add_argument("--rpm-jitter", type=float, default=phys.Options.rpm_jitter)
    ap.add_argument("--stations", type=int, default=phys.Options.n_stations)
    ap.add_argument("--fs", type=int, default=16000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("-o", "--out", help="output name without _clean.wav (default dataset/synth/<drone>_<path>_s<seed>)")
    ap.add_argument("--plot", action="store_true", help="also save <name>_clean.png (spectrogram of mic 0)")
    ap.add_argument("--list", action="store_true", help="list the drone presets and exit")
    a = ap.parse_args(argv)

    if a.list:
        air = phys.Air(a.temp, a.rh)
        for k, s in phys.PRESETS.items():
            L = phys.rotor_loads(s, air, 0.0)
            print(f"{k:7s} {s.mass:6.3f} kg  {s.n_rotors} x {s.blades} blades  R {s.radius:.3f} m  "
                  f"hover {L.omega * 60 / 2 / np.pi:5.0f} rpm  BPF {L.bpf_hz():6.1f} Hz  tip Mach {L.omega * s.radius / air.c:.2f}"
                  f"   {s.note}")
        return
    if a.drone not in phys.PRESETS:
        sys.exit(f"unknown drone {a.drone}; presets: {', '.join(phys.PRESETS)}")
    spec = phys.PRESETS[a.drone]
    if a.mass:
        spec = phys.replace(spec, mass=a.mass)
    air = phys.Air(a.temp, a.rh)
    if a.path == "hover":
        path = phys.hover(a.offset, 0.0, a.height, a.heading)
    else:
        path = phys.flyover(a.height, a.speed, a.duration, a.offset, a.heading)
    mics = phys.mic_array(a.mics, a.mic_height, a.array_heading)
    opt = phys.Options(fs=a.fs, fs_src=6 * a.fs, n_stations=a.stations, thickness=not a.no_thickness,
                       arm_depth=a.arm_depth, turbulence=a.turbulence, selfnoise=a.selfnoise,
                       rpm_jitter=a.rpm_jitter, ground=a.ground or None, absorption=not a.no_absorption, seed=a.seed)
    out = a.out or os.path.join(ROOT, "dataset", "synth", f"{a.drone}_{a.path}_s{a.seed}")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)

    print(f"[Gen Stage 1] {spec.name}: {a.path}, height {a.height} m, speed {path.speed} m/s, "
          f"{len(mics)} mic(s), {a.duration} s")
    res = phys.simulate(spec, path, mics, a.duration, air, opt)
    wav = out + "_clean.wav"
    write_wav(wav, res.p, res.fs)

    tr = res.truth
    step = 10                                                     # truth at 10 Hz (from the 100 Hz track)
    closest = [float(tr["t"][np.argmin(r)]) for r in tr["range_m"]]
    meta = {
        "stage": "clean", "generator": "da_gen_clean_signal.py", "version": VERSION,
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "command": " ".join([os.path.basename(sys.argv[0])] + (argv if argv is not None else sys.argv[1:])),
        "wav": os.path.basename(wav), "fs": res.fs, "channels": len(mics), "units": "Pa", "t0_s": res.t0,
        "duration_s": a.duration,
        "drone": asdict(spec),
        "rotor": {"thrust_n": tr["thrust_n"], "torque_nm": tr["torque_nm"], "tilt_deg": tr["tilt_deg"],
                  "tip_mach": tr["tip_mach"], "rpm": tr["rpm"], "bpf_hz": tr["bpf_hz"]},
        "flight": {"path": a.path, "height_m": a.height, "speed_m_s": path.speed, "heading_deg": a.heading,
                   "offset_m": a.offset, "start_m": path.start, "velocity_m_s": path.velocity},
        "air": {"temp_c": a.temp, "rh_pct": a.rh, "c_m_s": air.c, "rho_kg_m3": air.rho},
        "mics": {"layout": a.mics, "positions_m": mics, "ground_reflection": a.ground,
                 **({"device": f"device/mics/{a.mics}.json", "array_heading_deg": a.array_heading,
                     "channels": "one per microphone, in the device's microphone order (not the raw file layout)"}
                    if a.mics not in ("single", "salford") and not a.mics.startswith("line") else {})},
        "options": asdict(opt),
        "truth": {"note": "reception time t at the microphones; drone position at t; per mic: range from the "
                          "drone at its emission time and the propagation delay",
                  "t_s": tr["t"][::step], "drone_pos_m": tr["pos_at_t"][::step],
                  "range_m": tr["range_m"][:, ::step], "delay_s": (tr["t"] - tr["emission_t"])[:, ::step],
                  "closest_approach_t_s": closest,
                  "closest_range_m": [float(r.min()) for r in tr["range_m"]]},
    }
    with open(out + "_clean.json", "w") as f:
        json.dump(jsonable(meta), f, indent=1)
    lev = 20 * np.log10(np.sqrt(np.mean(res.p[0] ** 2)) / 2e-5)
    print(f"[Gen Stage 1] BPF {np.mean(tr['bpf_hz']):.1f} Hz (rotors {', '.join(f'{b:.1f}' for b in tr['bpf_hz'])}), "
          f"tip Mach {tr['tip_mach']:.2f}, mic 0 Leq {lev:.1f} dB SPL, closest {meta['truth']['closest_range_m'][0]:.1f} m")
    print(f"[Gen Stage 1] Wrote {wav}\n[Gen Stage 1] Wrote {out}_clean.json")
    if a.plot:
        plot(res.p[0], res.fs, out + "_clean.png", f"{spec.name} {a.path}, mic 0")
        print(f"[Gen Stage 1] Wrote {out}_clean.png")


def plot(x, fs, fn, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.signal import spectrogram
    f, t, S = spectrogram(x, fs, nperseg=2048, noverlap=1536)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.pcolormesh(t, f, 10 * np.log10(S / 4e-10 + 1e-12), shading="auto", cmap="magma",
                  vmin=np.percentile(10 * np.log10(S / 4e-10 + 1e-12), 40))
    ax.set_ylim(0, min(4000, fs / 2))
    ax.set_xlabel("time (s)")
    ax.set_ylabel("frequency (Hz)")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(fn, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
