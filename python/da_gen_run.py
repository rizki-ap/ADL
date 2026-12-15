r"""
da_gen_run.py - ADL generator, one run from a TOML config: drone + environment in pascals.

    config (da_gen_config.toml [+ more files] [+ --set overrides])
      -> kinematics -> source -> propagation (da_gen_scene.simulate) -> environment (da_gen_env)
      -> <name>_pa.wav   float32, Pa, one channel per microphone (device microphone order)
         <name>_pa.json  ground truth + the fully resolved config

The _pa.json is ground truth: only the hardware model (da_hw_*), analysis (ana_*) and
tests (test_*) may read it, never a detector (da_det_*) file (architecture.md).
da_gen_clean_signal.py + da_gen_add_noise.py stay as the two-step command-line route.

Examples (from D:\GitHub\ADL):
    python python\da_gen_run.py                                    (python\da_gen_config.toml)
    python python\da_gen_run.py --set drone.type=m300 --set flight.height_m=50 --set run.duration_s=20
    python python\da_gen_run.py my_scene.toml --set environment.snr_db=0 --set run.name=m300_snr0
    python python\da_gen_run.py --sweep flight.offset_m=0,50,100,200 --set drone.type=m300
    python python\da_gen_run.py --print-config                     (resolved config, no run)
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
import da_gen_config as gcfg  # noqa: E402
from da_gen_env import environment  # noqa: E402
from da_gen_io import jsonable, write_wav  # noqa: E402
from da_gen_scene import simulate  # noqa: E402

VERSION = "2.0 (14 Dec 2026)"


def out_name(cfg):
    name = cfg.run.name or f"{cfg.drone.type}_{cfg.flight.path}_s{cfg.run.seed}"
    d = cfg.run.out_dir if os.path.isabs(cfg.run.out_dir) else os.path.join(ROOT, cfg.run.out_dir)
    return os.path.join(d, name)


def run(cfg, command="", progress=print):
    """Simulate one config; returns (p_drone, p_total, fs, meta). Writes nothing."""
    spec, path, mics, air, opt, env = gcfg.build(cfg)
    res = simulate(spec, path, mics, cfg.run.duration_s, air, opt, cfg.run.t_start_s, progress=progress)
    noise, info = (environment(res.p, res.fs, env, mics) if env is not None else (np.zeros_like(res.p), None))
    tr = res.truth
    step = 10                                                     # truth at 10 Hz (from the 100 Hz track)
    meta = {
        "stage": "pa", "generator": "da_gen_run.py", "version": VERSION,
        "created": datetime.datetime.now().isoformat(timespec="seconds"), "command": command,
        "fs": res.fs, "channels": len(mics), "units": "Pa", "t0_s": res.t0, "duration_s": cfg.run.duration_s,
        "config": gcfg.resolved(cfg),
        "drone": asdict(spec),
        "rotor": {"thrust_n": tr["thrust_n"], "torque_nm": tr["torque_nm"], "tilt_deg": tr["tilt_deg"],
                  "tip_mach": tr["tip_mach"], "rpm": tr["rpm"], "bpf_hz": tr["bpf_hz"]},
        "flight": {"path": cfg.flight.path, "speed_m_s": path.speed, "start_m": path.start, "velocity_m_s": path.velocity},
        "air": {"c_m_s": air.c, "rho_kg_m3": air.rho},
        "mics": {"layout": cfg.sensor.array, "positions_m": mics},
        "source_truth": {k: tr[k] for k in ("harm_amp", "harm_slope", "harm_hf_roll", "harm_hf_jitter", "harm_hf_mod",
                                            "load_mod", "turb_fwd", "turbulence")},
        "noise": info,
        "truth": {"note": "reception time t at the microphones; drone position at t; per mic: range from the "
                          "drone at its emission time and the propagation delay",
                  "t_s": tr["t"][::step], "drone_pos_m": tr["pos_at_t"][::step],
                  "range_m": tr["range_m"][:, ::step], "delay_s": (tr["t"] - tr["emission_t"])[:, ::step],
                  "closest_approach_t_s": [float(tr["t"][np.argmin(r)]) for r in tr["range_m"]],
                  "closest_range_m": [float(r.min()) for r in tr["range_m"]]},
    }
    return res.p, res.p + noise, res.fs, meta


def write(cfg, p_drone, p, fs, meta):
    out = out_name(cfg)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    meta = dict(meta, wav=os.path.basename(out + "_pa.wav"))
    write_wav(out + "_pa.wav", p, fs)
    if cfg.run.save_drone_only:
        write_wav(out + "_drone_pa.wav", p_drone, fs)
        meta["drone_only_wav"] = os.path.basename(out + "_drone_pa.wav")
    with open(out + "_pa.json", "w") as f:
        json.dump(jsonable(meta), f, indent=1)
    if cfg.run.plot:
        from da_gen_clean_signal import plot
        plot(p[0], fs, out + "_pa.png", f"{meta['drone']['name']} {cfg.flight.path}, mic 0")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="ADL generator: one run (or a sweep) from a TOML config")
    ap.add_argument("config", nargs="*", help="TOML config files, applied in order (default: python/da_gen_config.toml)")
    ap.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE", help="override, repeatable")
    ap.add_argument("--sweep", metavar="SECTION.KEY=V1,V2,...",
                    help="one run per value; run.name gets _<key><value> appended")
    ap.add_argument("--print-config", action="store_true", help="print the resolved config as JSON and exit")
    ap.add_argument("--list", action="store_true", help="list the drone library and exit")
    a = ap.parse_args(argv)
    files = a.config or [gcfg.DEFAULT_CONFIG]
    command = " ".join([os.path.basename(sys.argv[0])] + (argv if argv is not None else sys.argv[1:]))
    try:
        cfg = gcfg.load(files, a.set)
        runs = [(cfg, "")]
        if a.sweep:
            key, vals = a.sweep.split("=", 1)
            runs = []
            for v in vals.split(","):
                c = gcfg.load(files, a.set + [f"{key}={v}"])
                runs.append((c, f"_{key.split('.')[-1]}{v}"))
    except (gcfg.ConfigError, OSError) as e:
        sys.exit(f"config error: {e}")

    if a.list:
        from da_gen_kin import rotor_loads
        from da_gen_prop import Air
        air = Air(cfg.air.temp_c, cfg.air.rh_pct)
        for k, s in gcfg.library(cfg).items():
            L = rotor_loads(s, air, 0.0)
            print(f"{k:7s} {s.mass:6.3f} kg  {s.n_rotors} x {s.blades} blades  R {s.radius:.3f} m  "
                  f"hover {L.omega * 60 / 2 / np.pi:5.0f} rpm  BPF {L.bpf_hz():6.1f} Hz   {s.note}")
        return
    if a.print_config:
        print(json.dumps(jsonable(gcfg.resolved(cfg)), indent=1))
        return

    for c, suffix in runs:
        if suffix:
            from dataclasses import replace
            c.run = replace(c.run, name=(c.run.name or f"{c.drone.type}_{c.flight.path}_s{c.run.seed}") + suffix)
        print(f"[Gen] {c.drone.type}: {c.flight.path}, height {c.flight.height_m} m, offset {c.flight.offset_m} m, "
              f"array {c.sensor.array}, {c.run.duration_s} s")
        p_drone, p, fs, meta = run(c, command, progress=lambda s: print("[Gen]" + s))
        out = write(c, p_drone, p, fs, meta)
        n = meta["noise"]
        lev = 20 * np.log10(np.sqrt(np.mean(p_drone[0] ** 2)) / 2e-5)
        print(f"[Gen] BPF {np.mean(meta['rotor']['bpf_hz']):.1f} Hz, drone Leq {lev:.1f} dB SPL at mic 0, closest "
              f"{meta['truth']['closest_range_m'][0]:.1f} m" + (f", SNR {n['snr_db']:.1f} dB" if n and n['snr_db'] else ""))
        print(f"[Gen] Wrote {out}_pa.wav + _pa.json")


if __name__ == "__main__":
    main()
