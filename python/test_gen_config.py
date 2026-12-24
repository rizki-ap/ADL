r"""
test_gen_config.py - generator configuration (da_gen_config.py, da_gen_run.py).

  1. the shipped da_gen_config.toml and the drone library load
  2. unknown sections / keys, wrong types and bad values are errors
  3. --set overrides: numbers, booleans, strings, lists, "none", nested drone.set
  4. later files override earlier ones; overrides beat files
  5. build(): the config reaches the stage objects (drone, path, array, air, options, environment)
  6. da_gen_run.run() gives the same drone signal as calling the scene directly
  7. the resolved config round-trips: loading it again gives the same config

Usage (from D:\GitHub\ADL):  python python\test_gen_config.py
"""
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import da_gen_config as C  # noqa: E402
import da_gen_physic as phys  # noqa: E402
import da_gen_run  # noqa: E402

FAIL = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{'  ' + detail if detail else ''}")
    if not ok:
        FAIL.append(name)


def raises(name, fn):
    try:
        fn()
    except C.ConfigError as e:
        check(name, True, f"({e})")
        return
    check(name, False, "no error raised")


def toml_file(text):
    f = tempfile.NamedTemporaryFile("w", suffix=".toml", delete=False)
    f.write(text)
    f.close()
    return f.name


def to_toml(d):
    """Minimal writer for the resolved config (tables of scalars, lists and inline tables)."""
    def val(v):
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, str):
            return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'
        if isinstance(v, (list, tuple)):
            return "[" + ", ".join(val(x) for x in v) + "]"
        if isinstance(v, dict):
            return "{" + ", ".join(f"{k} = {val(x)}" for k, x in v.items()) + "}"
        return repr(v)
    lines = []
    for sec, t in d.items():
        if sec == "files":
            continue
        lines.append(f"[{sec}]")
        lines += [f"{k} = {val(v)}" for k, v in t.items() if v is not None]
    return "\n".join(lines) + "\n"


def main():
    # 1
    cfg = C.load([C.DEFAULT_CONFIG])
    check("shipped da_gen_config.toml loads", cfg.drone.type in C.library(cfg))
    check("library has the five presets", set(C.library(cfg)) >= {"mini", "mavic", "fpv", "h520e", "m300"})
    check("library presets == da_gen_physic.PRESETS", C.library(cfg)["m300"] == phys.PRESETS["m300"])

    # 2
    raises("unknown section", lambda: C.load([toml_file("[flght]\nheight_m = 3\n")]))
    raises("unknown key", lambda: C.load([], ["flight.hieght_m=3"]))
    raises("source.fs is not settable there", lambda: C.load([], ["source.fs=8000"]))
    raises("wrong type (string for a number)", lambda: C.load([], ["flight.height_m=high"]))
    raises("wrong type (number for a bool)", lambda: C.load([], ["source.absorption=1"]))
    raises("bad path name", lambda: C.load([], ["flight.path=spiral"]))
    raises("unknown drone", lambda: C.load([], ["drone.type=x9"]))
    raises("unknown DroneSpec field", lambda: C.load([], ["drone.set.weight=2"]))
    raises("drone.set wrong type", lambda: C.load([], ["drone.set.mass=heavy"]))
    raises("weights vs layers", lambda: C.load([], ["environment.layers=[\"pink\"]", "environment.weights=[1, 2]"]))
    raises("override without a section", lambda: C.load([], ["seed=3"]))

    # 3
    c = C.load([], ["flight.height_m=50", "run.seed=4", "source.absorption=false", "drone.type=m300",
                    "environment.layers=[\"pink\", \"wind\"]", "environment.snr_db=none", "drone.set.mass=7.5",
                    "source.harm_amp=0.1", "run.fs=8000.0"])
    check("number override", c.flight.height_m == 50.0 and isinstance(c.flight.height_m, float))
    check("int field", c.run.seed == 4 and c.run.fs == 8000 and isinstance(c.run.fs, int))
    check("bool / string / list", c.source.absorption is False and c.drone.type == "m300"
          and c.environment.layers == ("pink", "wind"))
    check("'none' -> None, optional float set", c.environment.snr_db is None and c.source.harm_amp == 0.1)
    check("drone.set nested", c.drone.set == {"mass": 7.5})

    # 4
    f1 = toml_file("[flight]\nheight_m = 20\nspeed_m_s = 5\n[drone]\nset = {mass = 1.0}\n")
    f2 = toml_file("[flight]\nheight_m = 30\n[drone]\nset = {arm = 0.2}\n")
    c = C.load([f1, f2], ["flight.speed_m_s=7"])
    check("later file wins, earlier keys kept", c.flight.height_m == 30 and c.flight.speed_m_s == 7)
    check("drone.set merges across files", c.drone.set == {"mass": 1.0, "arm": 0.2})
    check("files recorded", c.files == [os.path.abspath(f1), os.path.abspath(f2)])

    # 5
    c = C.load([], ["drone.type=h520e", "drone.set.mass=1.983", "flight.path=hover", "flight.offset_m=40",
                    "flight.height_m=25", "sensor.array=line3:2", "sensor.height_m=1.0", "air.temp_c=30",
                    "ground.reflection=0", "run.fs=8000", "run.seed=9", "source.wander=0.2",
                    "environment.enabled=false"])
    spec, path, mics, air, opt, env = C.build(c)
    check("drone + override", spec.name == "h520e" and spec.mass == 1.983)
    check("hover path", np.allclose(path.start, [40, 0, 25]) and path.speed == 0)
    check("array", mics.shape == (3, 3) and np.allclose(mics[:, 2], 1.0))
    check("air", abs(air.c - phys.Air(30, 70).c) < 1e-12)
    check("options", opt.fs == 8000 and opt.fs_src == 48000 and opt.seed == 9 and opt.ground is None
          and opt.wander == 0.2)
    check("environment off", env is None)

    # 6
    c = C.load([], ["drone.type=mini", "run.duration_s=0.3", "flight.speed_m_s=10", "source.n_stations=3",
                    "run.seed=2", "environment.enabled=false"])
    p_drone, p, fs, meta = da_gen_run.run(c, progress=lambda *a: None)
    ref = phys.simulate(phys.PRESETS["mini"], phys.flyover(10, 10, 0.3), phys.mic_array("uma8", 1.2), 0.3,
                        phys.Air(15, 70), phys.Options(seed=2, n_stations=3, ground_sigma=200.0, turb_mu2=2e-6),
                        progress=lambda *a: None)
    check("run() == simulate() (identical samples)", np.array_equal(p_drone, ref.p) and np.array_equal(p, ref.p))
    check("resolved config in the truth file", meta["config"]["drone"]["type"] == "mini"
          and meta["config"]["source"]["n_stations"] == 3)

    # 7
    c = C.load([C.DEFAULT_CONFIG], ["drone.set.mass=1.0", "source.turb_band=[30.0, 500.0]"])
    again = C.load([toml_file(to_toml(C.resolved(c)))])
    check("resolved config round-trips", C.resolved(again) | {"files": []} == C.resolved(c) | {"files": []})

    print("ALL PASS" if not FAIL else f"{len(FAIL)} FAILED: {', '.join(FAIL)}")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
