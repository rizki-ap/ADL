r"""
da_gen_config.py - generator configuration: TOML file + command-line overrides -> stage objects.

A run config (da_gen_config.toml, or any file with the same sections) lists only what
differs from the defaults below. Sections and what they feed:

    [run]          output name and folder, duration, sample rate, seed
    [drone]        drone type from the library (gen_lib/drones.toml) + field overrides
    [flight]       trajectory (kinematics stage)
    [sensor]       array from device/mics/<name>.json, its height and heading
    [air]          temperature, humidity (propagation stage)
    [ground]       ground reflection (propagation stage): constant, or impedance (sigma_kpa, v1.7)
    [atmosphere]   turbulence and refraction (propagation stage, v1.7)
    [source]       any da_gen_scene.Options field (loading, fluctuation, ...), except fs / fs_src / seed / ground
    [environment]  noise layers and level (da_gen_env.EnvSpec)

Rules (architecture.md, section 5):
  * unknown sections or keys are an error (a typo must not silently fall back to a default);
  * TOML has no null: leave a key out for "default", or write "none" in an override;
  * overrides: --set section.key=value, value in TOML syntax (10, 0.5, true, "m300", [1, 2]);
    a bare word is taken as a string (--set drone.type=m300);
  * resolved(cfg) gives the full config, recorded in every output's _pa.json.
Part of the generator (da_gen_*); see architecture.md.
"""
import os
import tomllib
import numpy as np
from dataclasses import MISSING, asdict, dataclass, field, fields, replace

from da_gen_drone import DroneSpec, load_library
from da_gen_env import EnvSpec
from da_gen_scene import Options

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG = os.path.join(HERE, "da_gen_config.toml")


@dataclass
class RunCfg:
    name: str = ""                  # output name without _pa.wav; "" = <drone>_<path>_s<seed>
    out_dir: str = "dataset/synth"  # relative to the repo root
    duration_s: float = 10.0        # flyover: closest approach in the middle
    fs: int = 16000
    oversample: int = 6             # internal source rate = oversample * fs
    seed: int = 0                   # scene random numbers (environment has its own seed)
    t_start_s: float = 0.0
    save_drone_only: bool = False   # also write <name>_drone_pa.wav (no environment)
    plot: bool = False


@dataclass
class DroneCfg:
    type: str = "mavic"
    library: str = "gen_lib/drones.toml"   # relative to the python folder
    set: dict = field(default_factory=dict)   # DroneSpec field overrides, e.g. {mass = 1.2}


@dataclass
class FlightCfg:
    path: str = "flyover"           # flyover | hover | circle | climb | waypoints (v1.7: the last three
                                    # are flown with the flight physics: thrust vector, climb inflow)
    height_m: float = 10.0          # climb: start height
    speed_m_s: float = 15.0         # flyover, circle
    offset_m: float = 0.0           # flyover: lateral offset of the track; hover, climb: horizontal
                                    # distance; circle: distance of the orbit centre along x
    heading_deg: float = 0.0        # flyover: flight direction (0 = +x); hover: yaw; circle: start angle
    radius_m: float = 100.0         # circle
    climb_to_m: float = 60.0        # climb: end height (below the start height = descent)
    climb_rate_m_s: float = 3.0     # climb
    waypoints: list = field(default_factory=list)   # waypoints: [[t_s, x, y, z], ...] (cubic spline)


@dataclass
class SensorCfg:
    array: str = "uma8"             # device/mics/<name>.json | single | salford | lineN:d
    height_m: float = 1.2
    heading_deg: float = 0.0        # rotation of the array's x axis from the scene x axis


@dataclass
class AirCfg:
    temp_c: float = 15.0
    rh_pct: float = 70.0


@dataclass
class GroundCfg:
    reflection: float = 0.8         # 0 = free field; used when sigma_kpa = 0
    sigma_kpa: float = 200.0        # v1.7: flow resistivity (grass 200, earth 2000, asphalt 20000):
                                    # frequency- and angle-dependent reflection; 0 = constant reflection
                                    # (default grass: DDL tone levels within 1.7 dB to 160 m)


@dataclass
class AtmosphereCfg:
    turbulence_mu2: float = 2e-6    # v1.7: refractive-index variance (0 = off; 1e-6 calm, 5e-6 sunny day)
    turbulence_outer_m: float = 1.1
    turbulence_speed_m_s: float = 2.0
    wind_m_s: float = 0.0           # v1.7: wind at 10 m for refraction (0 = off): upwind shadow zone
    wind_dir_deg: float = 0.0       # direction the wind blows toward (scene x = 0 deg)
    temp_log_b: float = 0.0         # temperature part of c(z) = c0 + b ln(z / z0), m/s (< 0 sunny day)
    roughness_m: float = 0.05


@dataclass
class EnvCfg(EnvSpec):
    enabled: bool = True


SOURCE_EXCLUDED = ("fs", "fs_src", "seed", "ground", "ground_sigma", "turb_mu2", "turb_L", "turb_v",
                   "refr_wind", "refr_wind_dir_deg", "refr_temp_b", "refr_z0")
SECTIONS = {"run": RunCfg, "drone": DroneCfg, "flight": FlightCfg, "sensor": SensorCfg, "air": AirCfg,
            "ground": GroundCfg, "atmosphere": AtmosphereCfg, "source": Options, "environment": EnvCfg}


@dataclass
class GenConfig:
    run: RunCfg = field(default_factory=RunCfg)
    drone: DroneCfg = field(default_factory=DroneCfg)
    flight: FlightCfg = field(default_factory=FlightCfg)
    sensor: SensorCfg = field(default_factory=SensorCfg)
    air: AirCfg = field(default_factory=AirCfg)
    ground: GroundCfg = field(default_factory=GroundCfg)
    atmosphere: AtmosphereCfg = field(default_factory=AtmosphereCfg)
    source: Options = field(default_factory=Options)
    environment: EnvCfg = field(default_factory=EnvCfg)
    files: list = field(default_factory=list)      # config files read, in order


class ConfigError(ValueError):
    pass


def _coerce(cls, key, value):
    """Check and convert a value for field `key` of dataclass `cls` (TOML types -> the field's type)."""
    f = {x.name: x for x in fields(cls)}[key]
    kind = f.type if isinstance(f.type, type) else {"float": float, "int": int, "bool": bool, "str": str,
                                                    "tuple": tuple, "dict": dict}.get(str(f.type), object)
    if isinstance(value, str) and value.lower() == "none":
        return None
    if kind is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"{key}: expected true/false, got {value!r}")
        return value
    if kind is int:
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        if not isinstance(value, int) or isinstance(value, bool):
            raise ConfigError(f"{key}: expected an integer, got {value!r}")
        return value
    if kind is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{key}: expected a number, got {value!r}")
        return float(value)
    if kind is str:
        if not isinstance(value, str):
            raise ConfigError(f"{key}: expected a string, got {value!r}")
        return value
    if kind is tuple:
        if not isinstance(value, (list, tuple)):
            raise ConfigError(f"{key}: expected a list, got {value!r}")
        return tuple(value)
    if kind is dict:
        if not isinstance(value, dict):
            raise ConfigError(f"{key}: expected a table, got {value!r}")
        return dict(value)
    return value


def _apply(cfg, table, where):
    for sec, vals in table.items():
        if sec not in SECTIONS:
            raise ConfigError(f"{where}: unknown section [{sec}] (known: {', '.join(SECTIONS)})")
        if not isinstance(vals, dict):
            raise ConfigError(f"{where}: [{sec}] must be a table")
        cls = SECTIONS[sec]
        names = {f.name for f in fields(cls)}
        upd = {}
        for k, v in vals.items():
            if k not in names or (sec == "source" and k in SOURCE_EXCLUDED):
                hint = " (set it in [run] or [ground])" if sec == "source" and k in SOURCE_EXCLUDED else ""
                raise ConfigError(f"{where}: unknown key {sec}.{k}{hint}")
            try:
                upd[k] = _coerce(cls, k, v)
            except ConfigError as e:
                raise ConfigError(f"{where}: {sec}.{e}") from None
        cur = getattr(cfg, sec)
        if sec == "drone" and "set" in upd:
            upd["set"] = {**cur.set, **upd["set"]}
        setattr(cfg, sec, replace(cur, **upd))
    return cfg


def parse_override(text):
    """'section.key=value' -> {section: {key: value}}; value in TOML syntax, bare words as strings."""
    if "=" not in text or "." not in text.split("=", 1)[0]:
        raise ConfigError(f"override {text!r}: use section.key=value")
    lhs, rhs = text.split("=", 1)
    parts = [p.strip() for p in lhs.split(".")]
    try:
        value = tomllib.loads(f"v = {rhs.strip()}")["v"]
    except tomllib.TOMLDecodeError:
        value = rhs.strip()
    out = value
    for p in reversed(parts[1:]):
        out = {p: out}
    return {parts[0]: out}


def load(paths=(), overrides=()):
    """GenConfig from defaults <- each TOML file in order <- each 'section.key=value' override."""
    cfg = GenConfig()
    if isinstance(paths, str):
        paths = [paths]
    for p in paths:
        with open(p, "rb") as f:
            try:
                table = tomllib.load(f)
            except tomllib.TOMLDecodeError as e:
                raise ConfigError(f"{p}: {e}") from None
        _apply(cfg, table, p)
        cfg.files.append(os.path.abspath(p))
    for o in overrides:
        _apply(cfg, parse_override(o), f"--set {o}")
    validate(cfg)
    return cfg


def validate(cfg):
    if cfg.flight.path not in ("flyover", "hover", "circle", "climb", "waypoints"):
        raise ConfigError(f"flight.path: flyover, hover, circle, climb or waypoints, not {cfg.flight.path!r}")
    if cfg.flight.path == "waypoints" and len(cfg.flight.waypoints) < 2:
        raise ConfigError("flight.waypoints: at least two [t_s, x, y, z] points")
    if cfg.run.duration_s <= 0 or cfg.run.fs <= 0 or cfg.run.oversample < 1:
        raise ConfigError("run: duration_s and fs must be > 0, oversample >= 1")
    lib = library(cfg)
    if cfg.drone.type not in lib:
        raise ConfigError(f"drone.type {cfg.drone.type!r} not in {cfg.drone.library} ({', '.join(lib)})")
    bad = set(cfg.drone.set) - {f.name for f in fields(DroneSpec)}
    if bad:
        raise ConfigError(f"drone.set: unknown DroneSpec field(s) {', '.join(sorted(bad))}")
    try:
        cfg.drone.set = {k: _coerce(DroneSpec, k, v) for k, v in cfg.drone.set.items()}
    except ConfigError as e:
        raise ConfigError(f"drone.set.{e}") from None
    env = cfg.environment
    if env.weights and len(env.weights) != len(env.layers):
        raise ConfigError("environment.weights needs one value per layer")
    unknown = set(env.layers) - {"real", "pink", "diffuse", "wind"}
    if unknown:
        raise ConfigError(f"environment.layers: unknown {', '.join(sorted(unknown))}")


def library(cfg):
    p = cfg.drone.library if os.path.isabs(cfg.drone.library) else os.path.join(HERE, cfg.drone.library)
    return load_library(p)


def resolved(cfg):
    """The full configuration as plain data (every field, defaults included)."""
    d = {sec: asdict(getattr(cfg, sec)) for sec in SECTIONS}
    for k in SOURCE_EXCLUDED:
        d["source"].pop(k)
    d["files"] = list(cfg.files)
    return d


def build(cfg):
    """Stage objects: (spec, path, mics, air, opt, env)."""
    from da_gen_array import mic_array
    from da_gen_kin import Track, circle, climb, flyover, hover
    from da_gen_prop import Air
    spec = library(cfg)[cfg.drone.type]
    if cfg.drone.set:
        spec = replace(spec, **cfg.drone.set)
    fl = cfg.flight
    if fl.path == "hover":
        path = hover(fl.offset_m, 0.0, fl.height_m, fl.heading_deg)
    elif fl.path == "circle":
        path = circle(fl.radius_m, fl.height_m, fl.speed_m_s, cfg.run.duration_s, (fl.offset_m, 0.0), fl.heading_deg)
    elif fl.path == "climb":
        path = climb(fl.offset_m, 0.0, fl.height_m, fl.climb_to_m, fl.climb_rate_m_s)
    elif fl.path == "waypoints":
        w = np.asarray(fl.waypoints, float)
        path = Track(w[:, 0], w[:, 1:4], yaw_deg=fl.heading_deg)
    else:
        path = flyover(fl.height_m, fl.speed_m_s, cfg.run.duration_s, fl.offset_m, fl.heading_deg)
    mics = mic_array(cfg.sensor.array, cfg.sensor.height_m, cfg.sensor.heading_deg)
    air = Air(cfg.air.temp_c, cfg.air.rh_pct)
    src = {k: v for k, v in asdict(cfg.source).items() if k not in SOURCE_EXCLUDED}
    opt = Options(**src, fs=cfg.run.fs, fs_src=cfg.run.oversample * cfg.run.fs, seed=cfg.run.seed,
                  ground=cfg.ground.reflection or None, ground_sigma=cfg.ground.sigma_kpa or None,
                  turb_mu2=cfg.atmosphere.turbulence_mu2, turb_L=cfg.atmosphere.turbulence_outer_m,
                  turb_v=cfg.atmosphere.turbulence_speed_m_s, refr_wind=cfg.atmosphere.wind_m_s,
                  refr_wind_dir_deg=cfg.atmosphere.wind_dir_deg, refr_temp_b=cfg.atmosphere.temp_log_b,
                  refr_z0=cfg.atmosphere.roughness_m)
    env = EnvSpec(**{k: v for k, v in asdict(cfg.environment).items() if k != "enabled"}) if cfg.environment.enabled else None
    return spec, path, mics, air, opt, env
