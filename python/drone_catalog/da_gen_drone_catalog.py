"""
ADL drone catalogue: 10 representative multirotor platforms.

Designed as a drop-in preset catalogue for ADL's existing da_gen_physic.py.
The catalogue intentionally separates:
  * published manufacturer dimensions / mass;
  * engineering estimates needed by the reduced-order rotor model;
  * quantities that must be measured or calibrated (especially RPM and C_T).

Usage:
    import da_gen_drone_catalog as catalog
    import da_gen_physic as phys

    spec = catalog.get_spec("dji_mini_4_pro")
    air = phys.Air(20, 70)
    loads = phys.rotor_loads(spec, air, speed=0.0)
    print(catalog.describe("dji_mini_4_pro", loads))

Do not treat estimated arm/chord/C_T values as manufacturer specifications.
For publication-quality synthesis, calibrate rotor RPM and acoustic levels against
real recordings for each aircraft/propeller/battery/payload configuration.
"""
from dataclasses import asdict
from copy import deepcopy

try:
    from .da_gen_physic import DroneSpec
except ImportError:
    from da_gen_physic import DroneSpec


# Metadata status:
# "published" = manufacturer-published value or direct conversion.
# "estimated" = engineering prior, not a manufacturer specification.
# "unknown" = must be measured / identified from recordings.
CATALOG = {
    "dji_mini_4_pro": {
        "manufacturer": "DJI", "model": "Mini 4 Pro", "family": "small_consumer",
        "source_context": "ground_observed",
        "mass_kg": 0.249, "mass_status": "published",
        "rotor_count": 4, "blades_per_rotor": 2,
        "prop_diameter_m": 0.1524, "prop_diameter_status": "published",
        "arm_radius_m": 0.105, "arm_radius_status": "estimated",
        "blade_chord_m": 0.012, "blade_chord_status": "estimated",
        "ct": 0.012, "ct_status": "generic_prior",
        "cd0": 0.02, "cda_m2": 0.008,
        "rotor_height_m": 0.025, "arm_width_m": 0.012,
        "notes": "DJI propeller table lists 6030F, 6.0 x 3.0 in. Mass is standard aircraft mass; battery/configuration can change it.",
        "sources": ["https://www.dji.com/support/product/mini-4-pro",
                    "https://repair.dji.com/help/content?customId=01700006559&lang=en&paperDocType=ARTICLE&re=US&spaceId=17"]
    },
    "dji_mini_3_pro": {
        "manufacturer": "DJI", "model": "Mini 3 Pro", "family": "small_consumer",
        "source_context": "ground_observed",
        "mass_kg": 0.249, "mass_status": "published",
        "rotor_count": 4, "blades_per_rotor": 2,
        "prop_diameter_m": 0.1524, "prop_diameter_status": "published",
        "arm_radius_m": 0.105, "arm_radius_status": "estimated",
        "blade_chord_m": 0.012, "blade_chord_status": "estimated",
        "ct": 0.012, "ct_status": "generic_prior",
        "cd0": 0.02, "cda_m2": 0.008,
        "rotor_height_m": 0.025, "arm_width_m": 0.012,
        "notes": "DJI 6030F propeller family; similar geometric class to Mini 4 Pro. Verify exact aircraft/propeller revision.",
        "sources": ["https://www.dji.com/mini-3-pro/specs",
                    "https://repair.dji.com/help/content?customId=01700006559&lang=en&paperDocType=ARTICLE&re=US&spaceId=17"]
    },
    "dji_air_3": {
        "manufacturer": "DJI", "model": "Air 3", "family": "medium_consumer",
        "source_context": "ground_observed",
        "mass_kg": 0.720, "mass_status": "published",
        "rotor_count": 4, "blades_per_rotor": 2,
        "prop_diameter_m": 0.2210, "prop_diameter_status": "published",
        "arm_radius_m": 0.165, "arm_radius_status": "estimated",
        "blade_chord_m": 0.018, "blade_chord_status": "estimated",
        "ct": 0.012, "ct_status": "generic_prior",
        "cd0": 0.02, "cda_m2": 0.014,
        "rotor_height_m": 0.035, "arm_width_m": 0.018,
        "notes": "DJI propeller table lists 8747F, 8.7 x 4.7 in. Arm radius/chord are modelling estimates.",
        "sources": ["https://www.dji.com/air-3/specs",
                    "https://repair.dji.com/help/content?customId=01700006559&lang=en&paperDocType=ARTICLE&re=US&spaceId=17"]
    },
    "dji_mavic_3_cine": {
        "manufacturer": "DJI", "model": "Mavic 3 Cine", "family": "prosumer",
        "source_context": "ground_observed",
        "mass_kg": 0.899, "mass_status": "published",
        "rotor_count": 4, "blades_per_rotor": 2,
        "prop_diameter_m": 0.2388, "prop_diameter_status": "published",
        "arm_radius_m": 0.190, "arm_radius_status": "estimated",
        "blade_chord_m": 0.018, "blade_chord_status": "estimated",
        "ct": 0.012, "ct_status": "generic_prior",
        "cd0": 0.02, "cda_m2": 0.015,
        "rotor_height_m": 0.035, "arm_width_m": 0.018,
        "notes": "Mavic 3 Cine takeoff mass 899 g; DJI propeller family 9453F, 9.4 x 5.3 in.",
        "sources": ["https://www.dji.com/mavic-3/downloads",
                    "https://repair.dji.com/help/content?customId=01700006559&lang=en&paperDocType=ARTICLE&re=US&spaceId=17"]
    },
    "dji_fpv": {
        "manufacturer": "DJI", "model": "FPV", "family": "fpv",
        "source_context": "ground_observed",
        "mass_kg": 0.795, "mass_status": "published",
        "rotor_count": 4, "blades_per_rotor": 2,
        "prop_diameter_m": 0.1346, "prop_diameter_status": "published",
        "arm_radius_m": 0.1225, "arm_radius_status": "published_diagonal_half",
        "blade_chord_m": 0.014, "blade_chord_status": "estimated",
        "ct": 0.014, "ct_status": "generic_fpV_prior",
        "cd0": 0.025, "cda_m2": 0.010,
        "rotor_height_m": 0.035, "arm_width_m": 0.018,
        "notes": "DJI support gives 795 g; DJI propeller model 5328S is approximately 5.3 in diameter. Confirm blade count from physical propeller revision before calibration.",
        "sources": ["https://www.dji.com/dji-fpv",
                    "https://repair.dji.com/help/content?customId=01700006559&lang=en&paperDocType=ARTICLE&re=US&spaceId=17"]
    },
    "dji_avata_2": {
        "manufacturer": "DJI", "model": "Avata 2", "family": "ducted_fpv",
        "source_context": "ground_observed",
        "mass_kg": 0.377, "mass_status": "published",
        "rotor_count": 4, "blades_per_rotor": 2,
        "prop_diameter_m": 0.0762, "prop_diameter_status": "published_nominal_3in",
        "arm_radius_m": 0.075, "arm_radius_status": "estimated",
        "blade_chord_m": 0.012, "blade_chord_status": "estimated",
        "ct": 0.014, "ct_status": "generic_ducted_prior",
        "cd0": 0.025, "cda_m2": 0.009,
        "rotor_height_m": 0.025, "arm_width_m": 0.020,
        "notes": "DJI lists 377 g. 3032S propeller designation is treated as nominal 3.0 in diameter; duct/guard interaction is not explicitly modelled by base DroneSpec.",
        "sources": ["https://www.dji.com/avata-2/specs",
                    "https://repair.dji.com/help/content?customId=01700006559&lang=en&paperDocType=ARTICLE&re=US&spaceId=17"]
    },
    "dji_matrice_30t": {
        "manufacturer": "DJI", "model": "Matrice 30T", "family": "enterprise",
        "source_context": "ground_observed",
        "mass_kg": 3.770, "mass_status": "published_base_without_battery",
        "rotor_count": 4, "blades_per_rotor": 2,
        "prop_diameter_m": 0.4064, "prop_diameter_status": "published_nominal_16in",
        "arm_radius_m": 0.300, "arm_radius_status": "estimated",
        "blade_chord_m": 0.032, "blade_chord_status": "estimated",
        "ct": 0.012, "ct_status": "generic_prior",
        "cd0": 0.02, "cda_m2": 0.035,
        "rotor_height_m": 0.055, "arm_width_m": 0.035,
        "notes": "Mass basis must be replaced by actual flight-ready mass including batteries and payload. DJI propeller listing gives 16-inch length; confirm whether this corresponds to full diameter for the installed blade.",
        "sources": ["https://www.dji.com/products/comparison-big-ent-drones",
                    "https://support.dji.com/help/content?customId=01700006559&lang=en&paperDocType=ARTICLE&re=CA&spaceId=17"]
    },
    "dji_matrice_350_rtk": {
        "manufacturer": "DJI", "model": "Matrice 350 RTK", "family": "enterprise_heavy",
        "source_context": "ground_observed",
        "mass_kg": 6.470, "mass_status": "published_with_dual_batteries_no_payload",
        "rotor_count": 4, "blades_per_rotor": 2,
        "prop_diameter_m": 0.3416, "prop_diameter_status": "published_nominal_13.45in",
        "arm_radius_m": 0.4475, "arm_radius_status": "published_diagonal_half",
        "blade_chord_m": 0.035, "blade_chord_status": "estimated",
        "ct": 0.012, "ct_status": "generic_prior",
        "cd0": 0.02, "cda_m2": 0.055,
        "rotor_height_m": 0.060, "arm_width_m": 0.040,
        "notes": "Uses 6.47 kg with dual batteries and no payload as mass basis. Actual payload and installed propeller variant change loads and spectrum.",
        "sources": ["https://www.dji.com/support/product/matrice-350-rtk",
                    "https://repair.dji.com/help/content?customId=01700006559&lang=en&paperDocType=ARTICLE&re=US&spaceId=17"]
    },
    "autel_evo_ii_pro_v3": {
        "manufacturer": "Autel Robotics", "model": "EVO II Pro V3", "family": "prosumer",
        "source_context": "ground_observed",
        "mass_kg": 1.191, "mass_status": "published",
        "rotor_count": 4, "blades_per_rotor": 2,
        "prop_diameter_m": 0.2280, "prop_diameter_status": "published",
        "arm_radius_m": 0.1985, "arm_radius_status": "published_wheelbase_half",
        "blade_chord_m": 0.018, "blade_chord_status": "estimated",
        "ct": 0.012, "ct_status": "generic_prior",
        "cd0": 0.02, "cda_m2": 0.018,
        "rotor_height_m": 0.035, "arm_width_m": 0.020,
        "notes": "Autel manual: 1191 g max weight; 228 mm folding propeller, two CW and two CCW propellers, two blades per propeller.",
        "sources": ["https://shop.autelrobotics.com/pages/evo-ii-pro-v3-specifications-aircraft",
                    "https://www.autelrobotics.com/wp-content/uploads/2024/08/EN_EVO-II-Pro-V3-Aircraft-User-Manual_V2.0.3.pdf"]
    },
    "yuneec_h520e": {
        "manufacturer": "Yuneec", "model": "H520E", "family": "enterprise_hexacopter",
        "source_context": "ground_observed",
        "mass_kg": 1.856, "mass_status": "published_without_camera",
        "rotor_count": 6, "blades_per_rotor": 2,
        "prop_diameter_m": 0.2480, "prop_diameter_status": "published",
        "arm_radius_m": 0.260, "arm_radius_status": "published_diagonal_half",
        "blade_chord_m": 0.020, "blade_chord_status": "estimated",
        "ct": 0.012, "ct_status": "generic_prior",
        "cd0": 0.02, "cda_m2": 0.025,
        "rotor_height_m": 0.040, "arm_width_m": 0.025,
        "notes": "H520E manual: 1856 g without camera, 248 mm propeller diameter, 520 mm diagonal size. Payload must be included for a particular flight.",
        "sources": ["https://us.yuneec.com/h520-series/info/",
                    "https://yuneec.com/wp-content/uploads/2024/02/H520E-_-H520E-RTK_USER-MANUAL_V1.0_20201022.pdf"]
    }
}


def names():
    return tuple(CATALOG.keys())


def get_metadata(name):
    """Return a deep copy of metadata for a catalogue entry."""
    try:
        return deepcopy(CATALOG[name])
    except KeyError as exc:
        raise KeyError(f"Unknown drone {name!r}. Available: {', '.join(names())}") from exc


def get_spec(name, mass_kg=None, **overrides):
    """
    Return a DroneSpec compatible with da_gen_physic.rotor_loads/simulate.

    mass_kg may override the reference mass for batteries/payload.
    Other accepted overrides are DroneSpec fields, e.g. ct=0.010, chord=0.019.
    """
    m = get_metadata(name)
    values = dict(
        name=f"{m['manufacturer']} {m['model']}",
        mass=float(m["mass_kg"] if mass_kg is None else mass_kg),
        n_rotors=int(m["rotor_count"]),
        arm=float(m["arm_radius_m"]),
        radius=float(m["prop_diameter_m"]) / 2.0,
        blades=int(m["blades_per_rotor"]),
        chord=float(m["blade_chord_m"]),
        ct=float(m["ct"]),
        cd0=float(m["cd0"]),
        cda=float(m["cda_m2"]),
        rotor_height=float(m["rotor_height_m"]),
        arm_width=float(m["arm_width_m"]),
        note=m["notes"],
    )
    values.update(overrides)
    return DroneSpec(**values)


def build_presets():
    """Return a PRESETS-style dict suitable for a local generator integration."""
    return {name: get_spec(name) for name in names()}


def describe(name, loads=None):
    """Human-readable parameter/provenance summary; loads may be RotorLoads."""
    m = get_metadata(name)
    lines = [
        f"{m['manufacturer']} {m['model']} [{name}]",
        f"  mass: {m['mass_kg']:.3f} kg ({m['mass_status']})",
        f"  rotors: {m['rotor_count']} x {m['blades_per_rotor']} blades",
        f"  prop diameter: {m['prop_diameter_m']:.4f} m ({m['prop_diameter_status']})",
        f"  arm radius: {m['arm_radius_m']:.3f} m ({m['arm_radius_status']})",
        f"  chord: {m['blade_chord_m']:.3f} m ({m['blade_chord_status']})",
        f"  C_T: {m['ct']:.4f} ({m['ct_status']})",
        f"  notes: {m['notes']}",
    ]
    if loads is not None:
        rpm = loads.omega * 60.0 / (2.0 * 3.141592653589793)
        lines += [f"  model-estimated hover RPM: {rpm:.0f}",
                  f"  model-estimated BPF: {loads.bpf_hz():.1f} Hz"]
    return "\n".join(lines)


def export_metadata(path):
    """Write catalogue metadata as JSON for experiment manifests."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(CATALOG, f, indent=2)
