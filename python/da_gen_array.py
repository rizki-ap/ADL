r"""
da_gen_array.py - generator SENSOR GEOMETRY: microphone positions in the scene.

Reads the shared device files device/mics/<name>.json (the detector reads the same
files) or builds simple layouts (single, salford, lineN:d).
Part of the generator (da_gen_*); see architecture.md.
"""
import json
import os

import numpy as np


DEVICE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "device", "mics")
DEFAULT_MICS = "uma8"            # the sensor ADL targets: miniDSP UMA-8 (device/mics/uma8.json)


def device_mics(name=DEFAULT_MICS):
    """The device file device/mics/<name>.json (shared hardware description; the detector
    reads the same file). Returns the parsed dict."""
    with open(name if name.endswith(".json") else os.path.join(DEVICE_DIR, name + ".json")) as f:
        return json.load(f)


def mic_array(kind=DEFAULT_MICS, height=1.2, heading_deg=0.0):
    """'uma8' (default) or any device/mics/<name>.json: that array lying flat, its centre
    at (0, 0, height), its x axis turned heading_deg from the scene x axis (the flight
    direction of flyover()); rows in the device's microphone order.
    'single': one mic at the origin; 'salford': 9 mics across the track at
    0, +-2.67, +-5.77, +-9.99, +-17.32 m (10 m x tan 0/15/30/45/60 deg), like the
    Salford DroneNoise layout; 'lineN:d': N mics spaced d m along y."""
    if kind not in ("single", "salford") and not kind.startswith("line"):
        P = np.array([m["xyz_m"] for m in device_mics(kind)["mics"]], float)
        h = np.deg2rad(heading_deg)
        Rz = np.array([[np.cos(h), -np.sin(h), 0], [np.sin(h), np.cos(h), 0], [0, 0, 1.0]])
        return P @ Rz.T + np.array([0.0, 0.0, height])
    if kind == "single":
        y = np.array([0.0])
    elif kind == "salford":
        y = np.array([-17.32, -9.99, -5.77, -2.67, 0.0, 2.67, 5.77, 9.99, 17.32])
    elif kind.startswith("line"):
        n, d = kind[4:].split(":")
        y = (np.arange(int(n)) - (int(n) - 1) / 2) * float(d)
    else:
        raise ValueError(kind)
    return np.stack([np.zeros_like(y), y, np.full_like(y, height)], 1)

