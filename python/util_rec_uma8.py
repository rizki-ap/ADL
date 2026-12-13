r"""
util_rec_uma8.py - record the miniDSP UMA-8 (8-channel raw mode) with a metadata sidecar.

Writes <out>/<name>.wav (8 channels, 48 kHz, 24-bit, the raw file layout of
device/mics/uma8.json) and <out>/<name>.json (when, where, how the array was set up),
so that util_align_flightlog.py can turn a drone flight log into ground truth.

Before the first session: set the UMA-8 to its 8-channel raw firmware/mode, check the
ring radius and channel order (device/mics/readme.md, tap test).

At the start AND end of every take, make a sharp impulse (clap, two sticks) about 1 m
from the array and note the clock time: it aligns the recording with the flight log and
with a second array.

Usage (from D:\GitHub\ADL):
    python python\util_rec_uma8.py --list
    python python\util_rec_uma8.py --site parkA --lat -6.2001 --lon 106.8166 --alt 12 \
        --heading 90 --height 1.2 --drone "DJI Mini 3" --duration 300 --note "hover 30 m N"
    python python\util_rec_uma8.py --background --site parkA ...    (no drone: false-alarm data)

Requires: pip install sounddevice soundfile
"""
import argparse
import datetime as dt
import json
import os
import queue
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def find_device(sd, hint):
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] >= 8 and any(h.lower() in d["name"].lower() for h in hint.split("|")):
            return i, d
    return None, None


def main():
    ap = argparse.ArgumentParser(description="Record the UMA-8 (8-channel raw) with a metadata JSON")
    ap.add_argument("--list", action="store_true", help="list audio input devices and exit")
    ap.add_argument("--device", default="UMA8|UMA-8|miniDSP|micArray", help="device index or name hint(s), | separated")
    ap.add_argument("--fs", type=int, default=48000)
    ap.add_argument("--duration", type=float, default=0, help="s; 0 = until Ctrl+C")
    ap.add_argument("--out", default=None, help="folder (default dataset/own/<date>_<site>)")
    ap.add_argument("--name", default=None, help="file name without extension (default <time>_<drone or bg>)")
    ap.add_argument("--site", default="site")
    ap.add_argument("--lat", type=float, help="array centre latitude, deg (WGS84)")
    ap.add_argument("--lon", type=float, help="array centre longitude, deg")
    ap.add_argument("--alt", type=float, help="ground altitude at the array, m above sea level (or above take-off point)")
    ap.add_argument("--height", type=float, default=1.2, help="array height above ground, m")
    ap.add_argument("--heading", type=float, help="compass bearing of the array's x axis (mic R0), deg clockwise from north")
    ap.add_argument("--drone", default="", help="drone model, empty for background")
    ap.add_argument("--background", action="store_true", help="no drone in this take")
    ap.add_argument("--note", default="", help="flight pattern, weather, wind, anything")
    ap.add_argument("--array", default="uma8", help="device/mics/<name>.json")
    a = ap.parse_args()

    import sounddevice as sd
    import soundfile as sf
    if a.list:
        print(sd.query_devices())
        return
    if a.device.isdigit():
        idx, dev = int(a.device), sd.query_devices(int(a.device))
    else:
        idx, dev = find_device(sd, a.device)
    if idx is None:
        sys.exit("No 8-channel UMA-8 input found. Check it is in 8-channel raw mode (--list shows devices).")
    arr = json.load(open(os.path.join(ROOT, "device", "mics", a.array + ".json")))
    nch = arr["channels_in_file"]

    start = dt.datetime.now(dt.timezone.utc)
    tag = "bg" if a.background or not a.drone else a.drone.replace(" ", "")
    out = a.out or os.path.join(ROOT, "dataset", "own", f"{start.astimezone():%Y%m%d}_{a.site}")
    os.makedirs(out, exist_ok=True)
    name = a.name or f"{start.astimezone():%H%M%S}_{tag}"
    wav = os.path.join(out, name + ".wav")

    q = queue.Queue()
    peak = np.zeros(nch)
    clipped = np.zeros(nch, int)

    def cb(indata, frames, t, status):
        if status:
            print(status, file=sys.stderr)
        q.put(indata.copy())

    print(f"Recording {dev['name']} -> {wav}  ({nch} ch, {a.fs} Hz). Clap at the start! Ctrl+C to stop.")
    n_total = 0
    t0 = time.monotonic()
    with sf.SoundFile(wav, "w", a.fs, nch, subtype="PCM_24") as f, \
            sd.InputStream(device=idx, channels=nch, samplerate=a.fs, dtype="float32", callback=cb, blocksize=4800):
        try:
            last = 0.0
            while a.duration <= 0 or n_total < a.duration * a.fs:
                blk = q.get()
                f.write(blk)
                n_total += len(blk)
                pk = np.abs(blk).max(0)
                peak = np.maximum(peak, pk)
                clipped += (np.abs(blk) >= 0.999).sum(0)
                if time.monotonic() - last > 1.0:
                    last = time.monotonic()
                    lv = 20 * np.log10(np.sqrt((blk ** 2).mean(0)) + 1e-12)
                    print(f"\r{n_total / a.fs:7.1f} s  rms dBFS " + " ".join(f"{v:5.0f}" for v in lv), end="", flush=True)
        except KeyboardInterrupt:
            pass
    print()
    meta = {
        "wav": os.path.basename(wav), "fs": a.fs, "channels": nch, "format": "PCM_24, raw UMA-8 file layout",
        "array": f"device/mics/{a.array}.json",
        "start_utc": start.isoformat(), "duration_s": n_total / a.fs,
        "clock": "computer clock at stream start; align with the flight log by the start/end impulse",
        "site": a.site, "array_lat": a.lat, "array_lon": a.lon, "ground_alt_m": a.alt,
        "array_height_m": a.height, "array_heading_deg": a.heading,
        "drone": None if a.background else a.drone, "background": bool(a.background or not a.drone),
        "note": a.note, "peak_dbfs": [float(20 * np.log10(p + 1e-12)) for p in peak],
        "clipped_samples": clipped.tolist(), "device_name": dev["name"],
    }
    json.dump(meta, open(os.path.join(out, name + ".json"), "w"), indent=1)
    print(f"Wrote {wav} and {name}.json  ({n_total / a.fs:.1f} s)")
    if clipped.any():
        print("WARNING: clipping on channels", [i + 1 for i in np.where(clipped)[0]])
    silent = [i + 1 for i, p in enumerate(peak) if p < 1e-6 and (i + 1) not in arr.get("unused_channels", [])]
    if silent:
        print("WARNING: silent channels", silent, "- is the board in 8-channel raw mode?")


if __name__ == "__main__":
    main()
