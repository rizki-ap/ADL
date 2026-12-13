r"""
util_align_flightlog.py - drone flight log -> ground truth seen from the array.

Reads a flight log CSV (AirData UAV export of a DJI log, or any CSV with time, latitude,
longitude and height columns) and the recording's sidecar JSON from util_rec_uma8.py,
and writes <wav>_truth.csv: for each recording time step, the drone's azimuth and
elevation in the ARRAY frame (device/mics/<array>.json: azimuth from the x axis / mic
R0 towards y, counter-clockwise seen from above; elevation from the board plane),
the slant range, and the drone's position.

Sound travel time is taken into account: what the array hears at time t left the drone
at t - range/c, so the truth at t uses the drone position at that emission time.

Clock alignment: recording time t corresponds to UTC start_utc + t + --offset. Find the
offset from the start/end impulses (or the take-off motor start) and pass it.

Usage (from D:\GitHub\ADL):
    python python\util_align_flightlog.py dataset\own\20270110_parkA\101500_Mini3.json flight.csv --offset 0.8
    python python\util_align_flightlog.py rec.json log.csv --takeoff-lat -6.2 --takeoff-lon 106.8 --takeoff-alt 0
Column names are detected for AirData; override with --col-time/--col-lat/--col-lon/--col-height.
"""
import argparse
import csv
import datetime as dt
import json
import os

import numpy as np

C = 343.0
FT = 0.3048
R_EARTH = 6378137.0


def find_col(header, names):
    low = [h.strip().lower() for h in header]
    for n in names:
        for i, h in enumerate(low):
            if h.startswith(n):
                return i
    return None


def parse_time(s):
    s = s.strip()
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S"):
        try:
            return dt.datetime.strptime(s.replace("Z", ""), fmt).replace(tzinfo=dt.timezone.utc).timestamp()
        except ValueError:
            pass
    return float(s)


def read_log(path, a):
    rows = list(csv.reader(open(path, newline="", encoding="utf-8-sig")))
    h, rows = rows[0], [r for r in rows[1:] if r]
    it = a.col_time if a.col_time is not None else find_col(h, ["datetime(utc)", "datetime", "time(utc)", "timestamp"])
    ims = find_col(h, ["time(millisecond)", "offsettime"])
    ila = a.col_lat if a.col_lat is not None else find_col(h, ["latitude", "lat"])
    ilo = a.col_lon if a.col_lon is not None else find_col(h, ["longitude", "lon"])
    ihf = find_col(h, ["height_above_takeoff(feet)"])
    ihm = a.col_height if a.col_height is not None else find_col(h, ["height_above_takeoff(meters)", "height(m)", "altitude(m)", "height"])
    if None in (ila, ilo) or (ihf is None and ihm is None) or (it is None and ims is None):
        raise SystemExit(f"cannot find time/lat/lon/height columns in {h}; use --col-* options")
    lat = np.array([float(r[ila]) for r in rows])
    lon = np.array([float(r[ilo]) for r in rows])
    hgt = np.array([float(r[ihf]) * FT for r in rows]) if ihf is not None and a.col_height is None else \
        np.array([float(r[ihm]) for r in rows])
    if it is not None:
        t = np.array([parse_time(r[it]) for r in rows])
        if ims is not None:                          # AirData: datetime has 1 s resolution, add the ms column
            ms = np.array([float(r[ims]) for r in rows]) / 1000.0
            t = t[0] + (ms - ms[0])
    else:
        raise SystemExit("the log has no absolute time column; use --col-time")
    ok = np.isfinite(lat) & (np.abs(lat) > 1e-6)
    return t[ok], lat[ok], lon[ok], hgt[ok]


def enu(lat, lon, up, lat0, lon0, up0):
    e = np.deg2rad(lon - lon0) * R_EARTH * np.cos(np.deg2rad(lat0))
    n = np.deg2rad(lat - lat0) * R_EARTH
    return np.stack([e, n, up - up0], -1)


def main():
    ap = argparse.ArgumentParser(description="Flight log -> azimuth/elevation/range seen from the array")
    ap.add_argument("rec_json", help="sidecar JSON from util_rec_uma8.py")
    ap.add_argument("log_csv", help="flight log CSV (AirData export or similar)")
    ap.add_argument("--offset", type=float, default=0.0, help="s added to the recording clock to match the log's UTC")
    ap.add_argument("--step", type=float, default=0.1, help="s, output time step")
    ap.add_argument("--takeoff-lat", type=float, help="take-off point (default: first log fix)")
    ap.add_argument("--takeoff-lon", type=float)
    ap.add_argument("--takeoff-alt", type=float, default=None,
                    help="take-off ground altitude in the same reference as the JSON ground_alt_m (default: same ground as the array)")
    ap.add_argument("--col-time", type=int)
    ap.add_argument("--col-lat", type=int)
    ap.add_argument("--col-lon", type=int)
    ap.add_argument("--col-height", type=int)
    a = ap.parse_args()

    meta = json.load(open(a.rec_json))
    for k in ("array_lat", "array_lon", "array_heading_deg"):
        if meta.get(k) is None:
            raise SystemExit(f"{a.rec_json} has no {k}; edit the JSON (array position and heading are needed)")
    t_log, lat, lon, hgt = read_log(a.log_csv, a)
    g_arr = meta.get("ground_alt_m") or 0.0
    g_to = g_arr if a.takeoff_alt is None else a.takeoff_alt
    up = g_to + hgt                                      # drone altitude in the array's reference
    P = enu(lat, lon, up, meta["array_lat"], meta["array_lon"], g_arr + meta.get("array_height_m", 1.2))

    t0 = dt.datetime.fromisoformat(meta["start_utc"]).timestamp() + a.offset
    tr = np.arange(0.0, meta["duration_s"], a.step)
    out = []
    h = np.deg2rad(meta["array_heading_deg"])
    for t in tr:
        te = t0 + t
        for _ in range(4):                               # emission time: t - range(te)/c
            p = np.array([np.interp(te, t_log, P[:, j], left=np.nan, right=np.nan) for j in range(3)])
            rng_ = np.linalg.norm(p)
            te = t0 + t - rng_ / C
        if not np.isfinite(rng_):
            continue
        bearing = np.arctan2(p[0], p[1])                 # clockwise from north
        az = np.rad2deg(h - bearing) % 360.0             # array frame: from x (R0) counter-clockwise
        el = np.rad2deg(np.arctan2(p[2], np.hypot(p[0], p[1])))
        out.append([round(t, 3), round(az, 2), round(el, 2), round(rng_, 2),
                    round(np.rad2deg(bearing) % 360, 2), *np.round(p, 2)])
    dst = os.path.splitext(a.rec_json)[0] + "_truth.csv"
    with open(dst, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_rec_s", "azimuth_array_deg", "elevation_deg", "range_m", "bearing_true_deg",
                    "east_m", "north_m", "up_m"])
        w.writerows(out)
    print(f"Wrote {dst}: {len(out)} rows ({a.step} s steps) where the log covers the recording")
    if not out:
        print("No overlap between the log and the recording - check --offset and the clocks.")


if __name__ == "__main__":
    main()
