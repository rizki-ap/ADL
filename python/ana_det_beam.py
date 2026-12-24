r"""
ana_det_beam.py - array gain for detection: single microphone vs scanned beams (da_det_beam.py), 100-300 m.

Analysis script (generator + detector; the detector only sees the multichannel audio and the device
file). Arrays: UMA-8 (7 mics, 9 cm), ring16 (16 mics, flat ring r 0.75 m), twotier16 (12-mic ring
r 0.75 m + 4 mics 0.6 m above): device/mics/*.json, centre 1 m above ground.
Scenes: Matrice 300, H520E, Mavic hovering at 100-300 m horizontal, 30 / 60 m high, at an azimuth
that changes from scene to scene (not on a beam), 6 s, all three arrays in one simulation.
Background per array: spatially diffuse pink ambient (isotropic plane waves: the real inter-mic
coherence) 80 % + wind 20 % (independent per mic, windscreen), calm infrasound, scaled to the LAeq at
the reference mic, + the capsule's self-noise (device file) independently per mic.
  1. array gain: band SNR (50-4000 Hz) of the beam steered at the TRUE direction over the reference mic
  2. detection: 60 s of background learned (every beam), then each scene; share of decisions that are
     hits, single reference mic (da_det_combined.py) vs beams (da_det_beam.py); false hits on 30 s of
     background alone
Outputs python/gen_fig/beam.json.
Usage (from D:\GitHub\ADL):  python python\ana_det_beam.py --cache <folder with the generated scenes>
  (generate with --generate first; ~1.5 h on 2 cores)
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

FS = 16000
ARRAYS = ["uma8", "ring16", "twotier16"]
DRONES = ["m300", "h520e", "mavic"]
DISTS = [100, 150, 200, 250, 300]
HEIGHTS = [30, 60]


def generate(cache):
    from multiprocessing import Pool
    os.makedirs(cache, exist_ok=True)
    jobs = [(d, dist, h, i, cache) for i, (d, h, dist) in enumerate((d, h, dist) for d in DRONES for h in HEIGHTS
                                                                   for dist in DISTS)]
    with Pool(2) as p:
        p.map(_gen, jobs, chunksize=1)


def _gen(a):
    d, dist, h, i, cache = a
    import da_gen_physic as P
    fn = os.path.join(cache, f"{d}_d{dist}_h{h}.npz")
    if os.path.exists(fn):
        return
    az = np.deg2rad(17 + 37 * i)
    m = np.vstack([P.mic_array(k, 1.0) for k in ARRAYS])
    r = P.simulate(P.PRESETS[d], P.hover(dist * np.cos(az), dist * np.sin(az), h), m, 6.0, P.Air(15, 70),
                   P.Options(seed=1), progress=lambda *x: None)
    np.savez(fn, p=r.p.astype(np.float32), az_deg=np.rad2deg(az) % 360, el_deg=np.rad2deg(np.arctan2(h - 1.0, dist)),
             dist=dist, h=h, counts=[len(P.mic_array(k, 1.0)) for k in ARRAYS], arrays=ARRAYS)


def a_weight_db(x):
    from ana_det_range import a_weight_db as aw
    return aw(x, FS)


def background_array(pos, n, laeq, seed, floor_db):
    from da_gen_env import band_power, layer_diffuse, layer_floor, layer_infra, layer_wind
    rng = np.random.default_rng(seed)
    dif = layer_diffuse(rng, n, FS, pos)
    win = layer_wind(rng, n, FS, len(pos))
    dif = dif / np.sqrt(band_power(dif[0], FS))
    win = win / np.sqrt(band_power(win[0], FS))
    amb = np.sqrt(0.8) * dif + np.sqrt(0.2) * win
    inf = layer_infra(rng, n, FS, len(pos))
    amb = amb + inf * np.sqrt(band_power(amb[0], FS) * 10 ** (-15 / 10))
    amb *= 10 ** ((laeq - a_weight_db(amb[0])) / 20)
    return amb + layer_floor(rng, n, FS, len(pos), floor_db)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--cache", default=os.path.join(ROOT, "dataset", "synth", "beam"))
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--models", default=os.path.join(ROOT, "models"))
    ap.add_argument("--levels", default="35,45")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--arrays", default=",".join(ARRAYS))
    ap.add_argument("--fig", default=os.path.join(HERE, "gen_fig"))
    ap.add_argument("--tag", default="beam", help="output gen_fig/<tag>.json (saved after every array)")
    ap.add_argument("--merge", default="", help="comma list of earlier <tag>s to merge and summarise (no new runs)")
    a = ap.parse_args()
    if a.generate:
        generate(a.cache)
    import da_gen_physic as P
    from da_det_beam import BeamDetector, beams
    from da_gen_env import band_power
    files = sorted(glob.glob(os.path.join(a.cache, "*_d*_h*.npz")))
    print(f"[beam] {len(files)} scenes")
    levels = [float(v) for v in a.levels.split(",")]
    out = {"gain": [], "detect": [], "false_hits": {}}
    if a.merge:
        for t in a.merge.split(","):
            o = json.load(open(os.path.join(a.fig, t + ".json")))
            out["gain"] += o["gain"]
            out["detect"] += o["detect"]
            out["false_hits"].update(o["false_hits"])
    for ai, arr in enumerate(ARRAYS):
        if a.merge or arr not in a.arrays.split(","):
            continue
        pos = P.mic_array(arr, 1.0)
        floor = P.device_mics(arr)["capsule"]["self_noise_dba_spl"] + 0.5
        for lev in levels:
            for s in range(a.seeds):
                det = BeamDetector(pos, a.models)
                det.learn(background_array(pos, 60 * FS, lev, 1000 + s, floor))
                state = det.save_state()
                fa = det.detect(background_array(pos, 30 * FS, lev, 2000 + s, floor))
                out["false_hits"][f"{arr}|{lev:g}|{s}"] = {"beams": float(fa["hit"].mean()),
                                                           "ref": float((fa["rf_hit"] | fa["nb_hit_ref"]).mean())}
                for fn in files:
                    z = np.load(fn)
                    k0 = int(np.sum(z["counts"][:ai]))
                    p = z["p"][k0:k0 + len(pos)].astype(float)
                    bg = background_array(pos, p.shape[1], lev, 3000 + s, floor)
                    det.load_state(state)
                    r = det.detect(p + bg)
                    rec = {"array": arr, "level": lev, "seed": s, "drone": os.path.basename(fn).split("_")[0],
                           "dist": int(z["dist"]), "h": int(z["h"]),
                           "slant": float(np.hypot(float(z["dist"]), float(z["h"]) - 1.0)),
                           "hit_beams": float(r["hit"].mean()) if len(r["hit"]) else 0.0,
                           "hit_ref": float((r["rf_hit"] | r["nb_hit_ref"]).mean()) if len(r["hit"]) else 0.0}
                    out["detect"].append(rec)
                    if s == 0:
                        d = np.array([[float(z["az_deg"]), float(z["el_deg"])]])
                        bp = beams(p, pos, d)[0]
                        bn = beams(bg, pos, d)[0]
                        g = 10 * np.log10((band_power(bp, FS) / band_power(bn, FS)) /
                                          (band_power(p[0], FS) / band_power(bg[0], FS)))
                        out["gain"].append({"array": arr, "level": lev, "drone": rec["drone"], "dist": rec["dist"],
                                            "h": rec["h"], "gain_db": float(g)})
                print(f"[beam] {arr} {lev:g} dBA seed {s}: false hits beams {out['false_hits'][f'{arr}|{lev:g}|{s}']['beams'] * 100:.1f} %",
                      flush=True)
        os.makedirs(a.fig, exist_ok=True)
        with open(os.path.join(a.fig, a.tag + ".json"), "w") as fo:      # partial results survive a stop
            json.dump(out, fo)

    print("\nArray gain toward the true direction (band SNR 50-4000 Hz, beam vs reference mic), median:")
    for arr in ARRAYS:
        g = [q["gain_db"] for q in out["gain"] if q["array"] == arr]
        if not g:
            continue
        print(f"  {arr:10s} {np.median(g):5.1f} dB  (range {np.min(g):.1f} .. {np.max(g):.1f})")
    print("\nShare of decisions with a hit (mean over heights and seeds): reference mic / beams")
    summ = {}
    for lev in levels:
        print(f"  {lev:g} dBA")
        for arr in ARRAYS:
            line = []
            for d in DRONES:
                cells = []
                for dist in DISTS:
                    q = [r for r in out["detect"] if r["array"] == arr and r["level"] == lev and r["drone"] == d and r["dist"] == dist]
                    if q:
                        hr, hb = np.mean([x["hit_ref"] for x in q]), np.mean([x["hit_beams"] for x in q])
                        summ[f"{arr}|{lev:g}|{d}|{dist}"] = [float(hr), float(hb)]
                        cells.append(f"{dist}:{hr:.2f}/{hb:.2f}")
                line.append(f"{d} " + " ".join(cells))
            print(f"    {arr:10s} " + " | ".join(line))
    out["summary"] = summ
    os.makedirs(a.fig, exist_ok=True)
    with open(os.path.join(a.fig, a.tag + ".json"), "w") as fo:
        json.dump(out, fo, indent=1)
    print(f"Wrote {os.path.join(a.fig, a.tag + '.json')}")


if __name__ == "__main__":
    main()
