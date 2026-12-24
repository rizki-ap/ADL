r"""
ana_gen_validation.py - one validation table for the generator: every data set x drone x elevation band.

Analysis script (generator vs real). It runs no simulation: it reads the per-window results the
comparison scripts already wrote, puts them in one per-window table with the same columns, applies
the same rules to all of them, and writes the tables for the paper.

Inputs (python/gen_fig/, written by):
    salford  <tag>.json   ana_gen_vs_salford_track.py   calibrated (Pa), band level + tones
    wsu      <tag>.json   ana_gen_vs_wsu.py              one offset fitted on blocks < 25 m (relative)
    ddl      <tag>.json   ana_gen_vs_ddl.py              one offset per drone on the 15-35 m bins
                                                         (relative); tones only, no band level

Common rules (all data sets):
    elevation bands   3-10, 10-25, 25-45, 45-90 deg
    band level        100-4000 Hz, real - (generated drone + measured background), dB
                      (Salford: from the block PSDs; WSU: sum of the 1/3 octaves 100-4000 Hz;
                      DDL: not available)
    tones             blade-pass harmonics 1-6; "visible" = >= 6 dB above the real local floor,
                      for real and generated alike (hidden tones are scored, not dropped);
                      tone error = real - generated where both are visible
    calibration       Salford none; WSU and DDL use the offset their script fitted. Their level
                      columns are relative and marked "rel" in the tables.
    fit / held-out    which data each drone's fitted values (inplane, harmonic shape) came from:
                      FIT below. Edit it when a fit changes.

Outputs (python/gen_fig/):
    validation_windows_<version>.csv   one row per window, shared columns (COLS)
    validation_<version>.md / .tex     main table (band level) + tone table
    validation_<version>.png           band error and tone visibility vs elevation, one line per drone
    validation_v14_vs_v16.md           when both versions are given: what in-plane loading changed

Usage (from D:\GitHub\ADL):
    python python\ana_gen_validation.py                         (v16 and v14, default file tags)
    python python\ana_gen_validation.py --version v16
    python python\ana_gen_validation.py --tags v16:salford=salford_track,wsu=wsu_compare,ddl=ddl_compare
"""
import argparse
import csv
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

EL_BANDS = ((3, 10), (10, 25), (25, 45), (45, 90.01))
K_TONES = 6                       # harmonics 1-6
VIS_DB = 6.0                      # visible: >= 6 dB above the real floor
BAND = (100.0, 4000.0)
SPL = 93.979   # dB re 1 Pa^2 -> dB SPL (re (20 uPa)^2)

# default result files per generator version (gen_fig/<tag>.json). The un-suffixed files always hold the
# newest generator run: v1.6 since 18 Dec 2026 (they were v1.5 on 17 Dec). Rename the key when it is rerun.
TAGS = {"v16": {"salford": "salford_track", "wsu": "wsu_compare", "ddl": "ddl_compare"},
        "v14": {"salford": "salford_track_v14", "wsu": "wsu_compare_v14", "ddl": "ddl_compare_inplane0"}}

# where each drone's fitted values came from. "fit" = this data set was used to fit it (inplane,
# harmonic shape); "held-out" = values were fitted elsewhere or borrowed. Edit when fits change.
FIT = {("salford", "m300"): "fit", ("salford", "mini"): "fit", ("salford", "fpv"): "fit",
       ("salford", "h520e"): "fit", ("wsu", "air3"): "fit", ("ddl", "phantom4"): "fit",
       ("ddl", "mini2"): "held-out"}

# drone names for the tables
DRONE_NAME = {"m300": "DJI Matrice 300", "mini": "DJI Mini", "fpv": "FPV", "h520e": "Yuneec H520E",
              "air3": "DJI Air 3", "phantom4": "DJI Phantom 4 Pro", "mini2": "DJI Mini 2"}
DATA_NAME = {"salford": "Salford", "wsu": "W. Sydney", "ddl": "DDL"}

COLS = ["dataset", "drone", "file", "mic", "t", "elevation", "range", "calibrated",
        "real_band_db", "gen_band_db", "bg_db"] + \
       [f"real_h{k}_db" for k in range(1, K_TONES + 1)] + \
       [f"gen_h{k}_db" for k in range(1, K_TONES + 1)] + \
       [f"floor_h{k}_db" for k in range(1, K_TONES + 1)]


def db(x):
    return 10 * np.log10(np.maximum(np.asarray(x, float), 1e-30))


def row(dataset, drone, file, mic, t, el, rng, cal, rb, gb, bg, hr, hg, fl):
    r = {"dataset": dataset, "drone": drone, "file": file, "mic": mic, "t": t, "elevation": el, "range": rng,
         "calibrated": int(cal), "real_band_db": rb, "gen_band_db": gb, "bg_db": bg}
    for k in range(K_TONES):
        r[f"real_h{k + 1}_db"], r[f"gen_h{k + 1}_db"], r[f"floor_h{k + 1}_db"] = \
            float(hr[k]), float(hg[k]), float(fl[k])
    return r


# ---------------------------------------------------------------- adapters: one per data set
def load_salford(fn):
    d = json.load(open(fn))
    out = []
    for drone, res in d["results"].items():
        for r in res["rows"]:
            out.append(row("salford", drone, r["file"], "M5", r["tau_s"], r["elev_deg"], r["range_m"], True,
                           r["band_real_db"], r["band_gen_db"], r["band_bg_db"],
                           r["harm_real_db"], r["harm_gen_db"], r["harm_floor_db"]))
    return out


def load_wsu(fn):
    d = json.load(open(fn))
    cs = np.array(d["third_octave_centres"])
    cal = d["summary"]["calibration_db"]
    inb = (cs >= BAND[0] / 2 ** (1 / 6)) & (cs <= BAND[1] * 2 ** (1 / 6))
    out = []
    for r in d["rows"]:
        g = 10 ** (-cal / 10)                                     # real units -> Pa^2
        tr = np.array(r["third_real"])[inb] * g
        tg = np.array(r["third_gen"])[inb]
        tb = np.array(r["third_bg"])[inb] * g
        rb, gb, bb = db(tr.sum()) + SPL, db((tg + tb).sum()) + SPL, db(tb.sum()) + SPL
        out.append(row("wsu", "air3", "wsu_flight", "array", r["t_rec_s"], r["elev_deg"], r["range_m"], False,
                       rb, gb, bb, r["harm_real_db_pa"], r["harm_gen_db_pa"], r["harm_floor_db_pa"]))
    return out


def load_ddl(fn):
    d = json.load(open(fn))
    out = []
    for code, res in d["data"].items():
        cal = res["calibration_db"]                               # real = gen + cal on the 15-35 m bins
        for i, r in enumerate(res["rows"]):
            hr = db(r["harm_real"]) - cal                         # real, in generated (Pa) units
            fl = db(r["harm_floor"]) - cal
            hg = db(r["harm_gen"])
            out.append(row("ddl", res["preset"], f"bin{r['bin'][0]}-{r['bin'][1]}", "mean8", i, r["elev_deg"],
                           r["range_m"], False, np.nan, np.nan, np.nan, hr, hg, fl))
    return out


LOADERS = {"salford": load_salford, "wsu": load_wsu, "ddl": load_ddl}


# ---------------------------------------------------------------- statistics
def cell(W):
    """Statistics for one data set x drone x elevation band."""
    n = len(W)
    if n == 0:
        return None
    el = np.array([w["elevation"] for w in W])
    rg = np.array([w["range"] for w in W])
    rb = np.array([w["real_band_db"] for w in W], float)
    gb = np.array([w["gen_band_db"] for w in W], float)
    hr = np.array([[w[f"real_h{k}_db"] for k in range(1, K_TONES + 1)] for w in W])
    hg = np.array([[w[f"gen_h{k}_db"] for k in range(1, K_TONES + 1)] for w in W])
    fl = np.array([[w[f"floor_h{k}_db"] for k in range(1, K_TONES + 1)] for w in W])
    vr, vg = hr >= fl + VIS_DB, hg >= fl + VIS_DB
    both = vr & vg
    dband = rb - gb
    ok = np.isfinite(dband)
    dt = (hr - hg)[both]
    return {"n": n, "range": (float(rg.min()), float(rg.max())), "elev": (float(el.min()), float(el.max())),
            "band_mean": float(dband[ok].mean()) if ok.any() else None,
            "band_rms": float(np.sqrt((dband[ok] ** 2).mean())) if ok.any() else None,
            "vis_real": float(vr.mean()), "vis_gen": float(vg.mean()),
            "tone_med": float(np.median(dt)) if dt.size >= 5 else None,
            "tone_rms": float(np.sqrt((dt ** 2).mean())) if dt.size >= 5 else None, "tone_n": int(dt.size)}


def summarise(windows):
    groups = []
    for ds in ("salford", "wsu", "ddl"):
        for drone in dict.fromkeys(w["drone"] for w in windows if w["dataset"] == ds):
            W = [w for w in windows if w["dataset"] == ds and w["drone"] == drone]
            cells = {}
            for lo, hi in EL_BANDS:
                cells[(lo, hi)] = cell([w for w in W if lo <= w["elevation"] < hi])
            groups.append({"dataset": ds, "drone": drone, "calibrated": bool(W[0]["calibrated"]),
                           "fit": FIT.get((ds, drone), "?"), "cells": cells})
    # pooled over all calibrated band-level windows, the paper's headline numbers
    pooled = {}
    for lo, hi in ((3, 25), (25, 90.01)):
        W = [w for w in windows if w["calibrated"] and lo <= w["elevation"] < hi]
        pooled[f"{lo}-{int(hi)}"] = cell(W)
    return groups, pooled


# ---------------------------------------------------------------- tables
def band_label(lo, hi):
    return f"{lo}-{int(hi)}°"


def fmt(v, f="{:+.1f}"):
    return "–" if v is None else f.format(v)


def md_tables(groups, pooled, version, files):
    L = [f"# Generator validation, {version}", "",
         "Files: " + ", ".join(f"{k} = `{v}`" for k, v in files.items()), "",
         "Real − generated (generated drone + measured background), per elevation band. "
         "Cells: mean / rms in dB (n windows). **rel**: not calibrated, level after the data set's "
         "single fitted offset (range and elevation trend only). DDL has no band level.", "",
         "## Band level 100–4000 Hz", "",
         "| Data set | Drone | Cal. | Fitted on | " + " | ".join(band_label(*b) for b in EL_BANDS) + " |",
         "|---|---|---|---|" + "---|" * len(EL_BANDS)]
    for g in groups:
        if g["dataset"] == "ddl":
            continue
        cs = []
        for b in EL_BANDS:
            c = g["cells"][b]
            cs.append("" if c is None or c["band_mean"] is None else
                      f"{c['band_mean']:+.1f} / {c['band_rms']:.1f} ({c['n']})")
        L.append(f"| {DATA_NAME[g['dataset']]} | {DRONE_NAME.get(g['drone'], g['drone'])} | "
                 f"{'Pa' if g['calibrated'] else 'rel'} | {g['fit']} | " + " | ".join(cs) + " |")
    L += ["", "Pooled, calibrated windows (Salford): " + "; ".join(
        f"{k}°: mean {fmt(c['band_mean'])} dB, rms {fmt(c['band_rms'], '{:.1f}')} dB (n {c['n']})"
        for k, c in pooled.items() if c), ""]
    L += ["## Tones (blade-pass harmonics 1–6)", "",
          "Cells: share of harmonics visible real / generated; tone error real − generated where both "
          "are visible, median (n tones).", "",
          "| Data set | Drone | Cal. | Fitted on | " + " | ".join(band_label(*b) for b in EL_BANDS) + " |",
          "|---|---|---|---|" + "---|" * len(EL_BANDS)]
    for g in groups:
        cs = []
        for b in EL_BANDS:
            c = g["cells"][b]
            cs.append("" if c is None else
                      f"{c['vis_real']:.2f} / {c['vis_gen']:.2f}; {fmt(c['tone_med'])} ({c['tone_n']})")
        L.append(f"| {DATA_NAME[g['dataset']]} | {DRONE_NAME.get(g['drone'], g['drone'])} | "
                 f"{'Pa' if g['calibrated'] else 'rel'} | {g['fit']} | " + " | ".join(cs) + " |")
    L += ["", "Range covered per cell is in the CSV (`range` column).", ""]
    return "\n".join(L)


def tex_table(groups, version):
    nb = len(EL_BANDS)
    L = [r"% generated by ana_gen_validation.py (" + version + ")",
         r"\begin{table*}[t]", r"\centering",
         r"\caption{Generator validation (" + version + r"): band level 100--4000\,Hz, real $-$ generated "
         r"(mean / rms, dB; number of 1\,s windows), and share of blade-pass harmonics 1--6 visible "
         r"(real / generated), per elevation band. rel: uncalibrated, single fitted offset.}",
         r"\label{tab:validation}",
         r"\begin{tabular}{lllc" + "c" * nb + "}", r"\hline",
         r"Data set & Drone & Fitted on & Cal. & " + " & ".join(
             f"{lo}--{int(hi)}$^\\circ$" for lo, hi in EL_BANDS) + r" \\", r"\hline"]
    for g in groups:
        cs = []
        for b in EL_BANDS:
            c = g["cells"][b]
            if c is None:
                cs.append("")
                continue
            top = "--" if c["band_mean"] is None else f"${c['band_mean']:+.1f}$ / {c['band_rms']:.1f} ({c['n']})"
            cs.append(r"\begin{tabular}[c]{@{}c@{}}" + top + r"\\" +
                      f"{c['vis_real']:.2f} / {c['vis_gen']:.2f}" + r"\end{tabular}")
        L.append(f"{DATA_NAME[g['dataset']]} & {DRONE_NAME.get(g['drone'], g['drone'])} & {g['fit']} & "
                 f"{'Pa' if g['calibrated'] else 'rel'} & " + " & ".join(cs) + r" \\")
    L += [r"\hline", r"\end{tabular}", r"\end{table*}", ""]
    return "\n".join(L)


def compare_md(S):
    """v14 vs v15, per data set x drone x band: band rms and visibility gap."""
    (va, (ga, pa)), (vb, (gb_, pb)) = list(S.items())[:2]
    L = [f"# Generator {va} vs {vb}", "",
         "Band level real − generated: rms in dB; tones: visible real − visible generated "
         "(share of harmonics 1–6; 0 = same as real).", "",
         "| Data set | Drone | Elevation | Band rms " + va + " | " + vb + " | Tone gap " + va + " | " + vb + " |",
         "|---|---|---|---|---|---|---|"]
    idx = {(g["dataset"], g["drone"]): g for g in gb_}
    for g in ga:
        h = idx.get((g["dataset"], g["drone"]))
        if h is None:
            continue
        for b in EL_BANDS:
            c1, c2 = g["cells"][b], h["cells"][b]
            if c1 is None or c2 is None:
                continue
            L.append(f"| {DATA_NAME[g['dataset']]} | {DRONE_NAME.get(g['drone'], g['drone'])} | {band_label(*b)} | "
                     f"{fmt(c1['band_rms'], '{:.1f}')} | {fmt(c2['band_rms'], '{:.1f}')} | "
                     f"{c1['vis_real'] - c1['vis_gen']:+.2f} | {c2['vis_real'] - c2['vis_gen']:+.2f} |")
    L += ["", "Pooled, calibrated (Salford):", ""]
    for k in pa:
        c1, c2 = pa[k], pb[k]
        if c1 and c2:
            L.append(f"- {k}°: {va} mean {fmt(c1['band_mean'])} / rms {fmt(c1['band_rms'], '{:.1f}')} dB → "
                     f"{vb} mean {fmt(c2['band_mean'])} / rms {fmt(c2['band_rms'], '{:.1f}')} dB")
    return "\n".join(L) + "\n"


def plot(windows, groups, fn, version):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    cmap = plt.get_cmap("tab10")
    mids = [np.sqrt(lo * min(hi, 90)) for lo, hi in EL_BANDS]
    for i, g in enumerate(groups):
        lab = f"{DATA_NAME[g['dataset']]} {g['drone']}" + ("" if g["calibrated"] else " (rel)")
        c = [g["cells"][b] for b in EL_BANDS]
        x = [m for m, ci in zip(mids, c) if ci and ci["band_mean"] is not None]
        y = [ci["band_mean"] for ci in c if ci and ci["band_mean"] is not None]
        if x:
            axs[0].plot(x, y, "o-", color=cmap(i), label=lab, ms=4)
        x = [m for m, ci in zip(mids, c) if ci]
        y = [ci["vis_real"] - ci["vis_gen"] for ci in c if ci]
        axs[1].plot(x, y, "o-", color=cmap(i), label=lab, ms=4)
    for ax, yl in zip(axs, ["band 100–4000 Hz, real − generated (dB)",
                            "harmonics visible, real − generated (share)"]):
        ax.axhline(0, color="0.5", lw=0.8)
        ax.set_xscale("log")
        ax.set_xticks([4, 6, 10, 20, 40, 90])
        ax.set_xticklabels(["4", "6", "10", "20", "40", "90"])
        ax.minorticks_off()
        ax.set_xlabel("elevation (deg)")
        ax.set_ylabel(yl)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axs[1].legend(frameon=False, fontsize=7)
    fig.suptitle(f"Generator validation ({version}): all data sets, per elevation band", fontsize=10)
    fig.tight_layout()
    fig.savefig(fn, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--version", nargs="+", default=["v16", "v14"], help="versions to tabulate (keys of TAGS)")
    ap.add_argument("--tags", action="append", default=[],
                    help="override files: version:salford=tag,wsu=tag,ddl=tag (a missing data set is skipped)")
    ap.add_argument("--fig", default=os.path.join(HERE, "gen_fig"))
    a = ap.parse_args()
    tags = {v: dict(TAGS.get(v, {})) for v in a.version}
    for t in a.tags:
        v, spec = t.split(":", 1)
        tags[v] = dict(kv.split("=", 1) for kv in spec.split(","))

    S = {}
    for v in a.version:
        windows, used = [], {}
        for ds, tag in tags[v].items():
            fn = os.path.join(a.fig, tag + ".json")
            if not os.path.exists(fn):
                print(f"[{v}] {ds}: {fn} not found, skipped")
                continue
            w = LOADERS[ds](fn)
            windows += w
            used[ds] = tag
            print(f"[{v}] {ds}: {len(w)} windows from {tag}.json")
        if not windows:
            continue
        with open(os.path.join(a.fig, f"validation_windows_{v}.csv"), "w", newline="") as fo:
            wr = csv.DictWriter(fo, fieldnames=COLS)
            wr.writeheader()
            for w in windows:
                wr.writerow({k: ("" if isinstance(w[k], float) and not np.isfinite(w[k]) else w[k]) for k in COLS})
        groups, pooled = summarise(windows)
        S[v] = (groups, pooled)
        md = md_tables(groups, pooled, v, used)
        open(os.path.join(a.fig, f"validation_{v}.md"), "w", encoding="utf-8").write(md)
        open(os.path.join(a.fig, f"validation_{v}.tex"), "w", encoding="utf-8").write(tex_table(groups, v))
        plot(windows, groups, os.path.join(a.fig, f"validation_{v}.png"), v)
        print(md)
    if len(S) >= 2:
        vs = list(S)[:2]
        name = f"validation_{vs[1]}_vs_{vs[0]}.md" if vs[1] < vs[0] else f"validation_{vs[0]}_vs_{vs[1]}.md"
        order = dict(sorted(S.items()))                        # older version first
        txt = compare_md(order)
        open(os.path.join(a.fig, name), "w", encoding="utf-8").write(txt)
        print(txt)
    print(f"Wrote validation_* to {a.fig}")


if __name__ == "__main__":
    main()
