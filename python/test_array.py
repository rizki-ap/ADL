r"""
test_array.py - checks the default microphone array (UMA-8) and the locator baseline.

  1. the device file loads and its derived numbers (aperture, TDOA, aliasing) are right
  2. channel policy: a raw 8-channel file and a 7-channel mic file give the same
     microphones; the detector listens to the centre mic
  3. GCC-PHAT and SRP-PHAT find the direction of a far white-noise source exactly
     (fractional delays applied in the frequency domain)
  4. a generated drone (da_gen_physic, UMA-8 at 1.2 m): SRP-PHAT direction vs the
     generator's true direction, hovering at several bearings and during a flyover

Usage (from D:\GitHub\ADL):  python python\test_array.py
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import da_det_array as A  # noqa: E402
import da_gen_physic as phys  # noqa: E402

FS = 16000
fails = []


def check(name, ok, msg):
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {msg}")
    if not ok:
        fails.append(name)


def adiff(a, b):
    return abs((a - b + 180) % 360 - 180)


def far_source(arr, az, el, n, rng):
    s = rng.standard_normal(n + 512)
    f = np.fft.rfftfreq(len(s), 1 / FS)
    S = np.fft.rfft(s)
    tau = arr.delays(np.deg2rad(az), np.deg2rad(el))
    return np.stack([np.fft.irfft(S * np.exp(-2j * np.pi * f * t), len(s))[256:256 + n] for t in tau])


def main():
    arr = A.load_array()
    print(arr.summary())
    check("geometry", arr.n_mics == 7 and abs(arr.aperture_m - 0.086) < 1e-3 and arr.planar,
          f"{arr.n_mics} mics, aperture {arr.aperture_m * 1000:.1f} mm, planar {arr.planar}")
    check("max TDOA", abs(arr.max_tdoa_s * 1e6 - 250.7) < 1, f"{arr.max_tdoa_s * 1e6:.1f} us")
    check("aliasing", abs(arr.alias_hz - 3988) < 5, f"{arr.alias_hz:.0f} Hz")

    rng = np.random.default_rng(0)
    m = rng.standard_normal((7, 1000))
    raw = np.zeros((1000, 8))
    for k, ch in enumerate(arr.channels):
        raw[:, ch - 1] = m[k]
    check("channel map", np.array_equal(arr.mic_signals(raw), m) and np.array_equal(arr.mic_signals(m.T), m)
          and np.array_equal(arr.detector_signal(raw), m[0]), "raw 8-ch and 7-ch files agree; detector = centre mic")

    worst_g, worst_a, worst_e, low_e = 0.0, 0.0, 0.0, 0.0
    for az, el in [(0, 10), (37, 30), (135, 5), (250, 45), (300, 70)]:
        x = far_source(arr, az, el, FS, rng)
        t_true = arr.delays(np.deg2rad(az), np.deg2rad(el))
        t = A.gcc_phat(x[0], x[1], FS, arr.max_tdoa_s, interp=64)
        worst_g = max(worst_g, abs(t - (t_true[1] - t_true[0])) * 1e6)
        a_, e_, *_ = A.srp_phat(x, arr, FS, band=(300, 3900), az_step=1, el_step=1)
        worst_a = max(worst_a, adiff(a_, az))
        if el >= 20:
            worst_e = max(worst_e, abs(e_ - el))
        else:
            low_e = max(low_e, abs(e_ - el))
    check("GCC-PHAT", worst_g < 2.0, f"worst delay error {worst_g:.2f} us")
    check("SRP-PHAT", worst_a <= 1.5 and worst_e <= 2.0,
          f"worst azimuth error {worst_a:.1f} deg, elevation {worst_e:.1f} deg above 20 deg (1 deg grid); "
          f"near the horizon the flat array barely sees elevation: {low_e:.1f} deg error below 20 deg")

    # generated drone, UMA-8 on a 1.2 m tripod
    mics = phys.mic_array("uma8", 1.2)
    errs = []
    for brg in (20, 140, 260):
        b = np.deg2rad(brg)
        x0, y0 = 40 * np.cos(b), 40 * np.sin(b)
        res = phys.simulate(phys.PRESETS["mavic"], phys.hover(x0, y0, 30.0), mics, 2.0, phys.Air(),
                            phys.Options(seed=1), progress=lambda *a: None)
        az, el, *_ = A.srp_phat(res.p[:, FS // 2:FS // 2 + FS], arr, FS, band=(500, 3900))
        el_true = np.rad2deg(np.arctan2(30.0 - 1.2, 40.0))
        errs.append((adiff(az, brg), abs(el - el_true)))
        print(f"      hover at bearing {brg:3d} deg, 40 m, 30 m up: az {az:5.1f}, el {el:4.1f} (true el {el_true:.1f})")
    ea = max(e[0] for e in errs)
    ee = max(e[1] for e in errs)
    check("drone hover direction", ea <= 6 and ee <= 15, f"worst azimuth error {ea:.1f} deg, elevation {ee:.1f} deg")

    dur = 8.0
    path = phys.flyover(30.0, 10.0, dur, offset=20.0)
    res = phys.simulate(phys.PRESETS["mavic"], path, mics, dur, phys.Air(), phys.Options(seed=2),
                        progress=lambda *a: None)
    tr = res.truth
    tt = np.asarray(tr["t"])
    pos = path.pos(np.asarray(tr["emission_t"])[0])           # where the heard sound left the drone
    worst = 0.0
    for s0 in np.arange(0.5, dur - 1.0, 1.0):
        i0 = int(round((s0 - res.t0) * FS))
        blk = res.p[:, i0:i0 + FS]
        if blk.shape[1] < FS:
            continue
        az, el, *_ = A.srp_phat(blk, arr, FS, band=(500, 3900))
        k = np.argmin(np.abs(tt - (s0 + 0.5)))
        d = pos[k] - np.array([0, 0, 1.2])
        az_t = np.rad2deg(np.arctan2(d[1], d[0])) % 360
        worst = max(worst, adiff(az, az_t))
    check("drone flyover azimuth", worst <= 8, f"worst azimuth error over the pass {worst:.1f} deg (1 s blocks)")

    print("ALL PASS" if not fails else f"{len(fails)} FAILED: {', '.join(fails)}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
