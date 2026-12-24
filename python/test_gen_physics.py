r"""
test_gen_physics.py - checks the generator's physics against closed-form results.

  1. Air absorption: ISO 9613-1 formula vs the ISO 9613-2 table (10 and 20 C, 70 % RH)
  2. Loading noise: a hovering rotor with steady loads concentrated at r_e vs
     Gutin's formula (1936) for every blade-pass harmonic m,
        p_m,rms = m B Omega / (2 sqrt2 pi c r) |T cos(theta) - Q c / (Omega r_e^2)| J_mB(m B Omega r_e sin(theta) / c)
     theta from the thrust axis; over the full directivity (10-170 deg)
  3. Thickness noise: a rotating compact volume V vs its far-field harmonics,
        p_m,rms = B rho0 V (m B Omega)^2 J_mB(m B Omega r_e sin(theta) / c) / (2 sqrt2 pi r)
  4. Doppler: blade-pass frequency heard before and after a 30 m/s flyover vs
     f0 / (1 - M cos(phi)) at the emission time
  5. Spherical spreading: doubling the distance lowers the level by 6.02 dB

Usage (from D:\GitHub\ADL):  python python\test_gen_physics.py [--plot python\gen_fig]
Prints PASS / FAIL per check; exit code 1 on any failure.
"""
import argparse
import os
import sys

import numpy as np
from scipy.special import jv

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import da_gen_physic as phys  # noqa: E402

QUIET = dict(progress=lambda *a: None)
STEADY = dict(thickness=False, arm_depth=0.0, load_mod=0.0, harm_hf_jitter=0.0, harm_hf_mod=0.0, turbulence=0.0, selfnoise=0.0, rpm_jitter=0.0, trim=0.0,
              harm_amp=0.0, rpm_spread=0.0,
              ground=None, absorption=False)


def harmonic_rms(p, fs, f0):
    """RMS amplitude of the component at f0 (Hann window, energy of +-3 bins, Parseval-exact)."""
    n = len(p)
    w = np.hanning(n)
    X = np.fft.rfft(p * w)
    f = np.fft.rfftfreq(n, 1.0 / fs)
    k = int(np.argmin(np.abs(f - f0)))
    e = (np.abs(X[max(k - 3, 1):k + 4]) ** 2).sum()
    return float(np.sqrt(2.0 * e / (n * (w ** 2).sum())))


def rotor_test_setup(air):
    spec = phys.DroneSpec("test", mass=0.9, n_rotors=1, arm=0.0, radius=0.12, blades=2, chord=0.018,
                          rotor_height=0.0)
    L = phys.rotor_loads(spec, air, 0.0)
    re = 0.8 * spec.radius
    return spec, L, re


def at_angle(spec, loads, air, th_deg, r, opt):
    th = np.radians(th_deg)
    mic = np.array([[r * np.sin(th), 0.0, r * np.cos(th)]])
    res = phys.simulate(spec, phys.hover(0, 0, 0.0), mic, 1.0, air, opt, t_start=0.5, loads=loads, **QUIET)
    return res.p[0], res.fs


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--plot", default=None, help="folder for the directivity figure")
    a = ap.parse_args()
    air = phys.Air(20.0, 70.0)
    ok_all = True

    def report(name, ok, detail):
        nonlocal ok_all
        ok_all &= ok
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")

    # ---------------------------------------------------------------- 1. absorption
    f = [63, 125, 250, 500, 1000, 2000, 4000, 8000]
    table = {10: [0.1, 0.4, 1.0, 1.9, 3.7, 9.7, 32.8, 117.0], 20: [0.1, 0.3, 1.1, 2.8, 5.0, 9.0, 22.9, 76.6]}
    worst = 0.0
    for tc, ref in table.items():
        got = phys.Air(tc, 70.0).absorption_db_per_m(f) * 1000
        worst = max(worst, max(abs(g - r) / max(r, 1.0) for g, r in zip(got, ref)))
    report("ISO 9613-1 absorption vs ISO 9613-2 table", worst < 0.05, f"worst relative difference {worst:.1%}")

    # ---------------------------------------------------------------- 2. Gutin
    spec, L, re = rotor_test_setup(air)
    L1 = phys.single_station(L, re)
    T, Q, Om, B, c = L.thrust, L.torque, L.omega, spec.blades, air.c
    opt = phys.Options(fs=16000, fs_src=192000, **STEADY)
    r = 100.0
    thetas = np.arange(10, 171, 10)
    sim1, gut1, errs = [], [], []
    for th in thetas:
        p, fs = at_angle(spec, L1, air, th, r, opt)
        for m in (1, 2, 3):
            x = m * B * Om * re * np.sin(np.radians(th)) / c
            g = m * B * Om / (2 * np.sqrt(2) * np.pi * c * r) * abs(T * np.cos(np.radians(th)) - Q * c / (Om * re ** 2)) * abs(jv(m * B, x))
            s = harmonic_rms(p, fs, m * B * Om / (2 * np.pi))
            if m == 1:
                sim1.append(s)
                gut1.append(g)
            tq = abs(T * np.cos(np.radians(th)) - Q * c / (Om * re ** 2))
            cancel = tq < 0.05 * (abs(T * np.cos(np.radians(th))) + Q * c / (Om * re ** 2))
            if not cancel and g > 1e-8:          # the T and Q terms cancel near one angle (a deep null where
                errs.append(20 * np.log10(s / g))   # the far-field formula's neglected terms dominate)
            elif m == 1:
                print(f"      theta {th} deg: T and Q terms cancel (null), sim {20 * np.log10(s / 2e-5):.1f} dB SPL, "
                      f"Gutin {20 * np.log10(g / 2e-5):.1f} dB SPL - not compared")
    e = np.array(errs)
    report("loading noise vs Gutin (m = 1-3, theta 10-170 deg, r = 100 m)", np.abs(e).max() < 0.5,
           f"{len(e)} harmonics, difference mean {e.mean():+.3f} dB, max |{np.abs(e).max():.3f}| dB "
           f"(T {T:.2f} N, Q {Q:.3f} N m, BPF {B * Om / 2 / np.pi:.1f} Hz)")

    # ---------------------------------------------------------------- 3. thickness
    V = 2e-6
    Lt = phys.replace(L1, dT=np.array([0.0]), dD=np.array([0.0]), dV=np.array([V]))
    optt = phys.Options(fs=16000, fs_src=192000, **{**STEADY, "thickness": True})
    errs = []
    for th in (90, 70, 50):
        p, fs = at_angle(spec, Lt, air, th, r, optt)
        for m in (1, 2):
            x = m * B * Om * re * np.sin(np.radians(th)) / c
            g = B * air.rho * V * (m * B * Om) ** 2 * abs(jv(m * B, x)) / (2 * np.sqrt(2) * np.pi * r)
            errs.append(20 * np.log10(harmonic_rms(p, fs, m * B * Om / (2 * np.pi)) / g))
    e = np.array(errs)
    report("thickness noise vs rotating-monopole formula (m = 1-2)", np.abs(e).max() < 0.5,
           f"difference mean {e.mean():+.3f} dB, max |{np.abs(e).max():.3f}| dB")

    # ---------------------------------------------------------------- 4. Doppler
    v = 30.0
    optd = phys.Options(fs=16000, fs_src=96000, **STEADY)
    path = phys.flyover(10.0, v, 8.0)
    mic = np.array([[0.0, 0.0, 1.2]])
    res = phys.simulate(spec, path, mic, 8.0, air, optd, loads=L1, **QUIET)
    f0 = B * Om / (2 * np.pi)
    errs = []
    for tr in (1.0, 7.0):                                   # approaching, receding
        i0 = int((tr - 0.5) * res.fs)
        seg = res.p[0][i0:i0 + res.fs]
        n = 16 * len(seg)
        X = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n))
        fr = np.fft.rfftfreq(n, 1.0 / res.fs)
        m = (fr > 0.7 * f0) & (fr < 1.3 * f0)
        f_meas = fr[m][np.argmax(X[m])]
        te = phys._emission_time(path, mic[0], np.array([tr]), air.c)[0]
        d = mic[0] - path.pos(np.array([te]))[0]
        M = v / air.c * np.dot(path.velocity / v, d / np.linalg.norm(d))
        f_pred = f0 / (1 - M)
        errs.append((f_meas - f_pred) / f_pred)
        print(f"      t = {tr:.0f} s: measured {f_meas:.2f} Hz, predicted {f_pred:.2f} Hz (rest {f0:.2f} Hz)")
    report("Doppler shift of the blade-pass frequency (30 m/s)", max(abs(x) for x in errs) < 0.005,
           f"errors {', '.join(f'{x:+.2%}' for x in errs)}")

    # ---------------------------------------------------------------- 5. spreading
    p1, fs = at_angle(spec, L1, air, 90, 50.0, opt)
    p2, _ = at_angle(spec, L1, air, 90, 100.0, opt)
    d = 20 * np.log10(harmonic_rms(p1, fs, f0) / harmonic_rms(p2, fs, f0))
    report("spherical spreading 50 m -> 100 m", abs(d - 6.02) < 0.1, f"{d:.3f} dB (expected 6.02)")

    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        os.makedirs(a.plot, exist_ok=True)
        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        ax.plot(thetas, 20 * np.log10(np.array(gut1) / 2e-5), "-", color="#8a8f98", lw=3, label="Gutin (analytic)")
        ax.plot(thetas, 20 * np.log10(np.array(sim1) / 2e-5), "o", color="#2a6fdb", ms=5, label="da_gen_physic (FW-H)")
        ax.set_xlabel("angle from the thrust axis (deg); 0 = above the rotor, 180 = below")
        ax.set_ylabel("BPF level at 100 m (dB SPL)")
        ax.set_title("Steady loading noise of one rotor: directivity of the first harmonic", fontsize=10)
        ax.legend(frameon=False, fontsize=8)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(os.path.join(a.plot, "gutin_directivity.png"), dpi=130)
        print(f"Wrote {os.path.join(a.plot, 'gutin_directivity.png')}")

    # ---------------------------------------------------------------- 6. v1.7 ground, turbulence, flight
    import da_gen_kin as kin
    import da_gen_prop as prop
    fq = np.array([63, 125, 250, 500, 1000, 2000.0])
    hs, hr, R = 1.0, 1.2, 100.0
    d, r2 = np.hypot(R, hs - hr), np.hypot(R, hs + hr)
    Qg = np.conj(prop.spherical_reflection(fq, r2, (hs + hr) / r2, 200.0, 343.0))
    ea = 20 * np.log10(np.abs(1 + d / r2 * Qg * np.exp(2j * np.pi * fq / 343.0 * (r2 - d))))
    report("impedance ground, grass 200 kPa s/m^2, 1 m / 1.2 m / 100 m (Embleton): dip near 500 Hz, gain at 63 Hz",
           ea[3] < -12 and ea[0] > 3 and int(np.argmin(ea)) in (2, 3, 4),
           "excess attenuation " + " ".join(f"{a:+.1f}" for a in ea) + " dB")
    hard = np.abs(np.conj(prop.spherical_reflection(fq, r2, (hs + hr) / r2, 1e7, 343.0)))
    report("impedance ground -> rigid for a huge flow resistivity", np.allclose(hard, 1.0, atol=0.02),
           f"|Q| {hard.min():.3f}..{hard.max():.3f}")
    mics2 = np.array([[0.0, 0.0, 1.0]])
    gg = []
    for sd in range(8):
        tb = prop.Turbulence(mics2, 60.0, phys.Options(seed=sd, turb_mu2=5e-6), 1)
        gg += [np.abs(tb.gain(0, t, np.array([500.0, 2000.0]), 200.0, 343.0)) ** 2 for t in np.arange(0, 60, 0.05)]
    gg = np.array(gg)
    report("turbulence keeps the mean energy (gain^2 mean, 500 Hz / 2 kHz, 200 m)", np.all(np.abs(gg.mean(0) - 1) < 0.1),
           f"{gg.mean(0)[0]:.2f} / {gg.mean(0)[1]:.2f}, fade sd {10 * np.log10(gg + 1e-9).std(0)[1]:.1f} dB at 2 kHz")
    sp3, ld3 = phys.PRESETS["mavic"], None
    ld3 = kin.rotor_loads(sp3, air, 0.0)
    om = []
    for rate in (-3.0, 3.0, 6.0):
        trk = kin.climb(0, 0, 40, 40 + rate * 8, rate)
        st = kin.flight_state(sp3, air, trk, np.linspace(3, 6, 200), ld3, phys.Options())
        om.append(st.omega.mean() / ld3.omega)
    report("climb physics: rotor speed rises in climbs and in the vortex ring (descent near hover inflow)",
           om[1] > 1.05 and om[2] > om[1] and om[0] > 1.0, "omega / hover at -3, +3, +6 m/s: " + " ".join(f"{o:.3f}" for o in om))
    tt6 = np.arange(0, 6, 0.1)
    tk = kin.Track(tt6, np.stack([np.zeros(60), np.where(tt6 < 3, 0, 1.5 * (tt6 - 3) ** 2), np.full(60, 20.0)], 1))
    st = kin.flight_state(sp3, air, tk, np.linspace(0.5, 5.5, 4000), ld3, phys.Options())
    jump = np.degrees(np.abs(np.diff(st.heading)).max()) * 4000 / 5.0
    turned = np.degrees(st.heading[-1] - st.heading[0])
    report("Track heading turns smoothly from hover yaw to flight direction (no rotor jumps)", jump < 400 and 60 < turned < 120,
           f"turned {turned:.0f} deg, max yaw rate {jump:.0f} deg/s")
    print("ALL PASS" if ok_all else "SOME CHECKS FAILED")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
