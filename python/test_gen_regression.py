r"""
test_gen_regression.py - the generator still produces the reference outputs.

test_data/gen_reference.npz was first recorded from the generator before it was split into
stages (da_gen_physic.py v1.4 monolith, 14 Dec 2026); re-recorded for v1.6 (18 Dec) and v1.7
(24 Dec: preset blade_var / harm_hf_fwd / m300 roll-off, plus a flown-track case). The split generator reproduced it
bit for bit on Linux; here the check allows 1e-6 of each signal's peak (float32 storage,
other CPUs / numpy builds). A failure means a change altered the physics or the order of
the random draws - intended changes must re-record the reference:
    python python\test_gen_regression.py --record

Usage (from D:\GitHub\ADL):  python python\test_gen_regression.py
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import da_gen_physic as phys  # noqa: E402
from da_gen_env import (EnvSpec, environment, layer_diffuse, layer_floor, layer_infra, layer_pink,  # noqa: E402
                        layer_wind)

REF = os.path.join(HERE, "test_data", "gen_reference.npz")
QUIET = dict(progress=lambda *a: None)


def scenes():
    P = phys.PRESETS
    return [
        ("mini_fly_single", lambda: phys.simulate(P["mini"], phys.flyover(10, 10, 0.4), phys.mic_array("single", 1.2),
                                                  0.4, **QUIET)),
        ("m300_hover_uma8", lambda: phys.simulate(P["m300"], phys.hover(5, 3, 20), phys.mic_array("uma8", 1.2), 0.3,
                                                  phys.Air(25, 75), phys.Options(seed=3), **QUIET)),
        ("h520e_fly_opts", lambda: phys.simulate(
            phys.replace(P["h520e"], mass=1.983), phys.flyover(15, 12, 0.3, offset=5, heading_deg=30),
            phys.mic_array("line3:2", 1.0), 0.3, phys.Air(10, 80),
            phys.Options(seed=5, wander=0.3, attitude_jitter=2.0, rpm_common=0.5, load_mod_common=0.3), **QUIET)),
        ("fpv_free", lambda: phys.simulate(P["fpv"], phys.flyover(8, 20, 0.3), phys.mic_array("single", 0.5), 0.3,
                                           phys.Air(), phys.Options(seed=7, thickness=False, absorption=False,
                                                                    ground=None, harm_hf_jitter=0.0), **QUIET)),
        # v1.7: a flown track (climb + turn) with the impedance ground, turbulence and refraction
        ("mavic_track_v17", lambda: phys.simulate(
            P["mavic"], __import__("da_gen_kin").Track(np.array([-2.0, 0.0, 1.0, 2.0, 4.0]),
                                                      np.array([[40, 0, 20], [40, 0, 21], [42, 2, 24], [45, 6, 26], [50, 12, 28.0]])),
            phys.mic_array("line3:2", 1.0), 0.3, phys.Air(15, 70),
            phys.Options(seed=9, ground_sigma=200.0, turb_mu2=5e-6, refr_wind=6.0, refr_wind_dir_deg=0.0), **QUIET)),
    ]


def compute():
    out = {}
    for name, f in scenes():
        r = f()
        out[name] = r.p
        out[name + "_bpf"] = np.array(r.truth["bpf_hz"])
        out[name + "_pos"] = r.truth["pos_at_t"]
    rng = np.random.default_rng(11)
    n = 16000
    out["pink"] = layer_pink(rng, n, 3, 0.5)
    out["wind"] = layer_wind(rng, n, 16000, 3)
    out["infra"] = layer_infra(rng, n, 16000, 2)
    out["floor"] = layer_floor(rng, n, 16000, 2, 29.0)
    uma8 = phys.mic_array("uma8", 1.2)
    out["diffuse"] = layer_diffuse(rng, n, 16000, uma8)
    p = np.tile(out["m300_hover_uma8"], (1, 4))                 # 1.2 s, 7 channels
    out["env_mix"], _ = environment(p, 16000, EnvSpec(layers=("diffuse", "wind", "pink"), weights=(0.6, 0.3, 0.1),
                                                      snr_db=6.0, infra_db=3.0, infra_coherence=0.2, seed=4), uma8)
    return out


def main():
    out = compute()
    if "--record" in sys.argv:
        os.makedirs(os.path.dirname(REF), exist_ok=True)
        np.savez_compressed(REF, **{k: v.astype(np.float32) for k, v in out.items()})
        print(f"recorded {len(out)} arrays to {REF}")
        return
    ref = np.load(REF)
    bad = 0
    for k in ref.files:
        r, x = ref[k].astype(np.float64), out[k]
        tol = 1e-6 * max(np.abs(r).max(), 1e-30)
        ok = r.shape == x.shape and np.allclose(x, r, rtol=0, atol=tol)
        err = np.abs(x - r).max() / max(np.abs(r).max(), 1e-30) if r.shape == x.shape else np.inf
        print(f"{'PASS' if ok else 'FAIL'}  {k:22s} {str(x.shape):12s} max error {err:.1e} of peak")
        bad += not ok
    missing = set(out) - set(ref.files)
    for k in missing:
        print(f"FAIL  {k}: not in the reference")
    print("ALL PASS" if not bad and not missing else f"{bad + len(missing)} FAILED")
    sys.exit(1 if bad or missing else 0)


if __name__ == "__main__":
    main()
