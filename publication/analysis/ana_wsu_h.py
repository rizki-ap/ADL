import numpy as np
K_MAX=10
def harmonics(f, S, f0, k_max=K_MAX):
    """Power (above the local floor) and floor of harmonics k*f0, k = 1..k_max."""
    out, floor = [], []
    df = f[1] - f[0]
    for k in range(1, k_max + 1):
        fc = k * f0
        w = max(6.0, 0.025 * fc)
        win = np.abs(f - fc) <= w
        ring = (np.abs(f - fc) > 1.6 * w) & (np.abs(f - fc) <= max(40.0, 0.15 * fc))
        fl = np.median(S[ring]) if ring.any() else np.nan
        out.append(max(S[win].sum() - fl * win.sum(), 0.0) * df)
        floor.append(fl * win.sum() * df)
    return np.array(out), np.array(floor)


