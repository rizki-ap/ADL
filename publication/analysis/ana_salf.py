import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt, welch
FS = 16000
NPER = 4096
DRONES = [("m300", None, "Ed_M3_10_F15_*_M5.wav"), ("mini", None, "Ed_3p_10_F15_*_M5.wav"),
          ("fpv", None, "Ed_Fp_10_F15_*_M5.wav"), ("h520e", 1.983, "Ed_Yn_10_F15_*_M5.wav")]
OFFSETS = np.arange(-9.0, 9.01, 1.0)
EL_BINS = ((45, 91), (25, 45), (12, 25), (6, 12), (3, 6))


def band_env(x, fs, win=0.5):
    sos = butter(4, [100, 4000], "bandpass", fs=fs, output="sos")
    y = sosfiltfilt(sos, x) ** 2
    n = int(win * fs)
    return np.convolve(y, np.ones(n) / n, "same")


def psd(x):
    f, S = welch(x, FS, nperseg=NPER, noverlap=NPER // 2)
    return f, S


def f0_search(f, S, f_nom):
    best, f0b = -np.inf, f_nom
    L = np.log(S + 1e-30)
    for f0 in np.arange(0.85 * f_nom, 1.15 * f_nom, 0.25):
        sc = 0.0
        for k in range(1, 7):
            m = np.abs(f - k * f0) <= max(3.0, 0.012 * k * f0)
            ring = (np.abs(f - k * f0) > 0.03 * k * f0) & (np.abs(f - k * f0) < 0.12 * k * f0)
            if m.any() and ring.any():
                sc += L[m].max() - np.median(L[ring])
        if sc > best:
            best, f0b = sc, f0
    return f0b


def blocks(x, centre, fs=FS):
    out = []
    for tau in OFFSETS:
        a = int((centre + tau - 0.5) * fs)
        out.append(x[a:a + fs] if 0 <= a and a + fs <= len(x) else None)
    return out


