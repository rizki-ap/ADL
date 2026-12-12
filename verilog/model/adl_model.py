#!/usr/bin/env python3
"""adl_model.py - bit-true model of the ADL FPGA front end (verilog/rtl).

    PDM bits --adl_pdm_rx (CIC4, /48)--> 64 kHz --adl_fir_dec (48 taps, /4)--> 16 kHz s16
    s16 (live or replay) --adl_dcblock--> s16 --adl_feat--> one 64-word record per frame

Every integer operation matches the RTL, so `python3 adl_model.py check` must
report zero differences against an RTL dump (see ../sim/Makefile).

Library:
    from adl_model import pdm_decimate, dcblock, feat_records, records_to_frames
    rec = feat_records(dcblock(x_s16))        # (n_frames, 64) int64
    F   = records_to_frames(rec)              # (n_frames, 59) float32, same columns as
                                              # python/da_det_features.py FeatureExtractor.frames
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import adl_const as C  # noqa: E402
import gen_adl_rom as G  # noqa: E402
from gen_fft_twiddle import twiddles  # noqa: E402

try:
    from numba import njit
except ImportError:                      # pure Python fallback (slow for long files)
    def njit(*a, **k):
        if a and callable(a[0]):
            return a[0]
        return lambda f: f

LOG_LUT = np.array(G.LOG_LUT, dtype=np.int64)
HANN = G.hann_q()
MEL = G.mel_table()
_, FIR = G.fir_coef()
_TW = np.array(twiddles(C.NFFT), dtype=np.int64)


# ======================================================================== live input
def pdm_bits(x, osr=C.CIC_R * C.FIR_DEC, seed=0):
    """2nd-order sigma-delta modulator (test stimulus only, not part of the design).
    x: float signal at 16 kHz in [-1, 1]; returns 0/1 bits at 16 kHz * osr."""
    from scipy.signal import resample_poly
    u = resample_poly(np.asarray(x, float), osr, 1)
    return _sdm2(u, seed)


@njit(cache=True)
def _sdm2(u, seed):
    np.random.seed(seed)
    out = np.zeros(len(u), np.int64)
    i1 = 0.0
    i2 = 0.0
    y = 0.0
    for n in range(len(u)):
        i1 += u[n] - y
        i2 += i1 - y
        b = 1 if i2 + 1e-9 * np.random.randn() >= 0 else 0
        y = 1.0 if b else -1.0
        out[n] = b
    return out


def _wrap(v, w=C.CIC_W):
    m = (1 << w) - 1
    v = v & m
    return np.where(v >= (1 << (w - 1)), v - (1 << w), v)


def cic(bits):
    """CIC, order CIC_N, decimation CIC_R, CIC_W-bit wrap-around (adl_pdm_rx.v).
    Integrator k uses the previous value of integrator k-1 (non-blocking chain)."""
    m = (1 << C.CIC_W) - 1
    v = np.where(np.asarray(bits) != 0, 1, -1).astype(np.int64)
    for k in range(C.CIC_N):
        prev = np.concatenate([[0], v[:-1]]) if k > 0 else v
        v = np.cumsum(prev & m) & m          # modular, never overflows int64
    d = v[C.CIC_R - 1::C.CIC_R]              # value after the R-th input of each block
    for _ in range(C.CIC_N):                 # combs at the low rate, M = 1
        d = (d - np.concatenate([[0], d[:-1]])) & m
    return _wrap(d)


def fir_dec(c):
    """48-tap FIR, decimation 4 (adl_fir_dec.v): output m uses inputs 4m+3 ... 4m-44."""
    c = np.asarray(c, np.int64)
    acc = np.convolve(c, FIR)[:len(c)]       # acc[n] = sum h[j] c[n-j]
    y = acc[C.FIR_DEC - 1::C.FIR_DEC] >> C.FIR_SH
    return np.clip(y, -32768, 32767)


def pdm_decimate(bits):
    return fir_dec(cic(bits))


# ======================================================================== DC blocker
@njit(cache=True)
def dcblock(x):
    """adl_dcblock.v: s = s + ((x - x_prev) << F) - (s >>> K); y = sat16((s + 2^(F-1)) >>> F)."""
    y = np.zeros(len(x), np.int64)
    s = 0
    xp = 0
    for n in range(len(x)):
        xi = int(x[n])
        s = s + ((xi - xp) << 8) - (s >> 9)
        xp = xi
        v = (s + 128) >> 8
        y[n] = 32767 if v > 32767 else (-32768 if v < -32768 else v)
    return y


assert C.DC_F == 8 and C.DC_K == 9, "dcblock() has DC_F / DC_K inlined for numba"


# ======================================================================== log2 unit
def bitlen(v):
    return int(v).bit_length()


def log2q(v):
    """L(v) = msb*1024 + LUT[next 10 bits], L(0) = 0 (GSL det_feat.v)."""
    v = int(v)
    if v <= 0:
        return 0
    p = v.bit_length() - 1
    mant = ((v << (10 - p)) if p < 10 else (v >> (p - 10))) & 1023
    return p * 1024 + int(LOG_LUT[mant])


def log2q_vec(v):
    """Vectorised log2q for 0 <= v < 2^53."""
    v = np.asarray(v, np.int64)
    _, e = np.frexp(v.astype(np.float64))
    p = (e - 1).astype(np.int64)
    p = np.where(v > 0, p, 0)
    lo = np.left_shift(v, np.clip(10 - p, 0, 63))
    hi = np.right_shift(v, np.clip(p - 10, 0, 63))
    mant = np.where(p < 10, lo, hi) & 1023
    return np.where(v > 0, p * 1024 + LOG_LUT[mant], 0)


# ======================================================================== FFT (vectorised fft_2048)
def _bitrev(n, bits=11):
    r = np.zeros_like(n)
    for i in range(bits):
        r |= ((n >> i) & 1) << (bits - 1 - i)
    return r


_BR = _bitrev(np.arange(C.NFFT))


def _rnd_sat(x, s):
    t = x + ((np.int64(1) << (s - 1)) - 1) + ((x >> s) & 1)
    y = t >> s
    sat = (y > 131071) | (y < -131072)
    return np.clip(y, -131072, 131071), sat


def _mag1(v):
    return np.where(v >= 0, v, ~v) & 0x1FFFF


def fft_frames(xr):
    """Bit-true fft_2048 (forward) on each row of xr (natural order, im = 0).
    Returns re, im (natural order), bfp_exp, err - identical to fft_model.fft_2048."""
    nf = xr.shape[0]
    re = np.zeros((nf, C.NFFT), np.int64)
    im = np.zeros((nf, C.NFFT), np.int64)
    re[:, _BR] = xr
    err = np.any((xr < -(1 << 16)) | (xr >= (1 << 16)), axis=1)
    sh = np.zeros(nf, np.int64)
    exp = np.zeros(nf, np.int64)
    c = np.arange(C.NFFT // 2)
    for s in range(11):
        half = 1 << s
        ia = ((c >> s) << (s + 1)) | (c & (half - 1))
        ib = ia | half
        k = (c & (half - 1)) << (10 - s)
        wr, wi = _TW[k, 0], _TW[k, 1]
        ar, ai, br, bi = re[:, ia], im[:, ia], re[:, ib], im[:, ib]
        mr = np.where(k == 0, br << 17, br * wr - bi * wi)
        mi = np.where(k == 0, bi << 17, br * wi + bi * wr)
        S = (17 + sh)[:, None]
        pr, s1 = _rnd_sat((ar << 17) + mr, S)
        pi, s2 = _rnd_sat((ai << 17) + mi, S)
        qr, s3 = _rnd_sat((ar << 17) - mr, S)
        qi, s4 = _rnd_sat((ai << 17) - mi, S)
        err |= np.any(s1 | s2 | s3 | s4, axis=1)
        re[:, ia], im[:, ia], re[:, ib], im[:, ib] = pr, pi, qr, qi
        mo = np.bitwise_or.reduce(_mag1(pr) | _mag1(pi) | _mag1(qr) | _mag1(qi), axis=1)
        if s < 10:
            sh = np.where(mo & (1 << 16), 2, np.where(mo & (1 << 15), 1, 0))
            exp += sh
    return re, im, exp, err


# ======================================================================== feature core
def frame_starts(n):
    return np.arange(0, n - C.NFFT + 1, C.HOP) if n >= C.NFFT else np.zeros(0, int)


def window_frames(x):
    """Frame, window and scale (adl_feat.v S_MAX / S_LOAD). Returns xw (nf, 2048) and r."""
    x = np.asarray(x, np.int64)
    st = frame_starts(len(x))
    idx = st[:, None] + np.arange(C.NFFT)[None, :]
    p = x[idx] * HANN[None, :]
    maxabs = np.abs(p).max(axis=1)
    r = np.array([max(0, bitlen(m) - C.XW_BITS) for m in maxabs], np.int64)
    half = np.where(r > 0, np.left_shift(np.int64(1), np.maximum(r - 1, 0)), 0)
    xw = (p + half[:, None]) >> r[:, None]
    return xw, r, st


def feat_records(x, frame0=0):
    """x: s16 samples after the DC blocker. Returns (n_frames, 64) int64 records."""
    xw, r, st = window_frames(x)
    nf = len(st)
    rec = np.zeros((nf, C.REC_WORDS), np.int64)
    if nf == 0:
        return rec
    re, im, bfp, err = fft_frames(xw)
    P = re[:, :C.NBIN] ** 2 + im[:, :C.NBIN] ** 2              # < 2^36
    L = log2q_vec(P)
    kb = np.arange(C.K_BAND_LO, C.K_BAND_HI + 1)
    S_all = P.sum(axis=1)
    S_band = P[:, kb].sum(axis=1)
    S_low = P[:, C.K_BAND_LO:C.K_LOW_HI + 1].sum(axis=1)
    S_kband = (P[:, kb] * kb[None, :]).sum(axis=1)
    SL_band = L[:, kb].sum(axis=1)
    # mel: band b_lo gets w_lo*P, band b_lo+1 gets w_hi*P
    mel = np.zeros((nf, C.N_MELS + 2), np.int64)                # index = band + 1
    for k, (valid, b, wl, wh) in enumerate(MEL):
        if not valid:
            continue
        mel[:, b + 1] += wl * P[:, k]
        mel[:, b + 2] += wh * P[:, k]
    mel = mel[:, 1:C.N_MELS + 1]
    # whitened harmonic comb
    Lc = L
    ks = np.arange(C.W_LO, C.W_HI + 1)
    S = np.zeros((nf, len(ks)), np.int64)
    for j in range(-C.FLOOR_HALF, C.FLOOR_HALF + 1):
        S += Lc[:, np.clip(ks + j, 0, C.NBIN - 1)]
    W = np.clip(C.FLOOR_BINS * Lc[:, ks] - S, 0, C.FLOOR_BINS * C.CLIP_L)   # bins W_LO..W_HI
    Wm = np.maximum(np.maximum(W[:, :-2], W[:, 1:-1]), W[:, 2:])           # bins W_LO+1..W_HI-1
    off = C.W_LO + 1
    k0 = np.arange(C.K0_LO, C.K0_HI + 1)
    comb = np.zeros((nf, len(k0)), np.int64)
    for h in range(1, C.N_HARM + 1):
        comb += Wm[:, h * k0 - off]
    best = comb.argmax(axis=1)                                 # first maximum, as the RTL
    rec[:, C.R_FRAME] = frame0 + np.arange(nf)
    rec[:, C.R_INFO] = (err.astype(np.int64) << 31) | (r << 16) | bfp
    rec[:, C.R_E] = bfp + r
    for b in range(C.N_MELS):
        rec[:, C.R_MEL + b] = [log2q(v) for v in mel[:, b]]
    rec[:, C.R_HSUM] = comb.max(axis=1)
    rec[:, C.R_F0] = k0[best]
    rec[:, C.R_LALL] = [log2q(v) for v in S_all]
    rec[:, C.R_LBAND] = [log2q(v) for v in S_band]
    rec[:, C.R_LLOW] = [log2q(v) for v in S_low]
    rec[:, C.R_LKBAND] = [log2q(v) for v in S_kband]
    rec[:, C.R_SLBAND] = SL_band
    rec[:, C.R_SAMPLE] = st
    rec[:, C.R_CHECK] = rec[:, C.R_FRAME]
    return rec


# ======================================================================== records -> float features
HANN_F = np.hanning(C.NFFT)
_LEVEL_REF = 10.0 * math.log10(C.NFFT * float((HANN_F.astype(np.float32) ** 2).sum()))
_DCT = np.cos(np.pi / C.N_MELS * (np.arange(C.N_MELS)[None, :] + 0.5) * np.arange(13)[:, None])


def records_to_frames(rec):
    """Convert records to the 59 frame features of da_det_features.py (same order, same units).
    This is what the HPS program does in C (adl_feat_from_record)."""
    rec = np.asarray(rec, np.int64)
    E = rec[:, C.R_E].astype(np.float64)
    off2 = 2.0 * E - 62.0                       # log2 of the integer power -> float units (x / 32768)
    q = 1.0 / (1 << C.LOG_F)
    lmel2 = rec[:, C.R_MEL:C.R_MEL + C.N_MELS] * q - C.MEL_WQ + off2[:, None]
    lm = lmel2 * math.log(2.0)                  # natural log, as da_det_features.py
    lm_rel = lm - lm.mean(axis=1, keepdims=True)
    mfcc = lm @ _DCT.T
    harm = rec[:, C.R_HSUM] * (10.0 * math.log10(2.0)) * q / (C.N_HARM * C.FLOOR_BINS)
    f0 = rec[:, C.R_F0] * C.DF
    lband = rec[:, C.R_LBAND] * q
    flat = 2.0 ** (rec[:, C.R_SLBAND] * q / C.N_BAND - lband + math.log2(C.N_BAND))
    cent = C.DF * 2.0 ** (rec[:, C.R_LKBAND] * q - lband)
    lowr = 2.0 ** (rec[:, C.R_LLOW] * q - lband)
    level = 10.0 * math.log10(2.0) * (rec[:, C.R_LALL] * q + off2) - _LEVEL_REF
    return np.column_stack([lm_rel, mfcc, harm, f0, flat, cent, lowr, level]).astype(np.float32)


# ======================================================================== RTL comparison
def read_dump(fn):
    """RTL dump: one record per line, 64 hex words."""
    rows = []
    with open(fn) as f:
        for line in f:
            w = line.split()
            if len(w) == C.REC_WORDS:
                rows.append([int(v, 16) for v in w])
    return np.array(rows, np.int64).reshape(-1, C.REC_WORDS)


def _u32(a):
    return np.asarray(a, np.int64) & 0xFFFFFFFF


def compare(model, rtl, label=""):
    n = min(len(model), len(rtl))
    d = _u32(model[:n]) != _u32(rtl[:n])
    bad = int(d.sum())
    print(f"{label}: {len(rtl)} RTL records, {len(model)} model records, {bad} differing words")
    if bad:
        fr, wd = np.argwhere(d)[0]
        print(f"  first difference: record {fr} word {wd}: model {_u32(model[fr, wd]):08x} rtl {_u32(rtl[fr, wd]):08x}")
    return bad == 0 and len(model) == len(rtl)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="ADL bit-true model")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("selftest", help="vectorised FFT vs GSL fft_model, record sanity")
    a = ap.parse_args()
    if a.cmd == "selftest":
        import fft_model
        rng = np.random.default_rng(1)
        x = rng.integers(-30000, 30000, 4096)
        xw, r, st = window_frames(x)
        re, im, e, err = fft_frames(xw[:2])
        for i in range(2):
            rr, ii, ee, er = fft_model.fft_2048(list(xw[i]), [0] * C.NFFT)
            ok = (np.array(rr) == re[i]).all() and (np.array(ii) == im[i]).all() and ee == e[i]
            print(f"frame {i}: vectorised FFT {'== ' if ok else '!= '}fft_model (bfp {e[i]}, r {r[i]})")
    else:
        ap.print_help()
