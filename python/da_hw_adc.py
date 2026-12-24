r"""
da_hw_adc.py - hardware model stage CONVERTER: capsule output (full scale 1.0) -> 16-bit counts.

Part of the hardware model (da_hw_*). Two paths, both ending in signed 16-bit samples at 16 kHz:

  fast       (word length from the device file's board.bits, else 16 = the FPGA)
             the PDM front end's transfer function applied to the samples, then rounding and
             saturation to s16 (the FPGA's y = sat16(...)). The response is computed from the same
             constants as the FPGA: CIC order 4, decimation 48 at 3.072 MHz, then the 48-tap FIR / 4
             (verilog/rom/adl_fir.hex). Sigma-delta noise is far below the capsule self-noise in band
             and is left out.
  bitexact   verilog/model/adl_model.py: sigma-delta bit stream (its test modulator), CIC, FIR,
             exactly as the RTL computes them. Slow (3.072 Mbit/s per channel); for checks.
The FPGA chain's constant delay (CIC + FIR group delay, the same on every channel) is left out.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
VERILOG = os.path.join(os.path.dirname(HERE), "verilog")
PDM_HZ = 3_072_000
CIC_N, CIC_R, FIR_DEC = 4, 48, 4
FS_OUT = PDM_HZ // CIC_R // FIR_DEC          # 16 kHz


def fir_taps(path=os.path.join(VERILOG, "rom", "adl_fir.hex")):
    """The FPGA FIR coefficients (signed hex, one per line), normalised to unit DC gain."""
    if not os.path.exists(path):
        return None
    raw = np.array([int(s, 16) for s in open(path).read().split()], np.int64)
    for bits in range(16, 33):                     # word width: the one that makes the taps symmetric
        v = np.where(raw >= 2 ** (bits - 1), raw - 2 ** bits, raw)
        if raw.max() < 2 ** bits and np.array_equal(v, v[::-1]) and v.sum() > 0:
            return v.astype(float) / v.sum()
    raise ValueError(f"cannot read FIR taps from {path}")


def chain_response(f):
    """|H(f)| of CIC4/48 at 3.072 MHz followed by the FIR at 64 kHz (unit DC gain)."""
    f = np.asarray(f, float)
    x = np.pi * f / PDM_HZ
    with np.errstate(invalid="ignore", divide="ignore"):
        cic = np.where(f == 0, 1.0, np.abs(np.sin(CIC_R * x) / (CIC_R * np.sin(x))) ** CIC_N)
    h = fir_taps()
    if h is None:
        return cic
    w = 2 * np.pi * f / (PDM_HZ / CIC_R)
    fir = np.abs(np.exp(-1j * np.outer(w, np.arange(len(h)))) @ h)
    return cic * fir


def fast(x, fs, bits=16):
    """(n_ch, n) full-scale samples at fs (= 16 kHz) -> (n_ch, n) integer counts, `bits` wide
    (16 = the FPGA front end; 24 = a USB array such as the UMA-8)."""
    if fs != FS_OUT:
        raise ValueError(f"fast path expects {FS_OUT} Hz input, got {fs}")
    x = np.atleast_2d(np.asarray(x, float))
    n = x.shape[1]
    nf = int(2 ** np.ceil(np.log2(n + 256)))
    H = chain_response(np.fft.rfftfreq(nf, 1.0 / fs))
    y = np.fft.irfft(np.fft.rfft(x, nf, axis=1) * H, nf, axis=1)[:, :n]
    fsc = 2.0 ** (bits - 1)
    return np.clip(np.round(y * fsc), -fsc, fsc - 1).astype(np.int16 if bits <= 16 else np.int32)


def bitexact(x, fs):
    """Through the FPGA's bit-true model (sigma-delta stimulus -> CIC -> FIR)."""
    sys.path.insert(0, os.path.join(VERILOG, "model"))
    import adl_model as M
    x = np.atleast_2d(np.asarray(x, float))
    if fs != FS_OUT:
        raise ValueError(f"bitexact path expects {FS_OUT} Hz input, got {fs}")
    out = []
    for ch, xc in enumerate(x):
        bits = M.pdm_bits(np.clip(xc, -0.7, 0.7), seed=ch)       # the test modulator is stable to ~0.7 FS
        out.append(M.pdm_decimate(bits)[: len(xc)])
    n = min(len(o) for o in out)
    return np.array([o[:n] for o in out]).astype(np.int16)
