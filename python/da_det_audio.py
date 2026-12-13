"""Audio input: read any common WAV format, mix to mono, remove DC, resample to 16 kHz."""

import struct

import numpy as np
from scipy.signal import resample_poly

FS = 16000  # sample rate of the whole pipeline (same as DADS)

_PCM, _FLOAT, _EXT = 1, 3, 0xFFFE


def read_wav(path):
    """Return (samples[n, channels] float64, sample_rate, is_float).

    Integer PCM is scaled to +-1 (full scale); float files keep their own units
    (e.g. pascals for Salford). Handles 8/16/24/32-bit PCM, 32/64-bit float,
    WAVE_FORMAT_EXTENSIBLE and extra chunks.
    """
    with open(path, "rb") as f:
        data = f.read()
    if data[:4] not in (b"RIFF", b"RF64") or data[8:12] != b"WAVE":
        raise ValueError(f"{path}: not a WAV file")
    pos, fmt, raw = 12, None, None
    while pos + 8 <= len(data):
        cid = data[pos:pos + 4]
        size = struct.unpack("<I", data[pos + 4:pos + 8])[0]
        body = pos + 8
        if cid == b"fmt ":
            fmt = data[body:body + size]
        elif cid == b"data":
            if size in (0, 0xFFFFFFFF) or body + size > len(data):
                size = len(data) - body
            raw = data[body:body + size]
            if fmt is not None:
                break
        pos = body + size + (size & 1)
    if fmt is None or raw is None:
        raise ValueError(f"{path}: missing fmt or data chunk")
    tag, ch, sr, _, block, bits = struct.unpack("<HHIIHH", fmt[:16])
    if tag == _EXT and len(fmt) >= 26:
        tag = struct.unpack("<H", fmt[24:26])[0]
    width = block // ch
    raw = raw[: len(raw) // block * block]
    if tag == _FLOAT and width in (4, 8):
        x = np.frombuffer(raw, "<f4" if width == 4 else "<f8").astype(np.float64)
    elif tag == _PCM and width == 1:
        x = (np.frombuffer(raw, np.uint8).astype(np.float64) - 128.0) / 128.0
    elif tag == _PCM and width == 2:
        x = np.frombuffer(raw, "<i2").astype(np.float64) / 32768.0
    elif tag == _PCM and width == 3:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        x = np.where(v & 0x800000, v - 0x1000000, v).astype(np.float64) / 8388608.0
    elif tag == _PCM and width == 4:
        x = np.frombuffer(raw, "<i4").astype(np.float64) / 2147483648.0
    else:
        raise ValueError(f"{path}: unsupported WAV format (tag {tag}, {8 * width}-bit)")
    return x.reshape(-1, ch), sr, tag == _FLOAT


def load(path, channel=None, fs=FS, array="uma8"):
    """Read a WAV file as mono float at `fs` Hz with the DC offset removed.

    channel: 1-based channel number, or None:
      * a file with the channel layout of `array` (device/mics/<array>.json; default
        the UMA-8: 8 raw channels, or its 7 microphone channels) -> the array's detector
        microphone (the UMA-8 centre mic);
      * any other multichannel file -> the mix of all channels.
    Returns (signal, fs). Absolute level is kept (dBFS or file units); the
    detector features are level-independent, so this does not matter for them.
    """
    xs, sr, _ = read_wav(path)
    if channel is not None:
        x = xs[:, channel - 1]
    elif xs.shape[1] == 1:
        x = xs[:, 0]
    else:
        x = None
        if array:
            from da_det_array import load_array
            arr = load_array(array)
            if xs.shape[1] in (arr.channels_in_file, arr.n_mics):
                x = arr.detector_signal(xs)
        if x is None:
            x = xs.mean(axis=1)
    x = x - x.mean()
    if sr != fs:
        g = np.gcd(int(sr), int(fs))
        x = resample_poly(x, fs // g, sr // g)
    return x.astype(np.float32), fs
