r"""
plot_wav.py - show the waveform, spectrogram and average spectrum of .wav files.

Reads any common WAV sample format and adjusts the plot to it automatically:
  * integer PCM 8 / 16 / 24 / 32 bit  -> scaled to full scale (+-1), levels in dBFS
  * float 32 / 64 bit (e.g. Salford)   -> kept in the file's own units, levels in
    dB re 1 unit; with --pa the values are taken as pascals and shown as dB SPL
  * plain and WAVE_FORMAT_EXTENSIBLE headers, extra chunks (fact, PEAK, LIST ...)
  * any sample rate: FFT size, frequency axis and overlap follow the sample rate
  * multi-channel: mixes to mono, or pick one channel with --channel
  * long files: the waveform is drawn as a min/max envelope so it stays fast

Usage (PowerShell, from D:\GitHub\ADL):
    python python\plot_wav.py dataset\DADS\dev\DADS_1_17_1011_316s.wav
    python python\plot_wav.py dataset\salford\wav\Ed_M3_10_F15_N_E_dw_ev1_M5.wav --pa
    python python\plot_wav.py "dataset\salford\wav\Ed_Yn_*_M5.wav" --max 3 --fmax 4000
    python python\plot_wav.py some.wav --save figures      # save PNGs instead of a window
    python python\plot_wav.py some.wav --play              # also play it (Windows, PCM files)
    python python\plot_wav.py some.wav --info              # print the format only, no plot

In the window you can zoom (magnifier icon) and pan (cross-arrows icon);
the home icon resets the view.
"""

import argparse
import glob
import os
import struct
import sys

try:
    import numpy as np
    import matplotlib.pyplot as plt
except ImportError:
    sys.exit("Run:  python -m pip install -U numpy matplotlib")

FMT_PCM, FMT_FLOAT, FMT_EXT = 1, 3, 0xFFFE


def read_wav(path):
    """Read a WAV file. Returns (samples[n, ch] float64, sample_rate, info dict)."""
    with open(path, "rb") as f:
        data = f.read()
    if data[:4] not in (b"RIFF", b"RF64") or data[8:12] != b"WAVE":
        raise ValueError("not a RIFF/WAVE file")
    pos, fmt, raw = 12, None, None
    while pos + 8 <= len(data):
        cid = data[pos:pos + 4]
        size = struct.unpack("<I", data[pos + 4:pos + 8])[0]
        body = pos + 8
        if cid == b"fmt ":
            fmt = data[body:body + size]
        elif cid == b"data":
            if size in (0, 0xFFFFFFFF) or body + size > len(data):  # streaming / RF64 / truncated
                size = len(data) - body
            raw = data[body:body + size]
            if fmt is not None:
                break
        pos = body + size + (size & 1)
    if fmt is None or raw is None:
        raise ValueError("missing fmt or data chunk")

    tag, ch, sr, _, block, bits = struct.unpack("<HHIIHH", fmt[:16])
    if tag == FMT_EXT and len(fmt) >= 26:
        valid_bits = struct.unpack("<H", fmt[18:20])[0]
        tag = struct.unpack("<H", fmt[24:26])[0]        # first 2 bytes of the SubFormat GUID
        bits_note = f"{valid_bits} valid of {bits}" if valid_bits and valid_bits != bits else ""
    else:
        bits_note = ""
    width = block // ch if ch else bits // 8
    n = len(raw) // block
    raw = raw[: n * block]

    if tag == FMT_FLOAT and width in (4, 8):
        x = np.frombuffer(raw, dtype="<f4" if width == 4 else "<f8").astype(np.float64)
        kind = f"float {8 * width}-bit"
    elif tag == FMT_PCM and width == 1:
        x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
        kind = "PCM 8-bit"
    elif tag == FMT_PCM and width == 2:
        x = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
        kind = "PCM 16-bit"
    elif tag == FMT_PCM and width == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        v = np.where(v & 0x800000, v - 0x1000000, v)
        x = v.astype(np.float64) / 8388608.0
        kind = "PCM 24-bit"
    elif tag == FMT_PCM and width == 4:
        x = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2147483648.0
        kind = "PCM 32-bit"
    else:
        raise ValueError(f"unsupported WAV format (tag {tag}, {8 * width}-bit)")
    if bits_note:
        kind += f" ({bits_note})"
    info = {"kind": kind, "is_float": tag == FMT_FLOAT, "channels": ch, "rate": sr,
            "frames": n, "duration": n / sr if sr else 0.0}
    return x.reshape(-1, ch), sr, info


def level_db(v, ref):
    return 20 * np.log10(np.maximum(v, 1e-20) / ref)


def plot_one(path, args):
    xs, sr, info = read_wav(path)
    if args.channel is not None:
        if not 1 <= args.channel <= info["channels"]:
            raise ValueError(f"--channel {args.channel}: file has {info['channels']} channel(s)")
        x = xs[:, args.channel - 1]
        ch_txt = f"ch {args.channel}/{info['channels']}"
    else:
        x = xs.mean(axis=1)
        ch_txt = "mono" if info["channels"] == 1 else f"{info['channels']} ch mixed"

    # --- units: decided from the sample format, or forced with --pa
    if args.pa:
        ref, unit, db_unit = 20e-6, "Pa", "dB SPL"
    elif info["is_float"]:
        ref, unit, db_unit = 1.0, "file units", "dB re 1"
    else:
        ref, unit, db_unit = 1.0, "full scale", "dBFS"

    peak = float(np.max(np.abs(x))) if x.size else 0.0
    rms = float(np.sqrt(np.mean((x - x.mean()) ** 2))) if x.size else 0.0
    dc = float(x.mean()) if x.size else 0.0
    print(f"{os.path.basename(path)}: {info['kind']}, {sr} Hz, {ch_txt}, {info['duration']:.2f} s, "
          f"peak {peak:.4g} {unit}, RMS {level_db(rms, ref):.1f} {db_unit}, DC {dc:.3g}")
    if info["is_float"] and not args.pa and peak > 1.5:
        print("   values exceed +-1: probably calibrated (e.g. pascals). Try --pa for dB SPL.")
    if args.info:
        return None

    # --- sizes that follow the sample rate and the length
    fmax = min(args.fmax, sr / 2)
    nfft = args.nfft or int(2 ** np.ceil(np.log2(0.064 * sr)))          # ~64 ms window
    nfft = max(64, min(nfft, 2 ** int(np.log2(max(len(x), 64)))))
    long_file = len(x) / sr > 60
    noverlap = nfft // 2 if long_file else nfft * 3 // 4
    if args.dc:
        x = x - dc

    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(10, 8),
                                     gridspec_kw={"height_ratios": [1, 2, 1.3]})
    fig.suptitle(f"{os.path.basename(path)}\n{info['kind']}  |  {sr} Hz  |  {ch_txt}  |  "
                 f"{info['duration']:.2f} s  |  RMS {level_db(rms, ref):.1f} {db_unit}", fontsize=10)

    # waveform (min/max envelope for long files)
    t_end = len(x) / sr
    if len(x) > 200_000:
        k = int(np.ceil(len(x) / 4000))
        m = len(x) // k * k
        seg = x[:m].reshape(-1, k)
        tt = (np.arange(seg.shape[0]) + 0.5) * k / sr
        a1.fill_between(tt, seg.min(axis=1), seg.max(axis=1), lw=0, color="C0")
    else:
        a1.plot(np.arange(len(x)) / sr, x, lw=0.5)
    a1.set_xlim(0, t_end if t_end > 0 else 1)
    a1.set_ylabel(f"amplitude ({unit})")

    # spectrogram, colour scale in the chosen dB unit
    Pxx, f, t, im = a2.specgram(x, NFFT=nfft, Fs=sr, noverlap=noverlap, cmap="magma",
                                scale="dB", mode="psd")
    top = 10 * np.log10(np.max(Pxx) + 1e-30)
    im.set_clim(top - args.range_db, top)
    a2.set_ylim(0, fmax)
    a2.set_ylabel("frequency (Hz)")
    a2.set_xlabel(f"time (s)   [FFT {nfft} = {1000 * nfft / sr:.0f} ms, {sr / nfft:.1f} Hz bins]")

    # average spectrum (Welch), in the chosen dB unit per bin
    if len(x) >= nfft:
        hop = nfft - noverlap
        idx = np.arange(0, len(x) - nfft + 1, hop)
        if len(idx) > 2000:
            idx = idx[np.linspace(0, len(idx) - 1, 2000).astype(int)]
        w = np.hanning(nfft)
        spec = np.zeros(nfft // 2 + 1)
        for i in idx:
            spec += np.abs(np.fft.rfft(x[i:i + nfft] * w)) ** 2
        spec /= len(idx)
    else:
        w = np.hanning(len(x))
        spec = np.abs(np.fft.rfft(x * w)) ** 2
    amp = np.sqrt(2 * spec) / np.sum(w)                 # amplitude of a sine in that bin
    fr = np.fft.rfftfreq(len(w), 1 / sr)
    a3.plot(fr, level_db(amp / np.sqrt(2), ref), lw=0.8)  # as RMS level
    a3.set_xlim(0, fmax)
    a3.set_xlabel("frequency (Hz)")
    a3.set_ylabel(f"level ({db_unit})")
    a3.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def main():
    ap = argparse.ArgumentParser(description="Plot waveform + spectrogram of .wav files (any sample format)")
    ap.add_argument("files", nargs="+", help=".wav file(s); wildcards work")
    ap.add_argument("--max", type=int, default=6, help="max number of files (default 6)")
    ap.add_argument("--fmax", type=float, default=6000, help="top of the frequency axis in Hz")
    ap.add_argument("--nfft", type=int, help="FFT size (default: about 64 ms at the file's sample rate)")
    ap.add_argument("--range-db", type=float, default=80, help="colour range of the spectrogram in dB")
    ap.add_argument("--pa", action="store_true", help="values are pascals: show dB SPL")
    ap.add_argument("--channel", type=int, help="plot only this channel (1 = first)")
    ap.add_argument("--dc", action="store_true", help="remove the DC offset before plotting")
    ap.add_argument("--info", action="store_true", help="only print the file format, no plot")
    ap.add_argument("--save", metavar="DIR", help="save PNGs into DIR instead of opening windows")
    ap.add_argument("--play", action="store_true", help="play each file (Windows, PCM files only)")
    args = ap.parse_args()

    files = sorted({p for pat in args.files for p in glob.glob(pat)})[: args.max]
    if not files:
        sys.exit("No .wav files matched.")
    shown = 0
    for p in files:
        try:
            fig = plot_one(p, args)
        except Exception as e:
            print(f"{os.path.basename(p)}: cannot read ({e})")
            continue
        if fig is None:
            continue
        if args.save:
            os.makedirs(args.save, exist_ok=True)
            out = os.path.join(args.save, os.path.splitext(os.path.basename(p))[0] + ".png")
            fig.savefig(out, dpi=110)
            plt.close(fig)
            print("   saved", out)
        else:
            shown += 1
        if args.play and sys.platform == "win32":
            import winsound
            try:
                winsound.PlaySound(p, winsound.SND_FILENAME | winsound.SND_ASYNC)
            except RuntimeError:
                print("   cannot play this format with winsound (float WAV)")
    if shown:
        plt.show()


if __name__ == "__main__":
    main()
