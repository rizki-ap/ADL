"""adl_const.py - constants shared by the ADL fixed-point model, the ROM generator
and the HPS program. Change a value here, then run `make roms` in verilog/sim.

All numbers follow the Python reference (python/da_det_features.py, FeatureConfig):
16 kHz, 2048-point FFT, hop 512, 40 mel bands 50-4000 Hz, whitened harmonic comb
(17-bin floor, 0..30 dB clip, 4 harmonics, f0 60-500 Hz).
"""
import math

# ---------------------------------------------------------------- live input (PDM)
CLK_HZ = 49_152_000          # system clock (PLL); PDM_DIV * PDM rate
PDM_DIV = 16                 # system clocks per PDM clock -> 3.072 MHz
CIC_N = 4                    # CIC order
CIC_R = 48                   # CIC decimation -> 64 kHz
CIC_W = 1 + int(math.ceil(CIC_N * math.log2(CIC_R)))      # 24 bits (wrap-around arithmetic)
FIR_TAPS = 48                # FIR low-pass, decimation 4 -> 16 kHz
FIR_DEC = 4
FIR_SH = 24                  # FIR output shift
FIR_PASS_HZ = 4500.0
FIR_STOP_HZ = 11500.0

# ---------------------------------------------------------------- DC blocker
DC_K = 9                     # y = x - x[-1] + (1 - 2^-9) y[-1]  (corner ~5 Hz at 16 kHz)
DC_F = 8                     # extra fraction bits of the state

# ---------------------------------------------------------------- frame / FFT
FS = 16000
NFFT = 2048
HOP = 512
NBIN = NFFT // 2 + 1         # 1025
WIN_Q = 16                   # Hann window, unsigned Q0.16 (max 65536)
XW_BITS = 15                 # windowed samples are scaled so |xw| <= 2^15 (FFT contract < 2^16)

# ---------------------------------------------------------------- log2 unit
LOG_F = 10                   # log2 in 2^-10 octave (same LUT as GSL det_log.hex)

# ---------------------------------------------------------------- spectral features
FMIN, FMAX = 50.0, 4000.0
N_MELS = 40
MEL_WQ = 16                  # mel weights Q0.16 (max 65536, 17 bits)
LOW_HZ = 1500.0
DF = FS / NFFT               # 7.8125 Hz per bin
K_BAND_LO = int(math.ceil(FMIN / DF))          # 7   (freqs >= 50)
K_BAND_HI = int(math.floor(FMAX / DF))         # 512 (freqs <= 4000)
K_LOW_HI = int(math.ceil(LOW_HZ / DF)) - 1     # 191 (freqs < 1500)
N_BAND = K_BAND_HI - K_BAND_LO + 1             # 506

# whitened harmonic comb
F0_MIN, F0_MAX = 60.0, 500.0
K0_LO = int(math.ceil(F0_MIN / DF))            # 8
K0_HI = int(F0_MAX / DF)                       # 64
N_HARM = 4
FLOOR_BINS = 17                                # moving mean over +-8 bins
FLOOR_HALF = FLOOR_BINS // 2
CLIP_DB = 30.0
DB_PER_L = 10.0 * math.log10(2.0) / (1 << LOG_F)            # dB per log2 LSB
CLIP_L = int(round(CLIP_DB / (10.0 * math.log10(2.0)) * (1 << LOG_F)))   # 10205
W_LO = K0_LO - 1                               # first bin whose whitened value is needed (7)
W_HI = N_HARM * K0_HI + 1                      # last whitened bin (257); the 3-bin max runs over W_LO+1..W_HI-1

# ---------------------------------------------------------------- frame record (32-bit words)
REC_WORDS = 64
REC_SLOTS = 128
R_FRAME = 0          # frame number
R_INFO = 1           # {fft_err, 10'b0, r[4:0] (input shift), 11'b0, bfp[4:0]}
R_E = 2              # E = bfp + r
R_MEL = 3            # 40 x log2(sum w*P) raw, Q.10
R_HSUM = 43          # comb maximum, units of 17 * 4 * 2^-10 octave
R_F0 = 44            # f0 bin (argmax)
R_LALL = 45          # log2(sum P, all bins)
R_LBAND = 46         # log2(sum P, band 50-4000 Hz)
R_LLOW = 47          # log2(sum P, 50-1500 Hz)
R_LKBAND = 48        # log2(sum k*P, band)
R_SLBAND = 49        # sum of log2 P over the band (raw L units)
R_SAMPLE = 50        # sample index of the first sample of the frame
R_CHECK = 63         # frame number again (torn-read check)

MAGIC = 0x41444C31   # "ADL1"
VERSION = 0x20261212
