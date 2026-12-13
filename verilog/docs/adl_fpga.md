# ADL FPGA design: front end and feature engine for the DE10-Nano

**Version:** 12 December 2026  
**Status:**

- **Simulation:** every block is bit-exact against the Python model (Icarus Verilog 12), on real recordings and on edge cases.
- **HPS program:** matches the Python detector to 5 × 10⁻⁷ in p(drone).
- **Not yet done:** a Quartus build and a run on the board.

## 1. Partition

The heavy, per-sample and per-bin work runs in the FPGA fabric. The light, per-window work runs on the ARM, the same split as GSL.

```
 PDM mics ──► adl_pdm_rx ──► adl_fir_dec ──► mic select ─┐
 (2 on 1 line)  CIC4 /48        48 taps /4                 ├─► adl_dcblock ──► adl_feat ──► record RAM ──► HPS (adl_hps.c)
 HPS replay ──► REPLAY FIFO ───────────────────────────────┘     ~5 Hz          FFT 2048      128 × 64 words   window summary
                                                                                 features                        random forest
                                                                                                                 drone type
```

| Where | What | Rate |
|---|---|---|
| Fabric | PDM → 16 kHz, DC blocker, framing, Hann window, 2048-point FFT, power, log2, 40 mel bands, whitened harmonic comb, spectral sums | every sample and every 32 ms frame |
| ARM (`adl_hps.c`) | Record → 59 frame features → 116 window features (mean, std, p90, median) → random forest (64 trees) → detection and segments, drone type | every 0.5 s |

The forest stays on the ARM because it costs only about 640 node visits per 0.5 s. In the fabric it would need the window statistics too (std, percentile, median, sorting). That can be added later; the record already carries everything needed.

## 2. Reference and fixed point

The Python reference is `python/da_det_features.py`. Since this version it includes the same DC blocker as the FPGA (`dc_k = 9`). The bit-true model is `model/adl_model.py`.

| Quantity | Format |
|---|---|
| Samples | s16 at 16 kHz |
| Window | Hann (`np.hanning(2048)`), unsigned Q0.16, 0..65536 |
| Windowed sample | p = x · w (s34); per frame r = max(0, bitlen(max\|p\|) − 15); xw = (p + 2^(r−1)) >>> r, so \|xw\| ≤ 2^15 (FFT contract < 2^16) |
| FFT | GSL `fft_2048`: s18 Q1.17, block floating point; true X = out · 2^bfp |
| Power | P = re² + im², unsigned, < 2^36 |
| log2 | L(v) = msb · 1024 + LUT[next 10 bits], L(0) = 0 (GSL `det_log.hex`, 2^−10 octave) |
| Exponent | E = bfp + r. Float power (x/32768 input) = P · 2^(2E − 62) |

**Error budget, measured.** The test set was 9,249 one-second windows: the DADS dev set plus 55 Salford files, up to 60 s each. Each window was summarised from model features and from float features, and both were run through the same forest. Decisions agreed for 99.96 % of windows, and p(drone) differed by 0.0015 on average (0.025 at the 99th percentile).

Frame-level differences are small:

- relative mel: up to 0.3
- MFCC: 0.02 on average (in log units)
- harmonicity: 0.015 dB on average
- level: 0.01 dB on average
- f0: 1.8 Hz on average (rare argmax flips on near-ties)

## 3. Live input

### 3.1 `adl_pdm_rx.v`: PDM receiver and CIC

- **Clocks:** system clock 49.152 MHz with `PDM_DIV` = 16, giving a 3.072 MHz PDM clock with 50 % duty.
- **Sampling:**
  - `pdm_data` passes a 2-flip-flop synchroniser.
  - Channel 0 (the microphone that drives the line while the clock is high) is sampled at the last clock before the falling edge; channel 1 at the last clock before the rising edge.
  - Sampling starts after the first full clock period.
- **CIC:**
  - Order 4, decimation 48, so the output is 64 kHz.
  - 24-bit wrap-around arithmetic, with full scale ±48⁴ = ±5,308,416.
  - Integrator k adds the previous value of integrator k−1.
  - Bit 1 maps to +1 and bit 0 to −1.

### 3.2 `adl_fir_dec.v`: FIR and ÷4

- **Filter:** 48 taps (remez), passband 0–4.5 kHz, stopband ≥ 11.5 kHz.
- **Output:** 16 kHz, y = sat16(Σ h·c >>> 24). The coefficients include the gain that maps PDM full scale to 0 dBFS.
- **Hardware:** one multiplier, both channels, 100 clocks per output.

Measured with the model (sigma-delta stimulus at 0.5 FS):

- **Gain:** 0.00 dB at 200 Hz and 1 kHz, −0.17 dB at 3.5 kHz.
- **Droop:** the CIC alone is −0.22 dB at 4 kHz.
- **Stopband:** the FIR alone reaches −95.6 dB.
- **SNR:** 84 dB for a 1 kHz tone.

### 3.3 `adl_dcblock.v`: DC blocker

s ← s + ((x − x₋₁) << 8) − (s >>> 9); y = sat16((s + 128) >>> 8), which equals y = x − x₋₁ + (1 − 2⁻⁹)·y₋₁ (about 5 Hz).

It removes the microphone offset and infrasound before the level feature. The same filter is in `da_det_features.py`, so training and hardware match.

## 4. Feature engine `adl_feat.v`

**Framing:** the first frame comes after 2048 samples, then one every 512, as `da_det_features.py`. `in_ready` falls only when a new frame is due while the previous one is still running, which happens only in replay faster than real time.

**Steps per frame** (one state machine; 29,893 clocks measured = 0.61 ms at 49.152 MHz, 1.9 % of the 32 ms hop):

| State | Work | Clocks |
|---|---|---|
| CLR | Clear the 42 mel accumulators | 64 |
| MAX | p = x·w for 2048 samples, max \|p\| | 2,051 |
| LOAD | Scale, round, write to the FFT buffer in bit-reversed order | 2,051 |
| FFT | GSL `fft_2048` | 11,321 |
| SPEC | Per bin 0..1024 (8 clocks): P, L, mel accumulation (each bin feeds ≤ 2 adjacent bands, `adl_mel.hex`), power sums, L RAM | 8,200 |
| WCALC | For bins 7..257: W17 = clip(17·L − Σ₋₈..₈ L, 0, 17·10205), where 10205 = 30 dB | ~5,000 |
| COMB | For k0 = 8..64: Σ over h = 1..4 of max(W17[h·k0−1 .. h·k0+1]); keep the maximum and the first argmax | ~900 |
| POST + REC | log2 of 40 mel sums and 4 power sums; write the record, `R_CHECK` last | ~330 |

**Record**: 64 × 32-bit words in slot `frame mod 128`.

| Word | Content |
|---|---|
| 0 | Frame number |
| 1 | {fft_err, 0, r[4:0] at bits 20:16, 0, bfp[4:0]} |
| 2 | E = bfp + r |
| 3–42 | log2(Σ w·P) for the 40 mel bands; weights Q0.16 |
| 43 | Comb maximum, in units of 17 · 4 · 2⁻¹⁰ octave |
| 44 | f0 bin (× 7.8125 Hz) |
| 45–48 | log2 of ΣP over all bins, the band (bins 7–512), the low band (7–191) and Σ k·P over the band |
| 49 | Σ L over the band (raw) |
| 50 | Sample index of the frame's first sample |
| 63 | Frame number again (torn-read check) |

**From a record to `da_det_features.py` units** (`records_to_frames()` in the model, `record_to_frame()` in C), with q = 1/1024:

- lm[b] = ln2 · (rec[3+b]·q − 16 + 2E − 62); mel_rel = lm − mean(lm); MFCC = DCT-II(lm)
- harmonicity_dB = rec[43] · q · 10·log10(2) / 68
- f0 = rec[44] · 7.8125 Hz
- flatness = 2^(rec[49]·q/506 − rec[46]·q + log2 506)
- centroid = 7.8125 · 2^((rec[48] − rec[46])·q)
- low-band ratio = 2^((rec[47] − rec[46])·q)
- level = 10·log10(2) · (rec[45]·q + 2E − 62) − 10·log10(2048 · Σw²)

## 5. Processor interface `adl_mm.v`

- **Bus:** Avalon-MM slave, 32 bits, word addresses, 64 KB span, pipelined reads (latency 2, `readdatavalid`), no wait states.
- **Address:** on the DE10-Nano it sits on the lightweight HPS-to-FPGA bridge at 0x0004_0000, which the ARM sees as 0xFF24_0000.

| Byte offset | Register | Access | Content |
|---|---|---|---|
| 0x0000 | ID | R | 0x41444C31 "ADL1" |
| 0x0004 | VERSION | R | 0x20261212 |
| 0x0008 | CTRL | RW | [0] run, [1] source (0 live, 1 replay), [3:2] mic (0, 1, 2 = average), [4] soft reset (self-clearing) |
| 0x000C | STATUS | R | [0] busy, [1] fft_err, [2] live drop, [3] replay overflow, [31:16] free replay FIFO words |
| 0x0010 | FRAME_CNT | R | Records completed |
| 0x0014 | SAMPLE_CNT | R | Samples accepted |
| 0x0018 | DROP_CNT | R | Live samples lost |
| 0x001C | REPLAY | W | {sample1, sample0}; FIFO of 512 words |
| 0x0020 | LIVE | R | {ch1, ch0}, the last decimated live samples |
| 0x8000–0xFFFF | RECORDS | R | 128 slots × 64 words |

**Reading records:** the HPS reads a record after `FRAME_CNT` has moved past it, and checks that word 0 and word 63 both equal the frame number. At 31 records per second, the 128 slots give 4 s of margin.

## 6. Verification

| Test (`verilog/sim`, `make …`) | What | Result |
|---|---|---|
| `feat` t1 | DADS drone (shard 17), 1.2 s, 34 frames | 0 differing words |
| `feat` t2 | DADS no-drone, 2 s, 59 frames | 0 |
| `feat` t3 | Salford M3 flyover, 2 s, 59 frames | 0 |
| `feat` t4 | Silence, ±1 LSB tone, full-scale square, clipped tone with noise, a −32768 sample | 0 |
| `replay` | The same through the Avalon bus with FIFO flow control | 0 |
| `live` | Two PDM microphones (sigma-delta streams of a Salford drone and DADS noise), 0.24 s, mic = average | Decimated samples: 0 of 7,644 differ; records: 0 |
| `hps` | `adl_hps --sim` vs Python summarise + forest, 266 windows | max \|Δp\| 5 × 10⁻⁷, 100 % agreement |
| Model vs float | 9,249 windows, DADS dev + Salford | 99.96 % decision agreement |

Two bugs were found and fixed in simulation:

- the first channel-0 PDM bit was taken before the first high phase;
- channel 0's CIC block ended after channel 1's, which shifted channel 0 by one output sample.

## 7. Resources and timing

**Resources:** yosys 0.33 `synth_intel_alm -family cyclonev`, which is indicative only (ABC aborted on one sub-netlist). Quartus numbers will differ.

| Resource | adl_mm | DE10-Nano (5CSEBA6U23I7) | Share |
|---|---|---|---|
| LUTs (ALUT2–6) + carry | 2,855 + 2,419 | 41,910 ALMs | about 7 % |
| Flip-flops | 2,688 | about 167,000 (4 per ALM) | 2 % |
| M10K | 74 | 553 | 13 % |
| Multipliers | 7 × 18×18, 2 × 27×27, 2 × 9×9 | 112 DSP blocks | about 6 % |

**Timing:** 49.152 MHz is far below the 80 MHz the GSL FFT closed at on this part. The longest new paths are the 64-bit priority encoder with the barrel shifter for log2, and the 36×17 mel multiply-add. Register them if Quartus reports negative slack.

## 8. Reused GSL modules (copied unchanged from `D:\GitHub\GSL\verilog`, 12 Dec 2026)

| File | Use |
|---|---|
| `fft_2048.v`, `fft_bfly.v`, `fft_twiddle_rom.v` | 2048-point FFT with block floating point |
| `fft_buf_bank.v`, `fft_sdp_ram.v` | FFT buffer (1 buffer) and simple dual-port RAM (also used for the ring, L, W and mel RAMs) |
| `fft_tw2048_re.hex`, `fft_tw2048_im.hex`, `det_log.hex` | Twiddles and the log2 LUT |
| `model/fft_model.py`, `model/gen_fft_twiddle.py` | Bit-true FFT model (the ADL model vectorises it and is checked against it) |

## 9. Limits and next steps

1. **Untested on hardware:** not built in Quartus and not run on the board. The first steps are `boards/de10_nano/readme.md` and the bring-up checks.
2. **One detection channel:** both microphones are decimated, but the feature engine uses one input (ch0, ch1 or their average). Direction finding (GCC-PHAT / SRP-PHAT with the GSL `xc_engine`) needs more microphones and a multichannel capture ring. **Target layout:** the miniDSP UMA-8 geometry (`device/mics/uma8.json`: centre mic + six on a 43 mm circle, 7 PDM channels = 4 PDM data lines with two mics each). The detector channel is the centre mic; `python/da_det_array.py` is the reference for the direction finder (band 500–3900 Hz, max delay 251 µs = 4 samples at 16 kHz, so the hardware needs sub-sample interpolation).
3. **No audio capture to the HPS:** a capture ring would let the board record its own dataset (background noise and drones) with the deployed microphones. That is the data that would measure real false alarms.
4. **Forest on the ARM:** moving the window statistics and the forest into the fabric is possible (about 120 KB of node tables) but brings no speed benefit at 2 windows per second.
