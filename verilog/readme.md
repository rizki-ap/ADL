# verilog: FPGA implementation of the ADL drone detector (DE10-Nano)

This is the FPGA version of the Python detector in `python/`. The work is split between the fabric and the ARM, which also runs the detection program:

- **Fabric:** reads two PDM MEMS microphones (or replayed audio from the ARM), decimates to 16 kHz, and computes the frame features of `python/da_det_features.py` (log-mel, the whitened harmonic comb, spectral sums) with the 2048-point FFT from GSL.
- **ARM:** summarises 1 s windows and runs the random forest trained by `python/da_det_train.py`.

- **Status:**
  - Every block is bit-exact against its Python model in simulation, on real DADS and Salford recordings and on edge cases.
  - The ARM program agrees with Python to 5 × 10⁻⁷ in p(drone).
  - Not yet built in Quartus or run on the board.
- **Specification and results:** `docs/adl_fpga.md`. **Board steps:** `boards/de10_nano/readme.md`.

## Folders

| Folder | Contents |
|---|---|
| `rtl/` | Synthesizable Verilog-2001, plus `adl_cfg.vh` (generated) |
| `rom/` | Coefficient ROMs for `$readmemh` (generated, kept in the repo) |
| `model/` | Constants, bit-true model, ROM generator, forest export |
| `sim/` | Testbenches, vector and check scripts, the `Makefile` |
| `syn/` | Platform Designer component `adl_mm_hw.tcl` |
| `boards/de10_nano/` | GHRD integration, constraints, ARM program (`software/`) |
| `docs/` | Design specification and verification results |

## Modules

| File | Function |
|---|---|
| `adl_mm.v` | Top: Avalon-MM registers, replay FIFO, source and microphone select, record RAM (128 × 64 words) |
| `adl_pdm_rx.v` | PDM clock (3.072 MHz), two microphones on one data line, order-4 CIC ÷48 per channel |
| `adl_fir_dec.v` | 48-tap FIR, ÷4 to 16 kHz, both channels, one multiplier |
| `adl_dcblock.v` | One-pole DC blocker (~5 Hz), the same as in `da_det_features.py` |
| `adl_feat.v` | Framing (2048 / 512), Hann, FFT, power, log2, 40 mel bands, harmonic comb, sums → record |
| `fft_2048.v`, `fft_bfly.v`, `fft_twiddle_rom.v`, `fft_buf_bank.v`, `fft_sdp_ram.v` | From GSL, unchanged |

| Model file | Purpose |
|---|---|
| `adl_const.py` | Every constant: change it here, then run `make roms` |
| `adl_model.py` | Bit-true model of every block, plus `records_to_frames()` (record → `da_det_features.py` units) |
| `gen_adl_rom.py` | Hann, mel, FIR and log ROMs; `adl_cfg.vh`; `software/adl_regs.h` |
| `export_forest.py` | `models/*.joblib` → `software/adl_forest.h` |
| `fft_model.py`, `gen_fft_twiddle.py` | From GSL |

## Quick start (WSL or Linux: Icarus Verilog 12, Python 3 with numpy, scipy, numba, scikit-learn)

```bash
cd verilog/sim
make roms                  # ROMs, adl_cfg.vh, adl_regs.h
make feat replay           # feature engine and bus: bit-exact vs model (~2 min)
make live                  # PDM microphones -> records: bit-exact (~2 min)
make hps                   # ARM program vs Python (needs models/ from da_det_train.py)
```

The tests read recordings from `dataset/DADS/dev` and `dataset/salford/wav`.

**Retrain first.** `da_det_features.py` now applies the FPGA's DC blocker, so models trained before this change do not match. Run `python python\da_det_train.py` and `python python\da_det_train_classifier.py` before `make hps` or `export_forest.py`. `export_forest.py` refuses an old model.
