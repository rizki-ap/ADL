# Analysis behind paper-1.md and paper-2.md (24 Dec 2026)

Run with the generator modules (`python/da_gen_*.py`, `gen_lib/`) and `da_det_narrowband.py` in the same folder. Input paths at the top of the scripts point to the session where they were run; change them to `python/gen_fig/`.

| Script | Result | Used in |
|---|---|---|
| `abl.py`, `abl2.py` | simulated flyovers: ablation variants, in-plane 0 and 1, 8 seeds (`sims/`) | paper 2 |
| `run_ev.py` → `ablation.json` | ablation table, repeatability of real flights | paper 2, IV D |
| `ens.py` → `ens.json` | held-out fits, in-plane vs level offset, fit per seed | paper 2, IV A–C |
| `tint2.py` → `tint.json` | tracker gain vs integration time (run the hover simulations in `tint.py` first: they write `sims/hov_*`) | paper 1, 4.2 |
| `figs.py` | all figures | both |

`ev.py`, `ana_salf.py`, `ana_wsu_h.py`: helpers copied from the comparison scripts.
