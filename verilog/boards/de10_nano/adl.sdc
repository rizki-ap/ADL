# adl.sdc - timing constraints for the ADL core on the DE10-Nano GHRD.
# Add this file to the Quartus project next to the GHRD's own .sdc.

# PLL output clocks (49.152 MHz for adl_0) - harmless if the GHRD already calls it
derive_pll_clocks
derive_clock_uncertainty

# PDM data is asynchronous to the FPGA clock: it passes a 2-flip-flop
# synchroniser in adl_pdm_rx.v and is sampled at the end of each half period
set_false_path -from [get_ports {ARDUINO_IO[1]}]
# The PDM clock is a registered output; the microphones only see its edges
set_false_path -to   [get_ports {ARDUINO_IO[0]}]
