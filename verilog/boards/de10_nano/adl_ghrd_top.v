// ============================================================
//  adl_ghrd_top.v - what to add to Terasic's DE10-Nano GHRD top level
//  (DE10_NANO_SoC_GHRD.v) for the ADL core. Not a complete top level:
//  copy the marked lines into the GHRD file (readme.md, step 4).
//
//  Microphone header (Arduino connector, 3.3 V):
//    ARDUINO_IO[0]  PIN_AG13  PDM clock to both microphones
//    ARDUINO_IO[1]  PIN_AF13  PDM data from both microphones
//    3.3 V and GND from the same connector
//  Mic 0 (SELECT/LR pin set so it drives data while the clock is HIGH)
//  Mic 1 (SELECT/LR pin set for the LOW phase) - see the microphone's
//  datasheet for which level of its select pin gives which phase.
// ============================================================

// ---- 1. new wire, next to the other wires of the GHRD top level
    wire        adl_pdm_clk;

// ---- 2. two lines in the soc_system instance (u0), next to the other ports
//         (the names come from exporting the adl_0 "pdm" conduit as "adl_pdm")
        .adl_pdm_clk                           (adl_pdm_clk),
        .adl_pdm_data                          (ARDUINO_IO[1]),

// ---- 3. pins, after the soc_system instance
    assign ARDUINO_IO[0]  = adl_pdm_clk;
    assign ARDUINO_IO[1]  = 1'bz;            // input from the microphones
    // ARDUINO_IO[15:2] stay as in the GHRD (unused: leave them 1'bz)
