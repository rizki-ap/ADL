// ============================================================
//  adl_dcblock.v
//  One-pole DC blocker, ~5 Hz corner at 16 kHz, with a valid/ready
//  handshake (one output register).
//
//  Spec: verilog/docs/adl_fpga.md section 3.3; bit-true model:
//  model/adl_model.py dcblock(); float reference: da_det_features.py (dc_k = 9)
//
//    s <- s + ((x - x_prev) << F) - (s >>> K)       F = 8, K = 9
//    y  = sat16((s + 2^(F-1)) >>> F)
//  i.e. y[n] = x[n] - x[n-1] + (1 - 2^-9) y[n-1] with 8 extra fraction bits.
// ============================================================
`timescale 1ns/1ps

module adl_dcblock #(
    parameter K = 9,
    parameter F = 8
)(
    input  wire               clk,
    input  wire               rst_n,
    input  wire               in_valid,
    output wire               in_ready,
    input  wire signed [15:0] in_data,
    output reg                out_valid,
    input  wire               out_ready,
    output reg  signed [15:0] out_data
);
    reg signed [31:0] s;
    reg signed [15:0] xp;

    wire signed [31:0] d    = ($signed({{16{in_data[15]}}, in_data}) - $signed({{16{xp[15]}}, xp})) <<< F;
    wire signed [31:0] sn   = s + d - (s >>> K);
    wire signed [31:0] yr   = (sn + (32'sd1 <<< (F - 1))) >>> F;
    wire signed [15:0] ysat = (yr > 32'sd32767) ? 16'sd32767 : (yr < -32'sd32768) ? -16'sd32768 : yr[15:0];

    assign in_ready = !out_valid || out_ready;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s <= 32'sd0; xp <= 16'sd0; out_valid <= 1'b0; out_data <= 16'sd0;
        end else begin
            if (out_valid && out_ready) out_valid <= 1'b0;
            if (in_valid && in_ready) begin
                s         <= sn;
                xp        <= in_data;
                out_data  <= ysat;
                out_valid <= 1'b1;
            end
        end
    end
endmodule
