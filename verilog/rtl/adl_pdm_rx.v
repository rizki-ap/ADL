// ============================================================
//  adl_pdm_rx.v
//  Two PDM MEMS microphones on one data line (one drives the line
//  while the clock is high, the other while it is low), CIC decimator
//  per microphone.
//
//  Spec: verilog/docs/adl_fpga.md section 3.1; bit-true model:
//  model/adl_model.py cic()
//
//  PDM clock   : clk / PDM_DIV (49.152 MHz / 16 = 3.072 MHz), 50 % duty
//  Sampling    : pdm_data passes a 2-FF synchroniser. Channel 0 (the mic
//                that drives the line while the clock is HIGH) is sampled
//                at the last system clock before the falling edge, channel 1
//                (LOW phase) at the last one before the rising edge, both
//                corrected for the synchroniser delay (SYNC_LAG). Sampling
//                starts after the first full clock period (the microphones'
//                first half-periods are not valid), so in every period the
//                HIGH-phase bit (ch0) is taken before the LOW-phase bit (ch1)
//                and both CIC blocks end in the same period.
//  CIC         : order CIC_N = 4, decimation CIC_R = 48 (-> 64 kHz), CIC_W =
//                24-bit two's-complement wrap-around. Integrator k adds the
//                PREVIOUS value of integrator k-1 (non-blocking chain); the
//                combs run once per output, M = 1. Bit 1 -> +1, bit 0 -> -1.
//                Full scale = +-CIC_R^CIC_N = +-5,308,416.
//  Output      : cic_valid strobe (64 kHz), cic0 / cic1 (s24) together.
// ============================================================
`timescale 1ns/1ps

module adl_pdm_rx #(
    parameter PDM_DIV  = 16,          // even, >= 8
    parameter SYNC_LAG = 2,           // synchroniser delay (system clocks)
    parameter CIC_R    = 48,
    parameter CIC_W    = 24
)(
    input  wire                     clk,
    input  wire                     rst_n,
    input  wire                     enable,      // 0: clock stopped, CIC held
    output reg                      pdm_clk,
    input  wire                     pdm_data,
    output reg                      cic_valid,
    output reg  signed [CIC_W-1:0]  cic0,
    output reg  signed [CIC_W-1:0]  cic1
);
    localparam integer HALF = PDM_DIV / 2;
    // sample points (counter value at which the synchronised bit is taken)
    localparam integer SP0 = (PDM_DIV - 1 + SYNC_LAG) % PDM_DIV;   // end of HIGH phase
    localparam integer SP1 = (HALF - 1 + SYNC_LAG) % PDM_DIV;      // end of LOW phase

    reg [7:0] cnt;
    reg [1:0] sync;
    reg       armed;           // one full clock period has passed since enable
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            cnt     <= 8'd0;
            pdm_clk <= 1'b0;
            sync    <= 2'b00;
            armed   <= 1'b0;
        end else begin
            sync <= {sync[0], pdm_data};
            if (enable && cnt == PDM_DIV - 1) armed <= 1'b1;
            if (!enable) armed <= 1'b0;
            if (enable) begin
                cnt     <= (cnt == PDM_DIV - 1) ? 8'd0 : cnt + 8'd1;
                // clock is high for counter values HALF .. PDM_DIV-1 (registered)
                pdm_clk <= ((cnt == PDM_DIV - 1) ? 8'd0 : cnt + 8'd1) >= HALF;
            end else begin
                cnt     <= 8'd0;
                pdm_clk <= 1'b0;
            end
        end
    end

    wire bit_now = sync[1];
    wire tick0   = enable && armed && (cnt == SP0);
    wire tick1   = enable && armed && (cnt == SP1);

    // ---------------- CIC, one per channel ----------------
    wire               v0, v1;
    wire [CIC_W-1:0]   o0, o1;

    adl_cic #(.R(CIC_R), .W(CIC_W)) u_cic0 (
        .clk(clk), .rst_n(rst_n), .in_valid(tick0), .in_bit(bit_now), .out_valid(v0), .out(o0));
    adl_cic #(.R(CIC_R), .W(CIC_W)) u_cic1 (
        .clk(clk), .rst_n(rst_n), .in_valid(tick1), .in_bit(bit_now), .out_valid(v1), .out(o1));

    // channel 1 finishes its block half a PDM period after channel 0:
    // publish both together when channel 1 is done
    reg [CIC_W-1:0] hold0;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            hold0     <= {CIC_W{1'b0}};
            cic_valid <= 1'b0;
            cic0      <= {CIC_W{1'b0}};
            cic1      <= {CIC_W{1'b0}};
        end else begin
            cic_valid <= 1'b0;
            if (v0) hold0 <= o0;
            if (v1) begin
                cic0      <= v0 ? o0 : hold0;
                cic1      <= o1;
                cic_valid <= 1'b1;
            end
        end
    end
endmodule


// ------------------------------------------------------------
//  adl_cic: order-4 CIC decimator for a 1-bit input, wrap-around.
// ------------------------------------------------------------
module adl_cic #(
    parameter R = 48,
    parameter W = 24
)(
    input  wire          clk,
    input  wire          rst_n,
    input  wire          in_valid,
    input  wire          in_bit,
    output reg           out_valid,
    output reg  [W-1:0]  out
);
    reg [W-1:0] i1, i2, i3, i4;
    reg [W-1:0] d1, d2, d3, d4;           // comb delays
    reg [7:0]   n;
    reg         take;
    reg [W-1:0] smp;

    wire [W-1:0] x   = in_bit ? {{(W-1){1'b0}}, 1'b1} : {W{1'b1}};    // +1 / -1
    wire [W-1:0] i4n = i4 + i3;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            i1 <= 0; i2 <= 0; i3 <= 0; i4 <= 0;
            n <= 8'd0; take <= 1'b0; smp <= 0;
        end else begin
            take <= 1'b0;
            if (in_valid) begin
                i1 <= i1 + x;
                i2 <= i2 + i1;
                i3 <= i3 + i2;
                i4 <= i4n;
                if (n == R - 1) begin
                    n    <= 8'd0;
                    smp  <= i4n;              // value after the R-th input
                    take <= 1'b1;
                end else begin
                    n <= n + 8'd1;
                end
            end
        end
    end

    // combs at the output rate
    wire [W-1:0] c1 = smp - d1;
    wire [W-1:0] c2 = c1 - d2;
    wire [W-1:0] c3 = c2 - d3;
    wire [W-1:0] c4 = c3 - d4;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            d1 <= 0; d2 <= 0; d3 <= 0; d4 <= 0;
            out <= 0; out_valid <= 1'b0;
        end else begin
            out_valid <= take;
            if (take) begin
                d1 <= smp; d2 <= c1; d3 <= c2; d4 <= c3;
                out <= c4;
            end
        end
    end
endmodule
