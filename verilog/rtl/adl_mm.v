// ============================================================
//  adl_mm.v - ADL front end with its processor interface
//
//  Avalon-MM slave (32-bit, word address, 64 KB window, pipelined reads
//  with readdatavalid, latency 2, no waitrequest) for the HPS lightweight
//  bridge. Spec: verilog/docs/adl_fpga.md section 5.
//
//  Word address  Byte offset  Name        Access
//  0x0000        0x0000       ID          R   "ADL1" = 0x41444C31
//  0x0001        0x0004       VERSION     R
//  0x0002        0x0008       CTRL        RW  [0] run  [1] src (0 live PDM, 1 replay)
//                                             [3:2] mic (0 ch0, 1 ch1, 2 average)
//                                             [4] soft reset (write 1, self-clearing)
//  0x0003        0x000C       STATUS      R   [0] busy [1] fft_err [2] drop [3] replay overflow
//                                             [31:16] replay FIFO free words
//  0x0004        0x0010       FRAME_CNT   R   records completed (slot = FRAME_CNT mod 128)
//  0x0005        0x0014       SAMPLE_CNT  R   samples accepted by the feature engine
//  0x0006        0x0018       DROP_CNT    R   live samples lost (engine not ready)
//  0x0007        0x001C       REPLAY      W   {sample1, sample0}, s16 each, sample0 first
//  0x0008        0x0020       LIVE        R   {ch1, ch0} last decimated live samples
//  0x2000-0x3FFF 0x8000-      RECORDS     R   128 slots x 64 words (adl_cfg.vh R_*)
//
//  Live path : adl_pdm_rx (CIC) -> adl_fir_dec -> mic select -> adl_dcblock -> adl_feat
//  Replay    : REPLAY FIFO (512 words = 1024 samples) -> adl_dcblock -> adl_feat
// ============================================================
`timescale 1ns/1ps

module adl_mm #(
    parameter PDM_DIV    = 16,
    parameter HANN_INIT  = "adl_hann.hex",
    parameter MEL_INIT   = "adl_mel.hex",
    parameter LOG_INIT   = "det_log.hex",
    parameter FIR_INIT   = "adl_fir.hex",
    parameter TW_INIT_RE = "fft_tw2048_re.hex",
    parameter TW_INIT_IM = "fft_tw2048_im.hex"
)(
    input  wire          clk,
    input  wire          rst_n,
    // Avalon-MM slave
    input  wire [13:0]   avs_address,
    input  wire          avs_read,
    input  wire          avs_write,
    input  wire [31:0]   avs_writedata,
    output reg  [31:0]   avs_readdata,
    output reg           avs_readdatavalid,
    // PDM microphones (conduit)
    output wire          pdm_clk,
    input  wire          pdm_data
);
`include "adl_cfg.vh"

    // ---------------------------------------------------------------- control
    reg        c_run, c_src;
    reg [1:0]  c_mic;
    reg [3:0]  srst_cnt;
    reg        core_rst_n;
    wire       clr = (srst_cnt != 4'd0);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) core_rst_n <= 1'b0;
        else        core_rst_n <= !clr;
    end
    wire crst_n = rst_n & core_rst_n;

    // ---------------------------------------------------------------- live path
    wire               cic_v;
    wire signed [23:0] cic0, cic1;
    wire               fir_v;
    wire signed [15:0] fir0, fir1;
    wire               live_en = c_run && !c_src;

    adl_pdm_rx #(.PDM_DIV(PDM_DIV), .CIC_R(ADL_CIC_R), .CIC_W(ADL_CIC_W)) u_pdm (
        .clk(clk), .rst_n(crst_n), .enable(live_en),
        .pdm_clk(pdm_clk), .pdm_data(pdm_data),
        .cic_valid(cic_v), .cic0(cic0), .cic1(cic1));

    adl_fir_dec #(.TAPS(ADL_FIR_TAPS), .DEC(ADL_FIR_DEC), .SH(ADL_FIR_SH), .IW(ADL_CIC_W),
                  .FIR_INIT(FIR_INIT)) u_fir (
        .clk(clk), .rst_n(crst_n), .in_valid(cic_v), .in0(cic0), .in1(cic1),
        .out_valid(fir_v), .out0(fir0), .out1(fir1));

    wire signed [16:0] mic_sum = {fir0[15], fir0} + {fir1[15], fir1};
    wire signed [15:0] mic_x   = (c_mic == 2'd0) ? fir0 : (c_mic == 2'd1) ? fir1 : mic_sum[16:1];
    reg  [31:0] live_last;
    always @(posedge clk or negedge crst_n) begin
        if (!crst_n) live_last <= 32'd0;
        else if (fir_v) live_last <= {fir1, fir0};
    end

    // ---------------------------------------------------------------- replay FIFO
    reg  [31:0] fifo [0:511];
    reg  [9:0]  f_wp, f_rp;                 // one extra bit for full/empty
    wire [9:0]  f_level = f_wp - f_rp;
    wire        f_empty = (f_level == 10'd0);
    wire        f_full  = (f_level == 10'd512);
    reg  [31:0] f_q;
    reg         f_qv;                       // f_q holds a word
    reg         f_half;                     // next sample is the upper half
    reg         ovf;

    wire        wr_replay = avs_write && (avs_address == 14'h0007);

    // ---------------------------------------------------------------- source mux -> DC blocker
    wire        dc_ready;
    wire        rp_valid = c_run && c_src && f_qv;
    wire [15:0] rp_data  = f_half ? f_q[31:16] : f_q[15:0];
    wire        src_valid = c_src ? rp_valid : (live_en && fir_v);
    wire [15:0] src_data  = c_src ? rp_data  : mic_x;
    wire        rp_take   = rp_valid && dc_ready;
    reg  [31:0] drop_cnt;
    reg         drop;

    reg         f_rd_pend;                  // RAM read in flight
    always @(posedge clk or negedge crst_n) begin
        if (!crst_n) begin
            f_wp <= 10'd0; f_rp <= 10'd0; f_qv <= 1'b0; f_half <= 1'b0; f_q <= 32'd0;
            ovf <= 1'b0; f_rd_pend <= 1'b0; drop_cnt <= 32'd0; drop <= 1'b0;
        end else begin
            // push (the RAM write itself is in the block below)
            if (wr_replay) begin
                if (!f_full) f_wp <= f_wp + 10'd1;
                else         ovf <= 1'b1;
            end
            // consume halves
            if (rp_take) begin
                if (f_half) begin f_half <= 1'b0; f_qv <= 1'b0; end
                else f_half <= 1'b1;
            end
            // refill the output word
            f_rd_pend <= 1'b0;
            if (f_rd_pend) begin
                f_q  <= fifo_rd;
                f_qv <= 1'b1;
            end else if ((!f_qv || (rp_take && f_half)) && !f_empty && !f_rd_pend) begin
                f_rp <= f_rp + 10'd1;
                f_rd_pend <= 1'b1;
            end
            // live drops
            if (!c_src && live_en && fir_v && !dc_ready) begin
                drop_cnt <= drop_cnt + 32'd1;
                drop <= 1'b1;
            end
        end
    end
    reg [31:0] fifo_rd;
    always @(posedge clk) begin
        if (wr_replay && !f_full) fifo[f_wp[8:0]] <= avs_writedata;
        fifo_rd <= fifo[f_rp[8:0]];
    end

    wire        fe_valid, fe_ready;
    wire [15:0] fe_data;
    adl_dcblock #(.K(ADL_DC_K), .F(ADL_DC_F)) u_dc (
        .clk(clk), .rst_n(crst_n), .in_valid(src_valid), .in_ready(dc_ready), .in_data(src_data),
        .out_valid(fe_valid), .out_ready(fe_ready), .out_data(fe_data));

    // ---------------------------------------------------------------- feature engine + records
    wire        rec_we;
    wire [12:0] rec_addr;
    wire [31:0] rec_wdata;
    wire [31:0] frame_cnt, sample_cnt;
    wire        fbusy, ferr;

    adl_feat #(.HANN_INIT(HANN_INIT), .MEL_INIT(MEL_INIT), .LOG_INIT(LOG_INIT),
               .TW_INIT_RE(TW_INIT_RE), .TW_INIT_IM(TW_INIT_IM)) u_feat (
        .clk(clk), .rst_n(crst_n), .in_valid(fe_valid), .in_ready(fe_ready), .in_data(fe_data),
        .rec_we(rec_we), .rec_addr(rec_addr), .rec_wdata(rec_wdata),
        .frame_cnt(frame_cnt), .sample_cnt(sample_cnt), .busy(fbusy), .fft_err_sticky(ferr));

    (* ramstyle = "M10K, no_rw_check" *) reg [31:0] recram [0:8191];
    reg [31:0] rec_q;
    always @(posedge clk) begin
        if (rec_we) recram[rec_addr] <= rec_wdata;
        rec_q <= recram[avs_address[12:0]];
    end

    // ---------------------------------------------------------------- registers
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            c_run <= 1'b0; c_src <= 1'b0; c_mic <= 2'd0; srst_cnt <= 4'd0;
        end else begin
            if (srst_cnt != 4'd0) srst_cnt <= srst_cnt - 4'd1;
            if (avs_write && avs_address == 14'h0002) begin
                c_run <= avs_writedata[0];
                c_src <= avs_writedata[1];
                c_mic <= avs_writedata[3:2];
                if (avs_writedata[4]) srst_cnt <= 4'd8;
            end
        end
    end

    // read pipeline: cycle 1 register address (RAM read), cycle 2 mux
    reg        rd1;
    reg [13:0] ra1;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rd1 <= 1'b0; ra1 <= 14'd0; avs_readdata <= 32'd0; avs_readdatavalid <= 1'b0;
        end else begin
            rd1 <= avs_read;
            ra1 <= avs_address;
            avs_readdatavalid <= rd1;
            if (rd1) begin
                if (ra1[13]) avs_readdata <= rec_q;
                else case (ra1[3:0])
                    4'h0: avs_readdata <= ADL_MAGIC;
                    4'h1: avs_readdata <= ADL_VERSION;
                    4'h2: avs_readdata <= {28'd0, c_mic, c_src, c_run};
                    4'h3: avs_readdata <= {6'd0, (10'd512 - f_level), 12'd0, ovf, drop, ferr, fbusy};
                    4'h4: avs_readdata <= frame_cnt;
                    4'h5: avs_readdata <= sample_cnt;
                    4'h6: avs_readdata <= drop_cnt;
                    4'h8: avs_readdata <= live_last;
                    default: avs_readdata <= 32'd0;
                endcase
            end
        end
    end
endmodule
