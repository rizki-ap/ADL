// ============================================================
//  adl_feat.v
//  ADL frame-feature engine: framing, Hann window, 2048-point FFT
//  (GSL fft_2048), power spectrum, log2, 40-band mel filterbank,
//  whitened harmonic comb (blade-pass frequency), spectral sums.
//  Writes one 64-word record per frame (every 512 samples).
//
//  Spec: verilog/docs/adl_fpga.md section 4; bit-true model:
//  model/adl_model.py feat_records(); constants: rtl/adl_cfg.vh
//
//  Input   : s16 samples at 16 kHz (after adl_dcblock), valid/ready.
//            in_ready drops only if a frame is due while the previous one
//            is still being processed (replay faster than real time).
//  Frames  : first after 2048 samples, then every 512 (as da_det_features.py).
//  Budget  : ~31,000 clocks per frame; at 49.152 MHz a hop (32 ms) has
//            1.57 M clocks, so the engine is idle 98 % of the time.
//
//  Processing of one frame (state machine, one step at a time):
//   CLR   clear the 42 mel accumulators
//   MAX   p[n] = x[n] * hann[n]; track max |p|
//   SHIFT r = max(0, bitlen(max|p|) - 15)
//   LOAD  xw[n] = (p[n] + 2^(r-1)) >>> r  -> FFT buffer at bitrev(n)
//   FFT   fft_2048 in place, BFP exponent bfp
//   SPEC  per bin k = 0..1024: P = re^2 + im^2; L = log2q(P);
//         sums (all, band, low, k*P, sum L); mel accumulators; L RAM (k <= 265)
//   WCALC whitened spectrum W17[k] = clip(17 L[k] - sum_{-8..8} L, 0, 17*CLIP)
//         for k = 7..257
//   COMB  c(k0) = sum_{h=1..4} max(W17[h k0 - 1 .. h k0 + 1]), k0 = 8..64;
//         Hsum = max c, f0 bin = first argmax
//   POST  log2q of the 40 mel sums and 4 power sums -> record
//   REC   remaining record words, R_CHECK last, then frame_cnt++
// ============================================================
`timescale 1ns/1ps

module adl_feat #(
    parameter HANN_INIT  = "adl_hann.hex",
    parameter MEL_INIT   = "adl_mel.hex",
    parameter LOG_INIT   = "det_log.hex",
    parameter TW_INIT_RE = "fft_tw2048_re.hex",
    parameter TW_INIT_IM = "fft_tw2048_im.hex"
)(
    input  wire               clk,
    input  wire               rst_n,
    // sample input
    input  wire               in_valid,
    output wire               in_ready,
    input  wire signed [15:0] in_data,
    // record output (to the record RAM)
    output reg                rec_we,
    output reg  [12:0]        rec_addr,          // {slot[6:0], word[5:0]}
    output reg  [31:0]        rec_wdata,
    // status
    output reg  [31:0]        frame_cnt,         // completed records
    output reg  [31:0]        sample_cnt,        // accepted samples
    output wire               busy,
    output reg                fft_err_sticky
);
`include "adl_cfg.vh"

    // ================================================================ states
    localparam [3:0] S_IDLE = 4'd0,  S_CLR  = 4'd1,  S_MAX  = 4'd2,  S_SHIFT = 4'd3,
                     S_LOAD = 4'd4,  S_FFT  = 4'd5,  S_FFTW = 4'd6,  S_SPEC  = 4'd7,
                     S_WCALC= 4'd8,  S_COMB = 4'd9,  S_POST = 4'd10, S_REC   = 4'd11;
    reg [3:0] st;
    assign busy = (st != S_IDLE);

    // ================================================================ helpers
    function [5:0] msb64;                      // index of the highest set bit (0 for 0)
        input [63:0] v;
        integer i;
        begin
            msb64 = 6'd0;
            for (i = 0; i < 64; i = i + 1)
                if (v[i]) msb64 = i[5:0];
        end
    endfunction

    function [9:0] mant64;                     // next 10 bits below the msb
        input [63:0] v;
        input [5:0]  p;
        reg   [63:0] t;
        begin
            if (p < 6'd10) t = v << (6'd10 - p);
            else           t = v >> (p - 6'd10);
            mant64 = t[9:0];
        end
    endfunction

    function [10:0] bitrev11;
        input [10:0] v;
        integer i;
        begin
            for (i = 0; i < 11; i = i + 1) bitrev11[i] = v[10 - i];
        end
    endfunction

    // ================================================================ ROMs
    (* romstyle = "M10K" *) reg [16:0] hann_rom [0:2047];
    (* romstyle = "M10K" *) reg [40:0] mel_rom  [0:2047];
    (* romstyle = "M10K" *) reg [9:0]  log_rom  [0:1023];
    integer ii;
    initial begin
        $readmemh(HANN_INIT, hann_rom);
        for (ii = 1025; ii < 2048; ii = ii + 1) mel_rom[ii] = 41'd0;
        $readmemh(MEL_INIT, mel_rom, 0, 1024);
        $readmemh(LOG_INIT, log_rom);
    end
    reg [10:0] hann_a;   reg [16:0] hann_q;
    reg [10:0] mel_a;    reg [40:0] mel_q;
    reg [9:0]  log_a;    reg [9:0]  log_q;
    always @(posedge clk) begin
        hann_q <= hann_rom[hann_a];
        mel_q  <= mel_rom[mel_a];
        log_q  <= log_rom[log_a];
    end

    // ================================================================ RAMs
    // sample ring 4096 x 16
    reg         ring_we;   reg [11:0] ring_wa;  reg [15:0] ring_wd;
    reg  [11:0] ring_ra;   wire [15:0] ring_rd;
    fft_sdp_ram #(.DW(16), .AW(12)) u_ring (
        .clk(clk), .we(ring_we), .waddr(ring_wa), .wdata(ring_wd), .raddr(ring_ra), .rdata(ring_rd));

    // L (log power) for bins 0..511 (0..265 used)
    reg         lr_we;     reg [8:0]  lr_wa;    reg [15:0] lr_wd;
    reg  [8:0]  lr_ra;     wire [15:0] lr_rd;
    fft_sdp_ram #(.DW(16), .AW(9)) u_lram (
        .clk(clk), .we(lr_we), .waddr(lr_wa), .wdata(lr_wd), .raddr(lr_ra), .rdata(lr_rd));

    // whitened spectrum W17 for bins 7..257 (address k - 7)
    reg         wr_we;     reg [7:0]  wr_wa;    reg [19:0] wr_wd;
    reg  [7:0]  wr_ra;     wire [19:0] wr_rd;
    fft_sdp_ram #(.DW(20), .AW(8)) u_wram (
        .clk(clk), .we(wr_we), .waddr(wr_wa), .wdata(wr_wd), .raddr(wr_ra), .rdata(wr_rd));

    // mel accumulators, index = band + 1 (0 and 41 are dummies)
    reg         ma_we;     reg [5:0]  ma_wa;    reg [63:0] ma_wd;
    reg  [5:0]  ma_ra;     wire [63:0] ma_rd;
    fft_sdp_ram #(.DW(64), .AW(6)) u_macc (
        .clk(clk), .we(ma_we), .waddr(ma_wa), .wdata(ma_wd), .raddr(ma_ra), .rdata(ma_rd));

    // ================================================================ FFT
    reg         fft_start;
    wire        fft_busy, fft_done, fft_err;
    wire [4:0]  fft_exp;
    wire        mem_active;
    wire [2:0]  mem_sel;
    wire [9:0]  mem_raddr0, mem_raddr1, mem_waddr0, mem_waddr1;
    wire [35:0] mem_rdata0, mem_rdata1, mem_wdata0, mem_wdata1;
    wire        mem_we0, mem_we1;
    reg         cl_we;     reg [10:0] cl_wa;    reg [35:0] cl_wd;
    reg  [10:0] cl_ra;     wire [35:0] cl_rd;
    wire        cl_conflict;

    fft_2048 #(.TW_INIT_RE(TW_INIT_RE), .TW_INIT_IM(TW_INIT_IM)) u_fft (
        .clk(clk), .rst_n(rst_n),
        .fft_start(fft_start), .fft_inverse(1'b0), .fft_buf_sel(3'd0),
        .fft_busy(fft_busy), .fft_done(fft_done), .fft_bfp_exp(fft_exp), .fft_err(fft_err),
        .mem_active(mem_active), .mem_sel(mem_sel),
        .mem_raddr0(mem_raddr0), .mem_raddr1(mem_raddr1), .mem_rdata0(mem_rdata0), .mem_rdata1(mem_rdata1),
        .mem_we0(mem_we0), .mem_we1(mem_we1), .mem_waddr0(mem_waddr0), .mem_waddr1(mem_waddr1),
        .mem_wdata0(mem_wdata0), .mem_wdata1(mem_wdata1));

    fft_buf_bank #(.NBUF(1)) u_buf (
        .clk(clk),
        .eng_active(mem_active), .eng_sel(mem_sel),
        .eng_raddr0(mem_raddr0), .eng_raddr1(mem_raddr1), .eng_rdata0(mem_rdata0), .eng_rdata1(mem_rdata1),
        .eng_we0(mem_we0), .eng_we1(mem_we1), .eng_waddr0(mem_waddr0), .eng_waddr1(mem_waddr1),
        .eng_wdata0(mem_wdata0), .eng_wdata1(mem_wdata1),
        .cl_re(1'b0), .cl_raddr(cl_ra), .cl_rdata(cl_rd),
        .cl_we(cl_we), .cl_waddr(cl_wa), .cl_wdata(cl_wd), .cl_conflict(cl_conflict));

    // ================================================================ sample intake
    reg  [11:0] wptr;
    reg  [11:0] need;          // samples until the next frame is due
    reg         trig;
    reg  [11:0] trig_base;
    reg  [31:0] trig_start;
    wire        accept = in_valid && in_ready;
    assign in_ready = !((need == 12'd1) && busy);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wptr <= 12'd0; need <= ADL_NFFT; trig <= 1'b0;
            trig_base <= 12'd0; trig_start <= 32'd0; sample_cnt <= 32'd0;
            ring_we <= 1'b0; ring_wa <= 12'd0; ring_wd <= 16'd0;
        end else begin
            ring_we <= 1'b0;
            trig    <= 1'b0;
            if (accept) begin
                ring_we    <= 1'b1;
                ring_wa    <= wptr;
                ring_wd    <= in_data;
                wptr       <= wptr + 12'd1;
                sample_cnt <= sample_cnt + 32'd1;
                if (need == 12'd1) begin
                    need       <= ADL_HOP;
                    trig       <= 1'b1;
                    trig_base  <= wptr + 12'd1 - ADL_NFFT;       // oldest sample of the frame
                    trig_start <= sample_cnt + 32'd1 - ADL_NFFT;
                end else begin
                    need <= need - 12'd1;
                end
            end
        end
    end
    // trig is registered one cycle after the last sample was written; that
    // write lands in the ring at the same edge, before the engine reads it.

    // ================================================================ engine registers
    reg  [11:0] base;
    reg  [31:0] fstart;
    reg  [31:0] fno;
    reg  [11:0] n;              // general counter (issue side)
    reg         iss;            // a read was issued this cycle
    reg  [11:0] iss_n;
    reg         d1;  reg [11:0] n1;        // RAM data arrives
    reg         d2;  reg [11:0] n2;        // product available
    reg signed [33:0] prod;
    reg  [32:0] maxabs;
    reg  [4:0]  r;
    reg  [4:0]  bfp;
    reg         ferr;

    // spectrum
    reg  [10:0] k;
    reg  [2:0]  sp;
    reg  [35:0] P;
    reg  [5:0]  lg_p;
    reg  [63:0] s_all, s_band, s_low, s_kband;
    reg  [31:0] sl_band;
    reg         m_valid;
    reg  [5:0]  m_b;            // b_lo + 1
    reg  [16:0] m_wl, m_wh;

    // whitening / comb
    reg  [8:0]  wk;             // bin
    reg  [4:0]  wj;             // tap 0..16 (issue)
    reg  [4:0]  wj1, wj2;       // tags in flight
    reg         wv1, wv2;
    reg  [20:0] wsum;
    reg  [15:0] wctr;
    reg         wdone;          // all 17 taps of this bin received
    reg  [6:0]  ck0;            // k0
    reg  [2:0]  ch;             // harmonic 1..4 (issue)
    reg  [1:0]  ct;             // tap 0..2 = -1, 0, +1 (issue)
    reg  [8:0]  chk;            // h * k0
    reg         cv1, cv2;
    reg  [1:0]  ct1, ct2;
    reg  [2:0]  ch1, ch2;
    reg  [19:0] cmax;
    reg  [22:0] csum;
    reg  [22:0] hbest;
    reg  [6:0]  f0best;
    reg         cdone;

    // post / record
    reg  [5:0]  pi;             // item 0..43
    reg  [2:0]  pp;             // phase
    reg  [63:0] pv;
    reg  [5:0]  rw;             // record word counter
    reg         bump;

    // ---- signed product of the current ring sample and window value
    wire signed [33:0] xw_prod = $signed(ring_rd) * $signed({1'b0, hann_q});
    wire        [33:0] prod_abs = prod[33] ? -prod : prod;
    wire signed [33:0] half = (r == 5'd0) ? 34'sd0 : (34'sd1 <<< (r - 5'd1));
    wire signed [33:0] xw_rnd = (prod + half) >>> r;

    // ---- bitlen of maxabs -> r
    wire [5:0] max_msb = msb64({31'd0, maxabs});
    wire [6:0] max_bitlen = (maxabs == 33'd0) ? 7'd0 : ({1'b0, max_msb} + 7'd1);

    // ---- mel / sums
    wire        in_band = (k >= ADL_K_BAND_LO) && (k <= ADL_K_BAND_HI);
    wire        in_low  = (k >= ADL_K_BAND_LO) && (k <= ADL_K_LOW_HI);
    wire [15:0] L_now   = {lg_p, 10'd0} + {6'd0, log_q};          // lg_p * 1024 + lut (lg_p <= 35)

    // ---- whitening
    wire [8:0]  w_raw   = wk + {4'd0, wj} - ADL_FLOOR_HALF;
    wire [8:0]  w_addr  = (wk + {4'd0, wj} < ADL_FLOOR_HALF) ? 9'd0 : w_raw;   // clamp at bin 0
    wire signed [22:0] w17 = $signed({3'd0, wctr, 4'd0} + {7'd0, wctr}) - $signed({2'd0, wsum});  // 17*L - S
    wire [19:0] w_clip  = (w17 < 0) ? 20'd0 :
                          (w17 > ADL_FLOOR_BINS * ADL_CLIP_L) ? (ADL_FLOOR_BINS * ADL_CLIP_L) : w17[19:0];
    wire [19:0] cm_new  = (ct2 == 2'd0) ? wr_rd : ((wr_rd > cmax) ? wr_rd : cmax);

    // ---- log of the POST item
    wire [5:0]  pv_msb  = msb64(pv);
    wire [16:0] L_post  = {lg_p, 10'd0} + {7'd0, log_q};

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st <= S_IDLE; base <= 0; fstart <= 0; fno <= 0; frame_cnt <= 0; fft_err_sticky <= 1'b0;
            n <= 0; iss <= 0; iss_n <= 0; d1 <= 0; n1 <= 0; d2 <= 0; n2 <= 0; prod <= 0;
            maxabs <= 0; r <= 0; bfp <= 0; ferr <= 0; fft_start <= 0;
            hann_a <= 0; mel_a <= 0; log_a <= 0; ring_ra <= 0;
            cl_we <= 0; cl_wa <= 0; cl_wd <= 0; cl_ra <= 0;
            lr_we <= 0; lr_wa <= 0; lr_wd <= 0; lr_ra <= 0;
            wr_we <= 0; wr_wa <= 0; wr_wd <= 0; wr_ra <= 0;
            ma_we <= 0; ma_wa <= 0; ma_wd <= 0; ma_ra <= 0;
            k <= 0; sp <= 0; P <= 0; lg_p <= 0;
            s_all <= 0; s_band <= 0; s_low <= 0; s_kband <= 0; sl_band <= 0;
            m_valid <= 0; m_b <= 0; m_wl <= 0; m_wh <= 0; bump <= 0;
            wk <= 0; wj <= 0; wj1 <= 0; wj2 <= 0; wv1 <= 0; wv2 <= 0; wsum <= 0; wctr <= 0; wdone <= 0;
            ck0 <= 0; ch <= 0; ct <= 0; chk <= 0; cv1 <= 0; cv2 <= 0; ct1 <= 0; ct2 <= 0; ch1 <= 0; ch2 <= 0;
            cmax <= 0; csum <= 0; hbest <= 0; f0best <= 0; cdone <= 0;
            pi <= 0; pp <= 0; pv <= 0; rw <= 0;
            rec_we <= 0; rec_addr <= 0; rec_wdata <= 0;
        end else begin
            fft_start <= 1'b0;
            bump   <= 1'b0;
            if (bump) frame_cnt <= frame_cnt + 32'd1;
            cl_we  <= 1'b0;
            lr_we  <= 1'b0;
            wr_we  <= 1'b0;
            ma_we  <= 1'b0;
            rec_we <= 1'b0;

            case (st)
            // ---------------------------------------------------------- idle
            S_IDLE: begin
                if (trig) begin
                    base   <= trig_base;
                    fstart <= trig_start;
                    fno    <= frame_cnt;
                    n      <= 0;
                    s_all <= 0; s_band <= 0; s_low <= 0; s_kband <= 0; sl_band <= 0;
                    st     <= S_CLR;
                end
            end
            // ---------------------------------------------------------- clear mel accumulators
            S_CLR: begin
                ma_we <= 1'b1; ma_wa <= n[5:0]; ma_wd <= 64'd0;
                if (n == 12'd63) begin
                    n <= 0; maxabs <= 0; iss <= 0; d1 <= 0; d2 <= 0;
                    st <= S_MAX;
                end else n <= n + 1;
            end
            // ---------------------------------------------------------- MAX and LOAD streams
            S_MAX, S_LOAD: begin
                // issue
                iss <= 1'b0;
                if (n < ADL_NFFT) begin
                    ring_ra <= base + n;
                    hann_a  <= n[10:0];
                    iss     <= 1'b1;
                    iss_n   <= n;
                    n       <= n + 1;
                end
                // data arrives
                d1 <= iss;  n1 <= iss_n;
                d2 <= d1;   n2 <= n1;
                if (d1) prod <= xw_prod;
                if (d2) begin
                    if (st == S_MAX) begin
                        if (prod_abs[32:0] > maxabs) maxabs <= prod_abs[32:0];
                    end else begin
                        cl_we <= 1'b1;
                        cl_wa <= bitrev11(n2[10:0]);
                        cl_wd <= {xw_rnd[17:0], 18'd0};
                    end
                    if (n2 == ADL_NFFT - 1) begin
                        n <= 0; iss <= 0; d1 <= 0;
                        st <= (st == S_MAX) ? S_SHIFT : S_FFT;
                    end
                end
            end
            // ---------------------------------------------------------- input shift
            S_SHIFT: begin
                r     <= (max_bitlen > ADL_XW_BITS) ? (max_bitlen - ADL_XW_BITS) : 5'd0;
                n     <= 0; iss <= 0; d1 <= 0; d2 <= 0; iss_n <= 0;
                st    <= S_LOAD;
            end
            // ---------------------------------------------------------- FFT
            S_FFT: begin
                fft_start <= 1'b1;
                st <= S_FFTW;
            end
            S_FFTW: begin
                if (fft_done) begin
                    bfp  <= fft_exp;
                    ferr <= fft_err;
                    if (fft_err) fft_err_sticky <= 1'b1;
                    k <= 0; sp <= 0;
                    st <= S_SPEC;
                end
            end
            // ---------------------------------------------------------- spectrum, 8 clocks per bin
            S_SPEC: begin
                case (sp)
                3'd0: begin cl_ra <= k; mel_a <= k; sp <= 3'd1; end
                3'd1: sp <= 3'd2;
                3'd2: begin
                    P <= $signed(cl_rd[35:18]) * $signed(cl_rd[35:18])
                       + $signed(cl_rd[17:0])  * $signed(cl_rd[17:0]);
                    m_valid <= mel_q[40];
                    m_b     <= mel_q[39:34];
                    m_wl    <= mel_q[33:17];
                    m_wh    <= mel_q[16:0];
                    sp <= 3'd3;
                end
                3'd3: begin
                    lg_p  <= msb64({28'd0, P});
                    log_a <= mant64({28'd0, P}, msb64({28'd0, P}));
                    s_all <= s_all + P;
                    if (in_band) begin
                        s_band  <= s_band + P;
                        s_kband <= s_kband + P * k[9:0];
                    end
                    if (in_low) s_low <= s_low + P;
                    ma_ra <= m_b;
                    sp <= 3'd4;
                end
                3'd4: sp <= 3'd5;
                3'd5: begin
                    if (in_band) sl_band <= sl_band + ((P == 36'd0) ? 32'd0 : {16'd0, L_now});
                    if (k <= ADL_W_HI + ADL_FLOOR_HALF) begin
                        lr_we <= 1'b1; lr_wa <= k[8:0]; lr_wd <= (P == 36'd0) ? 16'd0 : L_now;
                    end
                    if (m_valid) begin
                        ma_we <= 1'b1; ma_wa <= m_b; ma_wd <= ma_rd + m_wl * P;
                    end
                    ma_ra <= m_b + 6'd1;
                    sp <= 3'd6;
                end
                3'd6: sp <= 3'd7;
                3'd7: begin
                    if (m_valid) begin
                        ma_we <= 1'b1; ma_wa <= m_b + 6'd1; ma_wd <= ma_rd + m_wh * P;
                    end
                    sp <= 3'd0;
                    if (k == ADL_NBIN - 1) begin
                        wk <= ADL_W_LO; wj <= 0; wv1 <= 0; wv2 <= 0; wsum <= 0; wdone <= 0;
                        st <= S_WCALC;
                    end else k <= k + 1;
                end
                endcase
            end
            // ---------------------------------------------------------- whitening
            S_WCALC: begin
                // issue taps 0..16 of bin wk
                wv1 <= 1'b0;
                if (!wdone && wj <= ADL_FLOOR_BINS - 1) begin
                    lr_ra <= w_addr;
                    wv1 <= 1'b1; wj1 <= wj;
                    wj <= wj + 5'd1;
                end
                wv2 <= wv1; wj2 <= wj1;
                if (wv2) begin
                    wsum <= wsum + lr_rd;
                    if (wj2 == ADL_FLOOR_HALF) wctr <= lr_rd;
                    if (wj2 == ADL_FLOOR_BINS - 1) wdone <= 1'b1;
                end
                if (wdone) begin
                    wr_we <= 1'b1; wr_wa <= wk - ADL_W_LO; wr_wd <= w_clip;
                    wdone <= 1'b0; wsum <= 0; wj <= 0;
                    if (wk == ADL_W_HI) begin
                        ck0 <= ADL_K0_LO; ch <= 3'd1; ct <= 2'd0; chk <= ADL_K0_LO;
                        cv1 <= 0; cv2 <= 0; csum <= 0; hbest <= 0; f0best <= ADL_K0_LO; cdone <= 0;
                        st <= S_COMB;
                    end else wk <= wk + 9'd1;
                end
            end
            // ---------------------------------------------------------- comb
            S_COMB: begin
                cv1 <= 1'b0;
                if (!cdone && ch != 3'd0) begin
                    wr_ra <= chk + {7'd0, ct} - 9'd1 - ADL_W_LO;       // h*k0 + (ct-1) - W_LO
                    cv1 <= 1'b1; ct1 <= ct; ch1 <= ch;
                    if (ct == 2'd2) begin
                        ct <= 2'd0;
                        if (ch == ADL_N_HARM) ch <= 3'd0;                 // all issued
                        else begin ch <= ch + 3'd1; chk <= chk + {2'd0, ck0}; end
                    end else ct <= ct + 2'd1;
                end
                cv2 <= cv1; ct2 <= ct1; ch2 <= ch1;
                if (cv2) begin
                    cmax <= cm_new;
                    if (ct2 == 2'd2) begin
                        csum <= csum + {3'd0, cm_new};
                        if (ch2 == ADL_N_HARM) cdone <= 1'b1;
                    end
                end
                if (cdone) begin
                    cdone <= 1'b0;
                    if (csum > hbest || ck0 == ADL_K0_LO) begin hbest <= csum; f0best <= ck0; end
                    csum <= 0;
                    if (ck0 == ADL_K0_HI) begin
                        pi <= 0; pp <= 0;
                        st <= S_POST;
                    end else begin
                        ck0 <= ck0 + 7'd1; ch <= 3'd1; ct <= 2'd0; chk <= ck0 + 7'd1;
                    end
                end
            end
            // ---------------------------------------------------------- logs -> record
            S_POST: begin
                case (pp)
                3'd0: begin
                    if (pi < ADL_N_MELS) ma_ra <= pi + 6'd1;
                    pp <= 3'd1;
                end
                3'd1: pp <= 3'd2;
                3'd2: begin
                    case (pi)
                        ADL_N_MELS:     pv <= s_all;
                        ADL_N_MELS + 1: pv <= s_band;
                        ADL_N_MELS + 2: pv <= s_low;
                        ADL_N_MELS + 3: pv <= s_kband;
                        default:        pv <= ma_rd;
                    endcase
                    pp <= 3'd3;
                end
                3'd3: begin
                    lg_p  <= pv_msb;
                    log_a <= mant64(pv, pv_msb);
                    pp <= 3'd4;
                end
                3'd4: pp <= 3'd5;
                3'd5: begin
                    rec_we    <= 1'b1;
                    rec_wdata <= (pv == 64'd0) ? 32'd0 : {15'd0, L_post};
                    case (pi)
                        ADL_N_MELS:     rec_addr <= {fno[6:0], ADL_R_LALL[5:0]};
                        ADL_N_MELS + 1: rec_addr <= {fno[6:0], ADL_R_LBAND[5:0]};
                        ADL_N_MELS + 2: rec_addr <= {fno[6:0], ADL_R_LLOW[5:0]};
                        ADL_N_MELS + 3: rec_addr <= {fno[6:0], ADL_R_LKBAND[5:0]};
                        default:        rec_addr <= {fno[6:0], 6'd0} + ADL_R_MEL + pi;
                    endcase
                    pp <= 3'd0;
                    if (pi == ADL_N_MELS + 3) begin
                        rw <= 6'd0;
                        st <= S_REC;
                    end else pi <= pi + 6'd1;
                end
                default: pp <= 3'd0;
                endcase
            end
            // ---------------------------------------------------------- remaining words
            S_REC: begin
                rec_we   <= 1'b1;
                rec_addr <= {fno[6:0], rw};
                case (rw)
                    ADL_R_FRAME[5:0]:  rec_wdata <= fno;
                    ADL_R_INFO[5:0]:   rec_wdata <= {ferr, 10'd0, r, 11'd0, bfp};
                    ADL_R_E[5:0]:      rec_wdata <= {26'd0, {1'b0, bfp} + {1'b0, r}};
                    ADL_R_HSUM[5:0]:   rec_wdata <= {9'd0, hbest};
                    ADL_R_F0[5:0]:     rec_wdata <= {25'd0, f0best};
                    ADL_R_SLBAND[5:0]: rec_wdata <= sl_band;
                    ADL_R_SAMPLE[5:0]: rec_wdata <= fstart;
                    ADL_R_CHECK[5:0]:  rec_wdata <= fno;
                    default:           rec_we <= 1'b0;          // words written in POST, or spare
                endcase
                if (rw >= 6'd51 && rw <= 6'd62) begin rec_we <= 1'b1; rec_wdata <= 32'd0; end
                if (rw == 6'd63) begin
                    bump <= 1'b1;                 // count the record after its last word is written
                    st <= S_IDLE;
                end else rw <= rw + 6'd1;
            end
            default: st <= S_IDLE;
            endcase
        end
    end
endmodule
