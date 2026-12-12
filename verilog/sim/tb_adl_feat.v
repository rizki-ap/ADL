// ============================================================
//  tb_adl_feat.v - adl_dcblock + adl_feat on a recording.
//  Reads s16 samples (one hex word per line) from +IN=<file>, feeds them
//  as fast as the core accepts (+GAP=<clocks between samples>, default 2),
//  captures every record and writes it to +OUT=<file> (64 hex words per
//  line). Compared with model/adl_model.py by feat_check.py.
// ============================================================
`timescale 1ns/1ps

module tb_adl_feat;
    reg clk = 0, rst_n = 0;
    always #10 clk = ~clk;                        // 50 MHz (the rate is irrelevant here)

    reg  [8*256-1:0] fin, fout;
    integer gap, nsamp, fo, i, w, nrec, stall;
    reg  [15:0] mem [0:4194303];

    reg         s_valid;
    reg  [15:0] s_data;
    wire        s_ready;
    wire        d_valid, d_ready;
    wire [15:0] d_data;
    wire        rec_we;
    wire [12:0] rec_addr;
    wire [31:0] rec_wdata;
    wire [31:0] frame_cnt, sample_cnt;
    wire        busy, ferr;

    adl_dcblock u_dc (.clk(clk), .rst_n(rst_n), .in_valid(s_valid), .in_ready(s_ready), .in_data(s_data),
                      .out_valid(d_valid), .out_ready(d_ready), .out_data(d_data));
    adl_feat u_feat (.clk(clk), .rst_n(rst_n), .in_valid(d_valid), .in_ready(d_ready), .in_data(d_data),
                     .rec_we(rec_we), .rec_addr(rec_addr), .rec_wdata(rec_wdata),
                     .frame_cnt(frame_cnt), .sample_cnt(sample_cnt), .busy(busy), .fft_err_sticky(ferr));

    reg [31:0] rec [0:8191];
    always @(posedge clk) if (rec_we) rec[rec_addr] <= rec_wdata;

    reg [31:0] seen;
    integer busy_clk = 0;
    always @(posedge clk) if (busy) busy_clk = busy_clk + 1;
    always @(posedge clk) begin
        if (rst_n && frame_cnt != seen) begin
            #1;
            for (w = 0; w < 64; w = w + 1)
                $fwrite(fo, "%08x%s", rec[{seen[6:0], w[5:0]}], (w == 63) ? "\n" : " ");
            seen = seen + 1;
        end
    end

    initial begin
        if (!$value$plusargs("IN=%s", fin))  begin $display("need +IN="); $finish; end
        if (!$value$plusargs("OUT=%s", fout)) begin $display("need +OUT="); $finish; end
        if (!$value$plusargs("N=%d", nsamp)) begin $display("need +N="); $finish; end
        if (!$value$plusargs("GAP=%d", gap)) gap = 2;
        $readmemh(fin, mem, 0, nsamp - 1);
        fo = $fopen(fout, "w");
        seen = 0; stall = 0;
        s_valid = 0; s_data = 0;
        repeat (5) @(posedge clk);
        rst_n = 1;
        repeat (5) @(posedge clk);
        for (i = 0; i < nsamp; i = i + 1) begin
            @(posedge clk); #1;
            s_data  = mem[i];
            s_valid = 1'b1;
            @(negedge clk);
            while (!s_ready) begin stall = stall + 1; @(negedge clk); end
            @(posedge clk); #1;                       // transferred at this edge
            s_valid = 1'b0;
            repeat (gap) @(posedge clk);
        end
        // let the last frame finish
        repeat (60000) @(posedge clk);
        $display("tb_adl_feat: %0d samples, %0d records, %0d stall clocks, fft_err %0d, %0d clocks per frame",
                 sample_cnt, frame_cnt, stall, ferr, busy_clk / frame_cnt);
        $fclose(fo);
        $finish;
    end
endmodule
