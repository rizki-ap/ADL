// ============================================================
//  tb_adl_mm.v - adl_mm through its Avalon-MM interface, as the HPS sees it.
//
//  +MODE=replay  samples from +IN (hex s16) written to REPLAY with flow
//                control on STATUS[31:16]; records read back over the bus
//                after each FRAME_CNT increment -> +OUT
//  +MODE=live    two PDM bit streams from +PDM0 / +PDM1 (one bit per line)
//                driven on pdm_data in the clock phases the two microphones
//                use; CTRL mic = +MIC (0, 1, 2). Records -> +OUT, the
//                decimated samples of both channels -> +DEC
//  Clock 49.152 MHz, PDM_DIV 16 (3.072 MHz), as on the board.
// ============================================================
`timescale 1ns/1ps

module tb_adl_mm;
    reg clk = 0, rst_n = 0;
    always #10.1725 clk = ~clk;              // 49.152 MHz

    reg  [13:0] address = 0;
    reg         read = 0, write = 0;
    reg  [31:0] writedata = 0;
    wire [31:0] readdata;
    wire        readdatavalid;
    wire        pdm_clk;
    reg         pdm_data = 0;

    adl_mm u_mm (.clk(clk), .rst_n(rst_n),
        .avs_address(address), .avs_read(read), .avs_write(write), .avs_writedata(writedata),
        .avs_readdata(readdata), .avs_readdatavalid(readdatavalid),
        .pdm_clk(pdm_clk), .pdm_data(pdm_data));

    // ---------------- bus tasks ----------------
    task bus_write(input [13:0] a, input [31:0] d);
        begin
            @(posedge clk); #1;
            address = a; writedata = d; write = 1;
            @(posedge clk); #1;
            write = 0;
        end
    endtask

    reg [31:0] rd;
    task bus_read(input [13:0] a);
        begin
            @(posedge clk); #1;
            address = a; read = 1;
            @(posedge clk); #1;
            read = 0;
            while (!readdatavalid) @(posedge clk);
            rd = readdata;
            #1;
        end
    endtask

    // ---------------- files ----------------
    reg  [8*256-1:0] mode, fin, fout, fdec, fp0, fp1;
    integer nsamp, fo, fd, i, w, nrec, mic, nbits;
    reg  [15:0] smp [0:4194303];
    reg         b0  [0:16777215];
    reg         b1  [0:16777215];
    reg  [31:0] seen, fc, word, w63;

    // read every new record over the bus
    task drain;
        begin
            bus_read(14'h0004); fc = rd;
            while (seen != fc) begin
                for (w = 0; w < 64; w = w + 1) begin
                    bus_read(14'h2000 + {seen[6:0], w[5:0]});
                    $fwrite(fo, "%08x%s", rd, (w == 63) ? "\n" : " ");
                end
                seen = seen + 1;
            end
        end
    endtask

    // decimated live samples
    always @(posedge clk)
        if (fd != 0 && u_mm.fir_v) $fwrite(fd, "%04x %04x\n", u_mm.fir0[15:0], u_mm.fir1[15:0]);

    // PDM microphones: ch0 drives the line while the clock is high, ch1 while low
    integer pb0, pb1;
    reg live_on = 0;
    always @(posedge pdm_clk) if (live_on) begin #25 pdm_data = b0[pb0]; pb0 = pb0 + 1; end
    always @(negedge pdm_clk) if (live_on) begin #25 pdm_data = b1[pb1]; pb1 = pb1 + 1; end

    initial begin
        fd = 0; seen = 0; pb0 = 0; pb1 = 0;
        if (!$value$plusargs("MODE=%s", mode)) mode = "replay";
        if (!$value$plusargs("OUT=%s", fout)) begin $display("need +OUT="); $finish; end
        fo = $fopen(fout, "w");
        repeat (5) @(posedge clk);
        rst_n = 1;
        repeat (5) @(posedge clk);
        bus_read(14'h0000);
        if (rd != 32'h41444C31) begin $display("FAIL: ID %08x", rd); $finish; end

        if (mode == "replay") begin
            if (!$value$plusargs("IN=%s", fin) || !$value$plusargs("N=%d", nsamp)) begin
                $display("need +IN= +N="); $finish;
            end
            $readmemh(fin, smp, 0, nsamp - 1);
            bus_write(14'h0002, 32'h3);                      // run, replay
            i = 0;
            while (i + 1 < nsamp) begin
                bus_read(14'h0003);                          // free words
                w = rd[31:16];
                while (w > 0 && i + 1 < nsamp) begin
                    bus_write(14'h0007, {smp[i + 1], smp[i]});
                    i = i + 2; w = w - 1;
                end
                drain;
            end
            // wait until every sample is consumed and the engine is idle
            rd = 0;
            while (rd != nsamp) begin repeat (5000) @(posedge clk); drain; bus_read(14'h0005); end
            bus_read(14'h0003);
            while (rd[0]) begin repeat (5000) @(posedge clk); bus_read(14'h0003); end
            drain;
        end else begin
            if (!$value$plusargs("PDM0=%s", fp0) || !$value$plusargs("PDM1=%s", fp1) ||
                !$value$plusargs("NB=%d", nbits) || !$value$plusargs("DEC=%s", fdec)) begin
                $display("need +PDM0= +PDM1= +NB= +DEC="); $finish;
            end
            if (!$value$plusargs("MIC=%d", mic)) mic = 2;
            $readmemh(fp0, b0, 0, nbits - 1);
            $readmemh(fp1, b1, 0, nbits - 1);
            fd = $fopen(fdec, "w");
            live_on = 1;
            bus_write(14'h0002, {28'd0, mic[1:0], 2'b01});   // run, live
            while (pb0 < nbits - 4000) begin
                repeat (20000) @(posedge clk);
                drain;
            end
            bus_write(14'h0002, 32'h0);
            live_on = 0;
            repeat (80000) @(posedge clk);
            drain;
            $fclose(fd);
        end
        bus_read(14'h0003); word = rd;
        bus_read(14'h0005);
        $display("tb_adl_mm (%0s): %0d records, %0d samples, status %08x", mode, seen, rd, word);
        bus_read(14'h0006);
        $display("tb_adl_mm: drop count %0d", rd);
        $fclose(fo);
        $finish;
    end
endmodule
