// =====================================================================
// dense_stackpim_rf.v -- the 32 B and 16 B PEs WITH the parts the first cut
// left out, so the two can be compared as whole units under one flow.
//
// 32 B is the storage unit and the dot-product/accumulate unit at once, so a
// 16 B block has to be costed through input supply and output accumulation,
// not only through the FFO.  What is added here, on both sides:
//
//   * an output register file of 32 accumulators with real ports -- one
//     read-modify-write port at 32 B, two at 16 B, because two blocks land
//     in two entries per step;
//   * the input stage that owns the broadcast word(s) and advances the column:
//     a block counter loaded with the active segment's population that
//     retires one block (32 B) or two (16 B) per step and steps the chunk
//     index at zero; at 16 B a per-half operand select and a second word
//     register, because a pair that spans two columns may need the next
//     broadcast word.
//
// The multipliers, the FFO(s), the segment capture (GRF A) and the 8-bank
// shape are as in dense_stackpim.v / dense_stackpim16.v.  Tops:
//   dense_stackpim_32rf_8bank, dense_stackpim_16rf_8bank
// =====================================================================

// ---- output register files -------------------------------------------
module out_rf_1w #(parameter N = 32, W = 32, AW = 5) (
    input             clk, rst_n,
    input             we,
    input  [AW-1:0]   waddr,
    input  [W-1:0]    wdata,
    input  [AW-1:0]   raddr,
    output [W-1:0]    rdata
);
    reg [W-1:0] mem [0:N-1];
    integer i;
    assign rdata = mem[raddr];
    always @(posedge clk or negedge rst_n)
        if (!rst_n) for (i = 0; i < N; i = i + 1) mem[i] <= 0;
        else if (we) mem[waddr] <= wdata;
endmodule

module out_rf_2w #(parameter N = 32, W = 32, AW = 5) (
    input             clk, rst_n,
    input             we0, we1,
    input  [AW-1:0]   waddr0, waddr1,
    input  [W-1:0]    wdata0, wdata1,
    input  [AW-1:0]   raddr0, raddr1,
    output [W-1:0]    rdata0, rdata1
);
    reg [W-1:0] mem [0:N-1];
    integer i;
    assign rdata0 = mem[raddr0];
    assign rdata1 = mem[raddr1];
    always @(posedge clk or negedge rst_n)
        if (!rst_n) for (i = 0; i < N; i = i + 1) mem[i] <= 0;
        else begin
            if (we0) mem[waddr0] <= wdata0;
            if (we1 && (!we0 || waddr1 != waddr0)) mem[waddr1] <= wdata1;
        end
endmodule

// ---- population count of a segment (blocks left to retire) ------------
module popcnt32 (input [31:0] x, output reg [5:0] n);
    integer k;
    always @* begin n = 0; for (k = 0; k < 32; k = k + 1) n = n + x[k]; end
endmodule

// ---- input stage, 32 B: one word, one block per step -------------------
module instage32 (
    input             clk, rst_n,
    input             load_seg,        // a new segment became active
    input  [31:0]     seg,
    input             step,            // one block retired this cycle
    input  [255:0]    bcast_word,      // the chunk the broadcaster offers
    output reg [2:0]  chunk_idx,
    output            need_word,       // request the next chunk
    output [255:0]    x_chunk
);
    wire [5:0] pop;
    popcnt32 pc(.x(seg), .n(pop));
    reg [5:0]   left;
    reg [255:0] word;
    always @(posedge clk or negedge rst_n)
        if (!rst_n) begin left <= 0; chunk_idx <= 0; word <= 0; end
        else begin
            if (load_seg) begin left <= pop; word <= bcast_word; end
            else if (step && left != 0) left <= left - 1'b1;
            if (step && left == 1) chunk_idx <= chunk_idx + 1'b1;
        end
    assign need_word = (left <= 1);
    assign x_chunk   = word;
endmodule

// ---- input stage, 16 B: two words, two blocks per step, per-half select --
module instage16 (
    input             clk, rst_n,
    input             load_seg,
    input  [31:0]     seg,
    input             step,            // a pair retired this cycle
    input             cross,           // second block of the pair is in the next segment
    input  [255:0]    bcast_word,      // next 32 B word = two 16 B chunks
    output reg [2:0]  chunk_idx,       // 16 B chunk index (segment index)
    output            need_word,
    output [255:0]    x_pair           // {half1 operand, half0 operand}, 128 b each
);
    wire [5:0] pop;
    popcnt32 pc(.x(seg), .n(pop));
    reg [5:0]   left;
    reg [255:0] cur, nxt;              // current and next broadcast words
    // which 16 B chunk of a word the active segment is: even chunk -> low half
    wire        hi   = chunk_idx[0];
    wire [127:0] cur_lo = cur[127:0], cur_hi = cur[255:128], nxt_lo = nxt[127:0];
    wire [127:0] h0 = hi ? cur_hi : cur_lo;
    // second half: same chunk unless the pair crosses; crossing from a low
    // chunk stays in this word, crossing from a high chunk needs the next one
    wire [127:0] h1 = !cross ? h0 : (hi ? nxt_lo : cur_hi);
    assign x_pair = {h1, h0};
    always @(posedge clk or negedge rst_n)
        if (!rst_n) begin left <= 0; chunk_idx <= 0; cur <= 0; nxt <= 0; end
        else begin
            if (load_seg) begin left <= pop; cur <= nxt; nxt <= bcast_word; end
            else if (step) left <= (left > 2) ? left - 2'd2 : 6'd0;
            if (step && (left <= 2 || cross)) chunk_idx <= chunk_idx + 1'b1;
        end
    assign need_word = (left <= 2);
endmodule

// ---- multiplier arrays -------------------------------------------------
module mac32 #(parameter E = 32, DW = 8) (
    input  [DW*E-1:0] a, input [DW*E-1:0] x, output reg signed [31:0] sum);
    wire signed [DW-1:0] A [0:E-1]; wire signed [DW-1:0] X [0:E-1];
    wire signed [15:0]   p [0:E-1];
    genvar g; integer i;
    generate for (g = 0; g < E; g = g + 1) begin : m
        assign A[g] = a[DW*(g+1)-1:DW*g]; assign X[g] = x[DW*(g+1)-1:DW*g];
        assign p[g] = A[g] * X[g];
    end endgenerate
    always @* begin sum = 0; for (i = 0; i < E; i = i + 1) sum = sum + p[i]; end
endmodule

module mac16x2 #(parameter E = 32, DW = 8) (
    input  [DW*E-1:0] a, input [DW*E-1:0] x,
    output reg signed [31:0] sum0, output reg signed [31:0] sum1);
    wire signed [DW-1:0] A [0:E-1]; wire signed [DW-1:0] X [0:E-1];
    wire signed [15:0]   p [0:E-1];
    genvar g; integer i;
    generate for (g = 0; g < E; g = g + 1) begin : m
        assign A[g] = a[DW*(g+1)-1:DW*g]; assign X[g] = x[DW*(g+1)-1:DW*g];
        assign p[g] = A[g] * X[g];
    end endgenerate
    always @* begin
        sum0 = 0; sum1 = 0;
        for (i = 0; i < E/2; i = i + 1) sum0 = sum0 + p[i];
        for (i = E/2; i < E; i = i + 1) sum1 = sum1 + p[i];
    end
endmodule

// ---- 32 B PE: FFO -> RF read-modify-write on one entry per step ---------
module pe32_full (
    input          clk, rst_n, start, load_seg,
    input  [255:0] full_bitmap,
    input  [255:0] A_chunk,
    input  [255:0] bcast_word,
    input  [4:0]   drain_addr,
    output [31:0]  drain_data,
    output [2:0]   chunk_idx,
    output         need_word,
    output reg     done
);
    reg [31:0] grf_a;                                  // segment capture, as before
    wire [31:0] seg = full_bitmap[32*chunk_idx +: 32];
    wire [4:0]  dest;
    bitmap_ffo ffo(.full_bitmap(full_bitmap), .chunk_idx(chunk_idx), .dest_row(dest));
    wire [255:0] x;
    instage32 ins(.clk(clk), .rst_n(rst_n), .load_seg(load_seg), .seg(seg),
                  .step(start), .bcast_word(bcast_word),
                  .chunk_idx(chunk_idx), .need_word(need_word), .x_chunk(x));
    wire signed [31:0] sum;
    mac32 m(.a(A_chunk), .x(x), .sum(sum));
    wire [31:0] cur;
    out_rf_1w rf(.clk(clk), .rst_n(rst_n), .we(start), .waddr(dest),
                 .wdata(cur + sum), .raddr(start ? dest : drain_addr), .rdata(cur));
    assign drain_data = cur;
    always @(posedge clk or negedge rst_n)
        if (!rst_n) begin grf_a <= 0; done <= 0; end
        else begin done <= start; if (load_seg) grf_a <= seg; end
endmodule

// ---- 16 B PE: two-hit FFO -> RF read-modify-write on two entries per step
module pe16_full (
    input          clk, rst_n, start, load_seg,
    input  [255:0] full_bitmap,
    input  [255:0] A_chunk,                            // two 16 B blocks
    input  [255:0] bcast_word,
    input  [4:0]   drain_addr,
    output [31:0]  drain_data,
    output [2:0]   chunk_idx,
    output         need_word,
    output reg     done
);
    reg [31:0] grf_a;
    wire [31:0] seg = full_bitmap[32*chunk_idx +: 32];
    wire [4:0]  d0, d1;
    wire        cross;
    bitmap_ffo16 ffo(.full_bitmap(full_bitmap), .chunk_idx(chunk_idx),
                     .dest_row0(d0), .dest_row1(d1), .cross(cross));
    wire [255:0] xp;
    instage16 ins(.clk(clk), .rst_n(rst_n), .load_seg(load_seg), .seg(seg),
                  .step(start), .cross(cross), .bcast_word(bcast_word),
                  .chunk_idx(chunk_idx), .need_word(need_word), .x_pair(xp));
    wire signed [31:0] s0, s1;
    mac16x2 m(.a(A_chunk), .x(xp), .sum0(s0), .sum1(s1));
    wire [31:0] c0, c1;
    out_rf_2w rf(.clk(clk), .rst_n(rst_n),
                 .we0(start), .waddr0(d0), .wdata0(c0 + s0 + ((d0 == d1) ? s1 : 32'd0)),
                 .we1(start), .waddr1(d1), .wdata1(c1 + s1),
                 .raddr0(start ? d0 : drain_addr), .rdata0(c0),
                 .raddr1(d1), .rdata1(c1));
    assign drain_data = c0;
    always @(posedge clk or negedge rst_n)
        if (!rst_n) begin grf_a <= 0; done <= 0; end
        else begin done <= start; if (load_seg) grf_a <= seg; end
endmodule

// ---- 8-bank tops --------------------------------------------------------
module dense_stackpim_32rf_8bank #(parameter BANKS = 8) (
    input                    clk, rst_n, start, load_seg,
    input  [255:0]           full_bitmap,
    input  [BANKS*256-1:0]   A_chunk_all,
    input  [255:0]           bcast_word,
    input  [4:0]             drain_addr,
    output [BANKS*32-1:0]    drain_all,
    output [BANKS*3-1:0]     chunk_idx_all,
    output [BANKS-1:0]       need_word_all,
    output                   done
);
    wire [BANKS-1:0] d;
    assign done = &d;
    genvar b;
    generate for (b = 0; b < BANKS; b = b + 1) begin : bk
        pe32_full pe(.clk(clk), .rst_n(rst_n), .start(start), .load_seg(load_seg),
                     .full_bitmap(full_bitmap), .A_chunk(A_chunk_all[256*b +: 256]),
                     .bcast_word(bcast_word), .drain_addr(drain_addr),
                     .drain_data(drain_all[32*b +: 32]), .chunk_idx(chunk_idx_all[3*b +: 3]),
                     .need_word(need_word_all[b]), .done(d[b]));
    end endgenerate
endmodule

module dense_stackpim_16rf_8bank #(parameter BANKS = 8) (
    input                    clk, rst_n, start, load_seg,
    input  [255:0]           full_bitmap,
    input  [BANKS*256-1:0]   A_chunk_all,
    input  [255:0]           bcast_word,
    input  [4:0]             drain_addr,
    output [BANKS*32-1:0]    drain_all,
    output [BANKS*3-1:0]     chunk_idx_all,
    output [BANKS-1:0]       need_word_all,
    output                   done
);
    wire [BANKS-1:0] d;
    assign done = &d;
    genvar b;
    generate for (b = 0; b < BANKS; b = b + 1) begin : bk
        pe16_full pe(.clk(clk), .rst_n(rst_n), .start(start), .load_seg(load_seg),
                     .full_bitmap(full_bitmap), .A_chunk(A_chunk_all[256*b +: 256]),
                     .bcast_word(bcast_word), .drain_addr(drain_addr),
                     .drain_data(drain_all[32*b +: 32]), .chunk_idx(chunk_idx_all[3*b +: 3]),
                     .need_word(need_word_all[b]), .done(d[b]));
    end endgenerate
endmodule

// ---- dense PE as a whole unit, for the overhead denominator -------------
// The dense array also owns an output register file and an input register;
// what it lacks is the FFO, the segment capture and the block counter (a
// dense tile retires 32 blocks per column, so the row counter is the
// destination).  Overheads quoted "over the dense array" divide by this.
module pe_dense_full (
    input          clk, rst_n, start,
    input  [255:0] A_chunk,
    input  [255:0] bcast_word,
    input  [4:0]   drain_addr,
    output [31:0]  drain_data,
    output reg     done
);
    reg [4:0]   row;
    reg [255:0] word;
    wire signed [31:0] sum;
    mac32 m(.a(A_chunk), .x(word), .sum(sum));
    wire [31:0] cur;
    out_rf_1w rf(.clk(clk), .rst_n(rst_n), .we(start), .waddr(row),
                 .wdata(cur + sum), .raddr(start ? row : drain_addr), .rdata(cur));
    assign drain_data = cur;
    always @(posedge clk or negedge rst_n)
        if (!rst_n) begin row <= 0; word <= 0; done <= 0; end
        else begin
            done <= start;
            if (start) row <= row + 1'b1;          // wraps every 32 blocks = one column
            if (start && row == 5'd31) word <= bcast_word;
        end
endmodule

module dense_full_8bank #(parameter BANKS = 8) (
    input                    clk, rst_n, start,
    input  [BANKS*256-1:0]   A_chunk_all,
    input  [255:0]           bcast_word,
    input  [4:0]             drain_addr,
    output [BANKS*32-1:0]    drain_all,
    output                   done
);
    wire [BANKS-1:0] d;
    assign done = &d;
    genvar b;
    generate for (b = 0; b < BANKS; b = b + 1) begin : bk
        pe_dense_full pe(.clk(clk), .rst_n(rst_n), .start(start),
                         .A_chunk(A_chunk_all[256*b +: 256]), .bcast_word(bcast_word),
                         .drain_addr(drain_addr), .drain_data(drain_all[32*b +: 32]), .done(d[b]));
    end endgenerate
endmodule
