// =====================================================================
// dense_stackpim16.v -- the 16-byte-block variant of the UniPIM PE, built to
// cost the 16-byte design point of the block-size study (Fig. 10).
//
// What a 16 B block changes, and what it does not.  The DRAM prefetch and the
// row-buffer read stay 32 B -- one tCCD -- so one fetch now carries TWO 16 B
// blocks, consecutive in storage order, and both are consumed in the same
// step.  The 32-lane multiplier array is unchanged.  Its adder tree splits
// into two 16-input halves, each accumulating into its own output entry,
// which is the first real cost: a second accumulator and write port.  Two
// destinations per step means the FFO must return the first TWO set bits of
// the active segment, falling back to the next segment when only one is left
// -- the pair then spans a column boundary and the two halves multiply
// different 16 B input chunks, which is the second cost: a two-hit FFO with
// fallback, and a per-half operand select.  The segment itself is unchanged
// (a tile is still 32 output rows, one bit each); each step just retires two
// bits instead of one.
//
// Not captured here, because it is storage rather than logic: the row format
// holds 58 blocks per 1 KB row instead of 30, since the per-block
// output-staging entry doubles with the block count.
//
// The 32 B modules this mirrors are in ../dense_stackpim/dense_stackpim.v;
// port shapes and the accumulate structure are kept identical so that the
// synthesized delta is the 16 B cost and nothing else.
// =====================================================================

// 1. dense_pe16: 32 multipliers, two 16-lane dot products, two accumulators.
module dense_pe16 #(
    parameter PE_ELEMENTS = 32,          // multipliers; two halves of 16
    parameter DATA_WIDTH  = 8
)(
    input clk,
    input rst_n,
    input start,
    output reg done,

    input [DATA_WIDTH*PE_ELEMENTS-1:0] A_chunk,   // 32 B fetch = two 16 B blocks
    input [DATA_WIDTH*PE_ELEMENTS-1:0] x_chunk,   // 32 B broadcast word = two 16 B chunks
    input [1:0]                        x_sel,     // which 16 B chunk each half multiplies
    output reg [31:0]  grf_a,
    output reg [255:0] grf_b,                     // first-hit accumulate (as the 32 B PE)
    output reg [31:0]  grf_b1                     // second-hit accumulate
);
    localparam HALF = PE_ELEMENTS / 2;
    localparam HW   = DATA_WIDTH * HALF;          // 128 b per half

    // operand select: each half takes the low or high 16 B of the broadcast word
    wire [HW-1:0] x_half0 = x_sel[0] ? x_chunk[2*HW-1:HW] : x_chunk[HW-1:0];
    wire [HW-1:0] x_half1 = x_sel[1] ? x_chunk[2*HW-1:HW] : x_chunk[HW-1:0];
    wire [DATA_WIDTH*PE_ELEMENTS-1:0] x_eff = {x_half1, x_half0};

    wire signed [DATA_WIDTH-1:0] A [0:PE_ELEMENTS-1];
    wire signed [DATA_WIDTH-1:0] x [0:PE_ELEMENTS-1];
    genvar gi;
    generate
        for (gi = 0; gi < PE_ELEMENTS; gi = gi + 1) begin : unpack
            assign A[gi] = A_chunk[DATA_WIDTH*(gi+1)-1 : DATA_WIDTH*gi];
            assign x[gi] = x_eff  [DATA_WIDTH*(gi+1)-1 : DATA_WIDTH*gi];
        end
    endgenerate

    wire signed [15:0] products [0:PE_ELEMENTS-1];
    generate
        for (gi = 0; gi < PE_ELEMENTS; gi = gi + 1) begin : mult
            assign products[gi] = A[gi] * x[gi];
        end
    endgenerate

    // two 16-input adder trees instead of one 32-input tree
    reg signed [31:0] sum0, sum1;
    integer i;
    always @* begin
        sum0 = 0; sum1 = 0;
        for (i = 0; i < HALF; i = i + 1)        sum0 = sum0 + products[i];
        for (i = HALF; i < PE_ELEMENTS; i = i + 1) sum1 = sum1 + products[i];
    end

    localparam STATE_IDLE = 1'b0, STATE_COMPUTE = 1'b1;
    reg state_reg, state_next;
    always @* begin
        state_next = state_reg;
        done = 0;
        if (state_reg == STATE_IDLE && start) state_next = STATE_COMPUTE;
        else if (state_reg == STATE_COMPUTE) begin
            done = 1;
            state_next = STATE_IDLE;
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state_reg <= STATE_IDLE;
            grf_a  <= 0;
            grf_b  <= 0;
            grf_b1 <= 0;
        end else begin
            state_reg <= state_next;
            if (state_reg == STATE_IDLE && start)
                grf_a <= A_chunk[31:0];
            if (state_reg == STATE_COMPUTE) begin
                grf_b  <= grf_b + {224'b0, sum0};   // identical to the 32 B PE
                grf_b1 <= grf_b1 + sum1;            // the added second entry
            end
        end
    end
endmodule

// 2. bitmap_ffo16: first two set bits of the active segment, with fallback
//    into the next segment when the current one has only one left.
//
//    Four formulations were synthesized in the same flow (yosys 0.9 + abc,
//    ASAP7, 940 MHz constraints).  Standalone FFO / flattened 8-bank top:
//      loop encoder, barrel shifter, loop encoder   1421 ps /  --
//      loop encoder, seg & (seg-1), loop encoder    1218 ps / 1606 ps   <- kept
//      x & -x isolation + one-hot OR-tree encoders  1287 ps / 1567 ps
//      loop encoder, 5-to-32 decoder, loop encoder  1290 ps / 2362 ps
//    The single-hit paper FFO is 329 ps, so a two-hit FFO is ~3.7x its path
//    however it is built; what differs is how abc restructures it inside the
//    top, and the flattened tops themselves scatter by ~240 um^2 (~2% of
//    the array) across these forms -- the same order as the 16 B cost.  The
//    kept form has the shortest top and its standalone path is the shortest
//    of the four.  seg & (seg-1) clears the lowest set bit, which is the one
//    the encoders return.
module bitmap_ffo16 (
    input  [255:0] full_bitmap,
    input  [2:0]   chunk_idx,
    output reg [4:0] dest_row0,
    output reg [4:0] dest_row1,
    output reg       cross          // second hit taken from the next segment
);
    wire [31:0] seg  = full_bitmap[32*chunk_idx +: 32];
    wire [2:0]  nidx = chunk_idx + 3'd1;              // wraps 7 -> 0 (cost model)
    wire [31:0] segn = full_bitmap[32*nidx +: 32];

    reg        f0;
    reg [4:0]  r0;
    integer bi;
    always @* begin
        f0 = 0; r0 = 0;
        for (bi = 31; bi >= 0; bi = bi - 1)
            if (seg[bi]) begin f0 = 1; r0 = bi[4:0]; end
    end

    wire [31:0] seg_rest = seg & (seg - 32'd1);
    reg        f1;
    reg [4:0]  r1, rn;
    always @* begin
        f1 = 0; r1 = 0; rn = 0;
        for (bi = 31; bi >= 0; bi = bi - 1)
            if (seg_rest[bi]) begin f1 = 1; r1 = bi[4:0]; end
        for (bi = 31; bi >= 0; bi = bi - 1)
            if (segn[bi]) rn = bi[4:0];
    end

    always @* begin
        dest_row0 = f0 ? r0 : 5'd0;
        if (f1) begin dest_row1 = r1; cross = 1'b0; end
        else    begin dest_row1 = rn; cross = 1'b1; end
    end
endmodule

// 2b. bitmap_ffo32p: the paper's single-hit FFO in the parallel formulation.
module bitmap_ffo32p (
    input  [255:0] full_bitmap,
    input  [2:0]   chunk_idx,
    output [4:0]   dest_row
);
    wire [31:0] seg = full_bitmap[32*chunk_idx +: 32];
    wire [31:0] lo  = seg & (~seg + 32'd1);
    function [4:0] enc32;
        input [31:0] oh;
        integer k;
        begin
            enc32 = 5'd0;
            for (k = 0; k < 32; k = k + 1)
                if (oh[k]) enc32 = enc32 | k[4:0];
        end
    endfunction
    assign dest_row = enc32(lo);
endmodule

// 3. Top level: 8-bank array over 16 B blocks, same shape as the 32 B top.
module dense_stackpim16_spmv_8bank #(
    parameter BANKS      = 8,
    parameter DATA_WIDTH = 8
)(
    input clk,
    input rst_n,
    input start,
    output done,

    input [255:0]                     full_bitmap,
    input [BANKS*3-1:0]               chunk_idx_all,
    input [BANKS*2-1:0]               x_sel_all,
    input [BANKS*DATA_WIDTH*32-1:0]   A_chunk_all,
    input [BANKS*DATA_WIDTH*32-1:0]   x_chunk_all,

    output [BANKS*32-1:0]             grf_a_all,
    output [BANKS*256-1:0]            grf_b_all,
    output [BANKS*32-1:0]             grf_b1_all,
    output [BANKS*10-1:0]             row_idx_out_all,   // two 5 b destinations per bank
    output [BANKS-1:0]                cross_all
);
    wire [BANKS-1:0] done_all;
    assign done = &done_all;

    genvar b;
    generate
        for (b = 0; b < BANKS; b = b + 1) begin : bank_gen
            bitmap_ffo16 ffo (
                .full_bitmap(full_bitmap),
                .chunk_idx  (chunk_idx_all[3*b +: 3]),
                .dest_row0  (row_idx_out_all[10*b +: 5]),
                .dest_row1  (row_idx_out_all[10*b+5 +: 5]),
                .cross      (cross_all[b])
            );
            dense_pe16 #(.PE_ELEMENTS(32), .DATA_WIDTH(DATA_WIDTH)) pe (
                .clk(clk), .rst_n(rst_n), .start(start), .done(done_all[b]),
                .A_chunk(A_chunk_all[DATA_WIDTH*32*b +: DATA_WIDTH*32]),
                .x_chunk(x_chunk_all[DATA_WIDTH*32*b +: DATA_WIDTH*32]),
                .x_sel  (x_sel_all[2*b +: 2]),
                .grf_a  (grf_a_all[32*b +: 32]),
                .grf_b  (grf_b_all[256*b +: 256]),
                .grf_b1 (grf_b1_all[32*b +: 32])
            );
        end
    endgenerate
endmodule
