// =====================================================================
// UniPIM control modules synthesized alongside the dense PIM datapath.
//
// dense_stackpim.v already covers the two datapath pieces: the 32-byte
// dense_pe and the bitmap_ffo that selects the next live block. The four
// modules here are everything else UniPIM adds on top of a Newton-style
// bank-level MAC array:
//
//   unipim_window     staging window (W entries) that absorbs input-index
//                     skew, so lanes at different block indices still share
//                     one broadcast (Sec. IV-B).
//   unipim_dma        bitmap-driven address generator on the compressed
//                     weight-fill path: walks a row bitmap and emits the
//                     compacted source offset for each live block.
//   unipim_kvtable    per-row KV metadata: live-block count and append tail,
//                     with the min-live scan that nominates a victim row.
//   unipim_compactor  lazy compaction sequencer that drains a victim row's
//                     live blocks into the current append row.
//
// Widths follow the evaluated configuration: 32-byte blocks, 32 blocks per
// DRAM row, 8 banks per lockstep group, W = 8.
// =====================================================================

// ---------------------------------------------------------------------
// 1. unipim_window: W-deep staging window for the broadcast operand.
//
// The broadcast writes one tagged chunk per cycle into a circular buffer.
// Each bank lane holds its own read pointer, so a lane whose next live block
// sits further ahead in the index order still finds its operand in the window
// instead of stalling the whole group. An entry retires once every lane has
// consumed it.
//
// Entries are consumed in broadcast order, so the read pointer alone locates
// a lane's operand -- a lane only has to confirm the tag it lands on is the
// index its FFO asked for. One comparator per lane, not a W-entry CAM.
//
// The storage is W x 32 B of flip-flops here because this flow has no memory
// compiler; a compiled multi-read-port register file of the same capacity is
// substantially denser, so the reported area is an upper bound.
// ---------------------------------------------------------------------
module unipim_window #(
    parameter WIN_DEPTH  = 8,
    parameter DATA_WIDTH = 256,
    parameter IDX_WIDTH  = 12,
    parameter NBANK      = 8,
    parameter PTR_WIDTH  = 3      // $clog2(WIN_DEPTH)
)(
    input                       clk,
    input                       rst_n,

    // broadcast side
    input                       push,
    input  [IDX_WIDTH-1:0]      push_idx,
    input  [DATA_WIDTH-1:0]     push_data,
    output                      full,

    // per-lane request side: each lane asks for the block index it needs
    input  [NBANK-1:0]                   lane_req,
    input  [NBANK*IDX_WIDTH-1:0]         lane_idx,
    output reg [NBANK-1:0]               lane_hit,
    output reg [NBANK*DATA_WIDTH-1:0]    lane_data
);
    reg [DATA_WIDTH-1:0] win_data [0:WIN_DEPTH-1];
    reg [IDX_WIDTH-1:0]  win_idx  [0:WIN_DEPTH-1];
    reg [WIN_DEPTH-1:0]  win_valid;

    reg [PTR_WIDTH-1:0]  wr_ptr;
    reg [PTR_WIDTH-1:0]  rd_ptr [0:NBANK-1];

    // An entry may be overwritten only once the slowest lane has passed it.
    // Reducing that minimum as a balanced tree rather than a linear scan keeps
    // it off the critical path: the write pointer depends on `full`, so a
    // chain of NBANK compare-selects here would set the cycle time.
    wire [PTR_WIDTH-1:0] min_l1 [0:NBANK/2-1];
    wire [PTR_WIDTH-1:0] min_l2 [0:NBANK/4-1];
    wire [PTR_WIDTH-1:0] slowest;
    genvar g;
    generate
        for (g = 0; g < NBANK/2; g = g + 1) begin : red1
            assign min_l1[g] = (rd_ptr[2*g] < rd_ptr[2*g+1]) ?
                               rd_ptr[2*g] : rd_ptr[2*g+1];
        end
        for (g = 0; g < NBANK/4; g = g + 1) begin : red2
            assign min_l2[g] = (min_l1[2*g] < min_l1[2*g+1]) ?
                               min_l1[2*g] : min_l1[2*g+1];
        end
    endgenerate
    assign slowest = (min_l2[0] < min_l2[1]) ? min_l2[0] : min_l2[1];
    assign full = win_valid[wr_ptr] && (wr_ptr == slowest);

    integer b;
    reg [PTR_WIDTH-1:0] pb;
    always @* begin
        lane_hit  = {NBANK{1'b0}};
        lane_data = {NBANK*DATA_WIDTH{1'b0}};
        for (b = 0; b < NBANK; b = b + 1) begin
            pb = rd_ptr[b];
            lane_data[DATA_WIDTH*b +: DATA_WIDTH] = win_data[pb];
            lane_hit[b] = lane_req[b] && win_valid[pb] &&
                          (win_idx[pb] == lane_idx[IDX_WIDTH*b +: IDX_WIDTH]);
        end
    end

    integer i;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wr_ptr    <= 0;
            win_valid <= 0;
            for (i = 0; i < NBANK; i = i + 1) rd_ptr[i] <= 0;
        end else begin
            if (push && !full) begin
                win_data[wr_ptr]  <= push_data;
                win_idx[wr_ptr]   <= push_idx;
                win_valid[wr_ptr] <= 1'b1;
                wr_ptr            <= wr_ptr + 1'b1;
            end
            for (i = 0; i < NBANK; i = i + 1)
                if (lane_hit[i]) rd_ptr[i] <= rd_ptr[i] + 1'b1;
        end
    end
endmodule


// ---------------------------------------------------------------------
// 1b. unipim_window_ctrl: the window with its data array removed.
//
// unipim_window above holds W x 32 B in flip-flops and gives every lane a
// combinational read port over it, because this flow has no memory compiler.
// That is a RAM read expressed as a logic cone: it dominates both the area
// and the critical path, and neither number describes the architecture.
//
// This module is the same design with the data array replaced by the read
// address each lane would present to that RAM. What remains -- pointers,
// valid bits, index tags, the tag check, and the credit logic -- is the logic
// UniPIM actually adds; the 32-byte-wide storage is quoted as capacity and
// timed as a RAM access, not synthesized as flops.
// ---------------------------------------------------------------------
module unipim_window_ctrl #(
    parameter WIN_DEPTH = 8,
    parameter IDX_WIDTH = 12,
    parameter NBANK     = 8,
    parameter PTR_WIDTH = 3
)(
    input                        clk,
    input                        rst_n,

    input                        push,
    input  [IDX_WIDTH-1:0]       push_idx,
    output                       full,

    input  [NBANK-1:0]                lane_req,
    input  [NBANK*IDX_WIDTH-1:0]      lane_idx,
    output reg [NBANK-1:0]            lane_hit,
    output reg [NBANK*PTR_WIDTH-1:0]  lane_raddr   // read address into the RAM
);
    reg [IDX_WIDTH-1:0] win_idx [0:WIN_DEPTH-1];
    reg [WIN_DEPTH-1:0] win_valid;
    reg [PTR_WIDTH-1:0] wr_ptr;
    reg [PTR_WIDTH-1:0] rd_ptr [0:NBANK-1];

    // An entry may be overwritten only once the slowest lane has passed it.
    // Reducing that minimum as a balanced tree rather than a linear scan keeps
    // it off the critical path: the write pointer depends on `full`, so a
    // chain of NBANK compare-selects here would set the cycle time.
    wire [PTR_WIDTH-1:0] min_l1 [0:NBANK/2-1];
    wire [PTR_WIDTH-1:0] min_l2 [0:NBANK/4-1];
    wire [PTR_WIDTH-1:0] slowest;
    genvar g;
    generate
        for (g = 0; g < NBANK/2; g = g + 1) begin : red1
            assign min_l1[g] = (rd_ptr[2*g] < rd_ptr[2*g+1]) ?
                               rd_ptr[2*g] : rd_ptr[2*g+1];
        end
        for (g = 0; g < NBANK/4; g = g + 1) begin : red2
            assign min_l2[g] = (min_l1[2*g] < min_l1[2*g+1]) ?
                               min_l1[2*g] : min_l1[2*g+1];
        end
    endgenerate
    assign slowest = (min_l2[0] < min_l2[1]) ? min_l2[0] : min_l2[1];
    assign full = win_valid[wr_ptr] && (wr_ptr == slowest);

    integer b;
    reg [PTR_WIDTH-1:0] pb;
    always @* begin
        lane_hit   = {NBANK{1'b0}};
        lane_raddr = {NBANK*PTR_WIDTH{1'b0}};
        for (b = 0; b < NBANK; b = b + 1) begin
            pb = rd_ptr[b];
            lane_raddr[PTR_WIDTH*b +: PTR_WIDTH] = pb;
            lane_hit[b] = lane_req[b] && win_valid[pb] &&
                          (win_idx[pb] == lane_idx[IDX_WIDTH*b +: IDX_WIDTH]);
        end
    end

    integer i;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wr_ptr    <= 0;
            win_valid <= 0;
            for (i = 0; i < NBANK; i = i + 1) rd_ptr[i] <= 0;
        end else begin
            if (push && !full) begin
                win_idx[wr_ptr]   <= push_idx;
                win_valid[wr_ptr] <= 1'b1;
                wr_ptr            <= wr_ptr + 1'b1;
            end
            for (i = 0; i < NBANK; i = i + 1)
                if (lane_hit[i]) rd_ptr[i] <= rd_ptr[i] + 1'b1;
        end
    end
endmodule


// ---------------------------------------------------------------------
// 2. unipim_dma: bitmap-driven fill address generator.
//
// Compressed weights are stored densely, so the k-th live block of a row
// sits at compacted offset k while its logical position is the k-th set
// bit of the bitmap. This walks the bitmap one live block per cycle and
// emits (logical index, compacted offset); cleared blocks cost no cycle
// and no transfer, which is where the bandwidth saving is realized.
// ---------------------------------------------------------------------
module unipim_dma #(
    parameter BLOCKS_PER_ROW = 32,
    parameter IDX_WIDTH      = 5,   // $clog2(BLOCKS_PER_ROW)
    parameter ADDR_WIDTH     = 16
)(
    input                       clk,
    input                       rst_n,

    input                       start,
    input  [BLOCKS_PER_ROW-1:0] bitmap,
    input  [ADDR_WIDTH-1:0]     row_base,

    output reg                  xfer_valid,
    output reg [IDX_WIDTH-1:0]  xfer_logical,   // position in the DRAM row
    output reg [ADDR_WIDTH-1:0] xfer_src,       // compacted source address
    output reg                  busy,
    output reg                  done
);
    reg [BLOCKS_PER_ROW-1:0] pending;
    reg [ADDR_WIDTH-1:0]     src_ptr;

    // find-first-one over the blocks still to be transferred
    integer j;
    reg [IDX_WIDTH-1:0] first_idx;
    reg                 any;
    always @* begin
        first_idx = {IDX_WIDTH{1'b0}};
        any       = 1'b0;
        for (j = BLOCKS_PER_ROW-1; j >= 0; j = j - 1)
            if (pending[j]) begin
                first_idx = j[IDX_WIDTH-1:0];
                any       = 1'b1;
            end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            pending    <= 0;
            src_ptr    <= 0;
            busy       <= 1'b0;
            done       <= 1'b0;
            xfer_valid <= 1'b0;
        end else begin
            done       <= 1'b0;
            xfer_valid <= 1'b0;
            if (start) begin
                pending <= bitmap;
                src_ptr <= row_base;
                busy    <= |bitmap;
                done    <= ~|bitmap;
            end else if (busy) begin
                if (any) begin
                    xfer_valid   <= 1'b1;
                    xfer_logical <= first_idx;
                    xfer_src     <= src_ptr;
                    src_ptr      <= src_ptr + 1'b1;
                    pending[first_idx] <= 1'b0;
                    if ((pending & ~(1 << first_idx)) == 0) begin
                        busy <= 1'b0;
                        done <= 1'b1;
                    end
                end else begin
                    busy <= 1'b0;
                    done <= 1'b1;
                end
            end
        end
    end
endmodule


// ---------------------------------------------------------------------
// 3. unipim_kvtable: per-row KV metadata.
//
// One entry per DRAM row: how many of its blocks are still live, and where
// the append tail sits. Eviction is a bitmap clear, so it only decrements a
// counter here; the scan nominates the row with the fewest live blocks as
// the next compaction victim, and a row that reaches zero is immediately
// reusable as a fresh append row.
//
// Both accesses are split across two cycles, because read-modify-write over
// a 64-entry file -- select, compare, subtract, then write back through the
// decoder -- does not fit one command slot. Neither is on the decode critical
// path: the scan is one row per cycle by construction, and eviction is
// scheduler-side. A bypass covers back-to-back evictions to the same row.
// ---------------------------------------------------------------------
module unipim_kvtable #(
    parameter NROW           = 64,
    parameter ROW_WIDTH      = 6,   // $clog2(NROW)
    parameter BLOCKS_PER_ROW = 32,
    parameter CNT_WIDTH      = 6    // 0..BLOCKS_PER_ROW
)(
    input                       clk,
    input                       rst_n,

    // append at tail
    input                       append,
    input  [ROW_WIDTH-1:0]      append_row,
    // logical eviction: bitmap cleared, live count drops
    input                       evict,
    input  [ROW_WIDTH-1:0]      evict_row,
    input  [CNT_WIDTH-1:0]      evict_cnt,

    output reg [ROW_WIDTH-1:0]  victim_row,     // fewest live blocks
    output reg [CNT_WIDTH-1:0]  victim_live,
    output reg                  victim_valid,   // below compaction threshold
    input  [CNT_WIDTH-1:0]      threshold,

    input  [ROW_WIDTH-1:0]      rd_row,
    output [CNT_WIDTH-1:0]      rd_live,
    output [CNT_WIDTH-1:0]      rd_tail
);
    reg [CNT_WIDTH-1:0] live [0:NROW-1];
    reg [CNT_WIDTH-1:0] tail [0:NROW-1];

    assign rd_live = live[rd_row];
    assign rd_tail = tail[rd_row];

    // ---- eviction, stage 1: select ------------------------------------
    reg                 ev_q;
    reg [ROW_WIDTH-1:0] ev_row_q;
    reg [CNT_WIDTH-1:0] ev_cnt_q, ev_live_q;

    // bypass: an eviction landing on the row still in flight must see the
    // value stage 2 is about to write, not the stale file contents
    wire [CNT_WIDTH-1:0] ev_sub  = (ev_live_q >= ev_cnt_q) ?
                                   (ev_live_q - ev_cnt_q) : {CNT_WIDTH{1'b0}};
    wire                 ev_fwd  = ev_q && evict && (evict_row == ev_row_q);
    wire [CNT_WIDTH-1:0] ev_read = ev_fwd ? ev_sub : live[evict_row];

    // ---- min-live scan, one row per cycle ------------------------------
    reg [ROW_WIDTH-1:0] scan_ptr;
    reg [ROW_WIDTH-1:0] best_row;
    reg [CNT_WIDTH-1:0] best_live;
    reg [ROW_WIDTH-1:0] scan_q;      // row whose count was selected last cycle
    reg [CNT_WIDTH-1:0] scan_live_q;

    integer i;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            scan_ptr     <= 0;
            scan_q       <= 0;
            scan_live_q  <= 0;
            best_row     <= 0;
            best_live    <= {CNT_WIDTH{1'b1}};
            victim_valid <= 1'b0;
            victim_row   <= 0;
            victim_live  <= 0;
            ev_q         <= 1'b0;
            ev_row_q     <= 0;
            ev_cnt_q     <= 0;
            ev_live_q    <= 0;
            for (i = 0; i < NROW; i = i + 1) begin
                live[i] <= 0;
                tail[i] <= 0;
            end
        end else begin
            if (append) begin
                live[append_row] <= live[append_row] + 1'b1;
                tail[append_row] <= tail[append_row] + 1'b1;
            end

            // eviction stage 1 -> 2
            ev_q      <= evict;
            ev_row_q  <= evict_row;
            ev_cnt_q  <= evict_cnt;
            ev_live_q <= ev_read;
            if (ev_q)
                live[ev_row_q] <= ev_sub;

            // scan stage 1: select; stage 2: compare against the best so far
            scan_q      <= scan_ptr;
            scan_live_q <= live[scan_ptr];
            scan_ptr    <= scan_ptr + 1'b1;

            if (scan_live_q != 0 && scan_live_q < best_live) begin
                best_live <= scan_live_q;
                best_row  <= scan_q;
            end
            if (scan_q == {ROW_WIDTH{1'b1}}) begin
                victim_row   <= best_row;
                victim_live  <= best_live;
                victim_valid <= (best_live != 0) && (best_live < threshold);
                best_live    <= {CNT_WIDTH{1'b1}};
            end
        end
    end
endmodule


// ---------------------------------------------------------------------
// 4. unipim_compactor: lazy compaction sequencer.
//
// Compaction is off the critical path: when the nominated victim row is
// below threshold, its surviving blocks are moved into the current append
// row a few at a time, bounded by a per-invocation move budget so the
// sequencer never blocks decode. When the last live block leaves, the row
// is released and becomes a fresh append row.
// ---------------------------------------------------------------------
module unipim_compactor #(
    parameter BLOCKS_PER_ROW = 32,
    parameter IDX_WIDTH      = 5,
    parameter ROW_WIDTH      = 6,
    parameter BUDGET_WIDTH   = 4
)(
    input                          clk,
    input                          rst_n,

    input                          kick,
    input  [ROW_WIDTH-1:0]         victim_row,
    input  [BLOCKS_PER_ROW-1:0]    victim_bitmap,
    input  [ROW_WIDTH-1:0]         append_row,
    input  [IDX_WIDTH-1:0]         append_tail,
    input  [BUDGET_WIDTH-1:0]      budget,

    output reg                     move_valid,
    output reg [ROW_WIDTH-1:0]     move_src_row,
    output reg [IDX_WIDTH-1:0]     move_src_blk,
    output reg [ROW_WIDTH-1:0]     move_dst_row,
    output reg [IDX_WIDTH-1:0]     move_dst_blk,
    output reg                     row_released,
    output reg                     busy
);
    localparam S_IDLE = 2'd0, S_MOVE = 2'd1, S_DONE = 2'd2;
    reg [1:0]                  state;
    reg [BLOCKS_PER_ROW-1:0]   remain;
    reg [IDX_WIDTH-1:0]        dst_blk;
    reg [BUDGET_WIDTH-1:0]     left;

    integer j;
    reg [IDX_WIDTH-1:0] next_blk;
    reg                 any;
    always @* begin
        next_blk = {IDX_WIDTH{1'b0}};
        any      = 1'b0;
        for (j = BLOCKS_PER_ROW-1; j >= 0; j = j - 1)
            if (remain[j]) begin
                next_blk = j[IDX_WIDTH-1:0];
                any      = 1'b1;
            end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state        <= S_IDLE;
            remain       <= 0;
            busy         <= 1'b0;
            move_valid   <= 1'b0;
            row_released <= 1'b0;
        end else begin
            move_valid   <= 1'b0;
            row_released <= 1'b0;
            case (state)
                S_IDLE: if (kick) begin
                    remain  <= victim_bitmap;
                    dst_blk <= append_tail;
                    left    <= budget;
                    busy    <= 1'b1;
                    state   <= |victim_bitmap ? S_MOVE : S_DONE;
                end
                S_MOVE: begin
                    if (!any) state <= S_DONE;
                    else if (left == 0) begin        // yield, resume later
                        busy  <= 1'b0;
                        state <= S_IDLE;
                    end else begin
                        move_valid   <= 1'b1;
                        move_src_row <= victim_row;
                        move_src_blk <= next_blk;
                        move_dst_row <= append_row;
                        move_dst_blk <= dst_blk;
                        remain[next_blk] <= 1'b0;
                        dst_blk <= dst_blk + 1'b1;
                        left    <= left - 1'b1;
                        if ((remain & ~(1 << next_blk)) == 0) state <= S_DONE;
                    end
                end
                S_DONE: begin
                    row_released <= 1'b1;
                    busy         <= 1'b0;
                    state        <= S_IDLE;
                end
                default: state <= S_IDLE;
            endcase
        end
    end
endmodule


// ---------------------------------------------------------------------
// Synthesis top: one instance of each module so the area report breaks
// down per module. Ports are flattened to keep the boundary from being
// optimized away.
// ---------------------------------------------------------------------
module unipim_top (
    input          clk,
    input          rst_n,

    input          w_push,
    input  [11:0]  w_push_idx,
    input  [255:0] w_push_data,
    output         w_full,
    input  [7:0]   w_lane_req,
    input  [95:0]  w_lane_idx,
    output [7:0]   w_lane_hit,
    output [2047:0] w_lane_data,

    input          d_start,
    input  [31:0]  d_bitmap,
    input  [15:0]  d_row_base,
    output         d_xfer_valid,
    output [4:0]   d_xfer_logical,
    output [15:0]  d_xfer_src,
    output         d_busy,
    output         d_done,

    input          k_append,
    input  [5:0]   k_append_row,
    input          k_evict,
    input  [5:0]   k_evict_row,
    input  [5:0]   k_evict_cnt,
    input  [5:0]   k_threshold,
    input  [5:0]   k_rd_row,
    output [5:0]   k_victim_row,
    output [5:0]   k_victim_live,
    output         k_victim_valid,
    output [5:0]   k_rd_live,
    output [5:0]   k_rd_tail,

    input          c_kick,
    input  [5:0]   c_victim_row,
    input  [31:0]  c_victim_bitmap,
    input  [5:0]   c_append_row,
    input  [4:0]   c_append_tail,
    input  [3:0]   c_budget,
    output         c_move_valid,
    output [5:0]   c_move_src_row,
    output [4:0]   c_move_src_blk,
    output [5:0]   c_move_dst_row,
    output [4:0]   c_move_dst_blk,
    output         c_row_released,
    output         c_busy
);
    unipim_window u_window (
        .clk(clk), .rst_n(rst_n),
        .push(w_push), .push_idx(w_push_idx), .push_data(w_push_data),
        .full(w_full),
        .lane_req(w_lane_req), .lane_idx(w_lane_idx),
        .lane_hit(w_lane_hit), .lane_data(w_lane_data)
    );

    unipim_dma u_dma (
        .clk(clk), .rst_n(rst_n),
        .start(d_start), .bitmap(d_bitmap), .row_base(d_row_base),
        .xfer_valid(d_xfer_valid), .xfer_logical(d_xfer_logical),
        .xfer_src(d_xfer_src), .busy(d_busy), .done(d_done)
    );

    unipim_kvtable u_kvtable (
        .clk(clk), .rst_n(rst_n),
        .append(k_append), .append_row(k_append_row),
        .evict(k_evict), .evict_row(k_evict_row), .evict_cnt(k_evict_cnt),
        .victim_row(k_victim_row), .victim_live(k_victim_live),
        .victim_valid(k_victim_valid), .threshold(k_threshold),
        .rd_row(k_rd_row), .rd_live(k_rd_live), .rd_tail(k_rd_tail)
    );

    unipim_compactor u_compactor (
        .clk(clk), .rst_n(rst_n),
        .kick(c_kick), .victim_row(c_victim_row),
        .victim_bitmap(c_victim_bitmap), .append_row(c_append_row),
        .append_tail(c_append_tail), .budget(c_budget),
        .move_valid(c_move_valid), .move_src_row(c_move_src_row),
        .move_src_blk(c_move_src_blk), .move_dst_row(c_move_dst_row),
        .move_dst_blk(c_move_dst_blk), .row_released(c_row_released),
        .busy(c_busy)
    );
endmodule
