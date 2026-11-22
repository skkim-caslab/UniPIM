// Block-size study (Fig. 10): the stream_pe execution slice generalized
// from 32 B / paired 16 B blocks to BLOCK_BYTES = 1, 2, 4, 8, 16, 32.
// Reference cost model of one bank's execution slice, not a full PIM.
//
// One 32 B weight beat carries K = 32/BLOCK_BYTES retained blocks; the 32 INT8
// MAC lanes split into K sub-lanes of BLOCK_BYTES lanes, each with its own
// operand selection and output row.  The PE takes the first K retained blocks
// of its traversal order (columns oldest first, rows ascending within a
// column) from a queue of NS = max(2, K) segment slots, so the blocks of one
// beat may come from up to K different columns.  Blocks of one beat that hit
// the same output row are summed before the single accumulator update.
//
// Segment stream: one segment per logical column, nondecreasing, carrying its
// 32-bit row mask, the 32 B broadcast word that holds its operand and the
// operand's position in that word (seg_part, BLOCK_BYTES-byte units; the K
// columns of a word share it).  A slot keeps only its column's operand.
// Empty segments are discarded; seg_last also closes the stream when empty.
// Block stream: column-major retained blocks packed K per beat, the final beat
// zero-padded.  valid/ready transfer at a rising edge.  Unlike stream_pe, a
// segment may be accepted on the edge that consumes a beat (the freed slots
// are refilled at once if the pre-edge queue was not full). seg_ready uses
// pre-edge count < NS: a full queue cannot accept on its consuming edge.
// Overlap avoids alternating ingress/compute for non-full queues at small b.
// Dense layers use all-ones masks on the same path (paper Sec. IV).
module stream_pe_gran #(parameter BLOCK_BYTES=32)(
 input clk, rst_n,
 input seg_valid, output seg_ready,
 input [31:0] seg_mask, input [255:0] seg_word, input [4:0] seg_part, input seg_last,
 input block_valid, output block_ready,
 input [255:0] weights,
 input [4:0] drain_addr, output [31:0] drain_data,
 output reg done
);
 localparam K  = 32/BLOCK_BYTES;
 localparam NS = (K < 2) ? 2 : K;
 localparam XB = 8*BLOCK_BYTES;
 localparam PW = 11;                  // prefix counts up to 32*NS <= 1024

 reg [32*NS-1:0] mq;                  // slot row masks, slot 0 oldest
 reg [XB*NS-1:0] xq;                  // slot operands
 reg [NS-1:0]    lq;                  // slot carries the stream's last segment
 reg [6:0]       count;
 reg             ended;
 reg [31:0]      acc [0:31];
 integer r, s, i, j, t, e2, ra, ja, sr, ir, sn, sp, ip;

 // retained blocks per slot and their prefix sums
 reg [PW*(NS+1)-1:0] pre;
 reg [5:0]  pc;
 reg [31:0] pm;
 reg [PW-1:0] total;
 always @* begin
  pre = 0;
  for (sp = 0; sp < NS; sp = sp + 1) begin
   pm = mq[32*sp +: 32];
   pc = 0;
   for (ip = 0; ip < 32; ip = ip + 1) pc = pc + pm[ip];
   pre[PW*(sp+1) +: PW] = pre[PW*sp +: PW] + pc;
  end
  total = pre[PW*NS +: PW];
 end

 // the K picks of this beat: slot, row and partial product of each sub-lane
 reg [K-1:0]    pv;
 reg [5*K-1:0]  prow;
 reg [32*K-1:0] psum;
 reg [7:0]      sj;
 reg [PW-1:0]   kj;
 reg [5:0]      cc;
 reg [4:0]      r5;
 reg [31:0]     msel;
 reg [XB-1:0]   xsel;
 reg signed [7:0]  w8, x8;
 reg signed [15:0] prod;
 reg signed [31:0] ps;
 always @* begin
  for (j = 0; j < K; j = j + 1) begin
   pv[j] = (j < total);
   sj = 0;
   for (s = 0; s < NS; s = s + 1) if (pre[PW*(s+1) +: PW] <= j) sj = sj + 1;
   kj = 0; msel = 0; xsel = 0;
   for (s = 0; s < NS; s = s + 1)
    if (sj == s) begin kj = j - pre[PW*s +: PW]; msel = mq[32*s +: 32]; xsel = xq[XB*s +: XB]; end
   cc = 0; r5 = 0;
   for (i = 0; i < 32; i = i + 1) begin
    if (msel[i] && cc == kj) r5 = i;
    cc = cc + msel[i];
   end
   prow[5*j +: 5] = r5;
   ps = 0;
   for (t = 0; t < BLOCK_BYTES; t = t + 1) begin
    w8 = weights[XB*j + 8*t +: 8];
    x8 = xsel[8*t +: 8];
    prod = w8 * x8;
    ps = ps + prod;
   end
   psum[32*j +: 32] = ps;
  end
 end

 // per-row sum of the beat's products (blocks of one beat may share a row)
 reg [32*32-1:0] addv;
 reg [31:0] add;
 always @* begin
  for (ra = 0; ra < 32; ra = ra + 1) begin
   add = 0;
   for (ja = 0; ja < K; ja = ja + 1)
    if (pv[ja] && prow[5*ja +: 5] == ra) add = add + psum[32*ja +: 32];
   addv[32*ra +: 32] = add;
  end
 end

 // masks after the beat: slot s gives up its first min(cnt_s, K - pre_s) blocks
 reg [32*NS-1:0] mrem;
 reg [PW-1:0] nn;
 reg [6:0] e;
 reg [31:0] rm;
 reg [5:0] rc;
 always @* begin
  e = 0;
  for (sr = 0; sr < NS; sr = sr + 1) begin
   rm = mq[32*sr +: 32];
   nn = (pre[PW*sr +: PW] >= K) ? 0 : K - pre[PW*sr +: PW];
   rc = 0;
   for (ir = 0; ir < 32; ir = ir + 1)
    if (rm[ir]) begin
     if (rc < nn) rm[ir] = 1'b0;
     rc = rc + 1;
    end
   mrem[32*sr +: 32] = rm;
   if (sr < count && rm == 0) e = e + 1;   // consumption is a prefix of the queue
  end
 end

 assign block_ready = (count != 0) && (total >= K || (|lq) || ended) && !done;
 wire consume = block_valid && block_ready;
 assign seg_ready = (count < NS) && !done && !ended;
 wire accept = seg_valid && seg_ready;
 wire [255:0] xin_w = seg_word >> (XB * seg_part);
 wire [XB-1:0] xin = xin_w[XB-1:0];
 assign drain_data = acc[drain_addr];

 // next queue: drop the e emptied slots, then append an accepted nonempty segment
 reg [32*NS-1:0] mn;
 reg [XB*NS-1:0] xn;
 reg [NS-1:0]    ln;
 reg [6:0]       cn;
 always @* begin
  mn = mq; xn = xq; ln = lq; cn = count;
  if (consume) begin
   mn = 0; xn = 0; ln = 0;
   for (sn = 0; sn < NS; sn = sn + 1)
    for (e2 = 0; e2 <= NS; e2 = e2 + 1)
     if (e == e2 && sn + e2 < NS) begin
      mn[32*sn +: 32] = mrem[32*(sn+e2) +: 32];
      xn[XB*sn +: XB] = xq[XB*(sn+e2) +: XB];
      ln[sn]          = lq[sn+e2];
     end
   cn = count - e;
  end
  if (accept && seg_mask != 0) begin
   for (sn = 0; sn < NS; sn = sn + 1)
    if (cn == sn) begin
     mn[32*sn +: 32] = seg_mask;
     xn[XB*sn +: XB] = xin;
     ln[sn]          = seg_last;
    end
   cn = cn + 1;
  end
 end
 wire ended_n = ended | (accept & seg_last);

 always @(posedge clk or negedge rst_n) begin
  if (!rst_n) begin
   mq <= 0; xq <= 0; lq <= 0; count <= 0; ended <= 0; done <= 0;
   for (r = 0; r < 32; r = r + 1) acc[r] <= 0;
  end else begin
   mq <= mn; xq <= xn; lq <= ln; count <= cn; ended <= ended_n;
   if (ended_n && cn == 0) done <= 1'b1;
   if (consume)
    for (r = 0; r < 32; r = r + 1) acc[r] <= acc[r] + addv[32*r +: 32];
  end
 end
endmodule
