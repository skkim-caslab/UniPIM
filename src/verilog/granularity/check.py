#!/usr/bin/env python3
"""Independent arithmetic oracle for stream_pe_gran at every block size.

For BLOCK_BYTES b in {1, 2, 4, 8, 16, 32} (K = 32/b blocks per 32 B beat):
random, structured, all-ones (dense) and empty column masks; column c takes its
operand from bytes [b*(c%K), b*(c%K)+b) of broadcast word c//K; retained blocks
are packed K per beat in column-major order.  Integer dot products give the
expected 32 accumulators; random valid gaps exercise backpressure.  Reports the
cycle count against the ideal ceil(blocks/K) beats.
  python3 check.py --output DIR [--sizes 1,2,4,8,16,32]
"""
import argparse, pathlib, random, subprocess, math

def hexword(xs):
    return ''.join(f'{v&255:02x}' for v in reversed(xs))

def run(root, name, b, seed, kind):
    K = 32 // b
    rng = random.Random(seed * 131 + b)
    if kind == 'empty':
        masks = [0] * 5
    elif kind == 'dense':
        masks = [0xffffffff] * 24
    else:
        masks = [1, 1, 0, 0x80000000, 3, 0xffffffff, 0, 0x80000001, 1 << 31]
        masks += [rng.getrandbits(32) if i % 3 else 1 << rng.randrange(32) for i in range(35)]
        masks += [0, 0]
    nw = (len(masks) + K - 1) // K
    words = [[rng.randrange(-127, 128) for _ in range(32)] for _ in range(nw)]
    expected = [0] * 32
    blocks = []
    for col, mask in enumerate(masks):
        x = words[col // K][b * (col % K): b * (col % K) + b]
        for row in range(32):
            if not mask >> row & 1:
                continue
            w = [rng.randrange(-127, 128) for _ in range(b)]
            expected[row] = (expected[row] + sum(p * q for p, q in zip(w, x))) & 0xffffffff
            blocks.append(w)
    beats = []
    for i in range(0, len(blocks), K):
        beat = sum(blocks[i:i + K], [])
        beats.append(beat + [0] * (32 - len(beat)))
    d = root / name; d.mkdir(parents=True, exist_ok=True)
    (d / 'masks.hex').write_text('\n'.join(f'{m:08x}' for m in masks) + '\n')
    (d / 'words.hex').write_text('\n'.join(hexword(words[c // K]) for c in range(len(masks))) + '\n')
    (d / 'beats.hex').write_text('\n'.join(map(hexword, beats or [[0] * 32])) + '\n')
    (d / 'gold.hex').write_text('\n'.join(f'{m:08x}' for m in expected) + '\n')
    nm, nb = len(masks), len(beats)
    gaps = kind != 'dense'      # dense: no source gaps, so cycles measure the PE alone
    tb = f'''`timescale 1ns/1ps
module tb;
 reg clk=0; always #5 clk=~clk;
 reg rst_n=1,sv=0,bv=0,last=0;
 reg [31:0] mask=0; reg [255:0] word=0,weight=0; reg [4:0] part=0;
 reg [4:0] addr=0;
 wire sr,br,done; wire [31:0] data;
 reg [31:0] masks[0:{nm-1}],gold[0:31];
 reg [255:0] words[0:{nm-1}],beats[0:{max(1, nb)-1}];
 integer si=0,bi=0,cycle=0,j;
 stream_pe_gran #(.BLOCK_BYTES({b})) dut(
 .clk(clk),.rst_n(rst_n),.seg_valid(sv),.seg_ready(sr),.seg_mask(mask),
 .seg_word(word),.seg_part(part),.seg_last(last),.block_valid(bv),
 .block_ready(br),.weights(weight),.drain_addr(addr),.drain_data(data),.done(done));
 initial begin
  $readmemh("masks.hex",masks); $readmemh("words.hex",words);
  $readmemh("beats.hex",beats); $readmemh("gold.hex",gold);
  #1 rst_n=0; #1 rst_n=1;
  while(!done && cycle<50000) begin
   @(negedge clk);
   sv=(si<{nm}) && ({int(not gaps)} || cycle%5!=1);
   bv=(bi<{nb}) && ({int(not gaps)} || cycle%7!=2);
   if(si<{nm}) begin mask=masks[si];word=words[si];part=si%{K};last=si=={nm-1};end
   if(bi<{nb}) weight=beats[bi];
   @(posedge clk);
   if(sv && sr) si=si+1;
   if(bv && br) bi=bi+1;
   #1 cycle=cycle+1;
  end
  if(!done || si!={nm} || bi!={nb}) $fatal(1,"stream incomplete si=%0d bi=%0d done=%0d",si,bi,done);
  sv=0;bv=0;
  for(j=0;j<32;j=j+1) begin
   addr=j; #1;
   if(data!==gold[j]) $fatal(1,"row %0d expected %h got %h",j,gold[j],data);
  end
  $display("PASS {name}: K={K} segments=%0d blocks={len(blocks)} beats=%0d ideal={math.ceil(len(blocks) / K)} cycles=%0d",si,bi,cycle);
  $finish;
 end
endmodule
'''
    (d / 'tb.v').write_text(tb)
    src = pathlib.Path(__file__).resolve().parent / 'stream_pe_gran.v'
    subprocess.run(['iverilog', '-g2005', '-s', 'tb', '-o', str(d / 'test'), str(d / 'tb.v'), str(src)], check=True)
    out = subprocess.run(['vvp', str(d / 'test')], cwd=d, check=True, capture_output=True, text=True).stdout
    line = [l for l in out.splitlines() if l.startswith('PASS')]
    if not line:
        raise SystemExit(f'FAIL {name}\n{out}')
    print(line[0], flush=True)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=pathlib.Path, required=True)
    ap.add_argument('--sizes', default='1,2,4,8,16,32')
    a = ap.parse_args()
    root = a.output.resolve()
    for b in [int(x) for x in a.sizes.split(',')]:
        for seed in [7, 19, 103]:
            run(root, f'b{b}_rand_seed{seed}', b, seed, 'rand')
        run(root, f'b{b}_dense', b, 7, 'dense')
        run(root, f'b{b}_empty', b, 7, 'empty')
