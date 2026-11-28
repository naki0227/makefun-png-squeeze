// Optimal-parsing deflate (zopfli-style), written from the algorithm's
// description: hash-chain LZ77 match finding, forward dynamic-programming
// parse with a Huffman cost model (fixed costs, then one refinement round
// with dynamic code lengths), length-limited Huffman codes via the
// boundary package-merge algorithm, per-block choice of dynamic / fixed /
// stored encoding. Deterministic: fixed iteration counts, no clock.
import { inflateSync } from 'node:zlib';

// ---- deflate tables (RFC 1951) ----
const LEN_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];
// length symbol (257..285) and extra bits for a match length
const LEN_SYM = new Uint16Array(259);
const LEN_SYM_EXTRA = new Uint8Array(259);
for (let s = 0; s < 29; s++) {
  const max = s === 28 ? 258 : LEN_BASE[s + 1] - 1;
  for (let l = LEN_BASE[s]; l <= max; l++) { LEN_SYM[l] = 257 + s; LEN_SYM_EXTRA[l] = LEN_EXTRA[s]; }
}
// distance symbol (0..29) and extra bits for a distance
const DIST_SYM = new Uint8Array(32769);
const DIST_SYM_EXTRA = new Uint8Array(32769);
for (let s = 0; s < 30; s++) {
  const max = s === 29 ? 32768 : DIST_BASE[s + 1] - 1;
  for (let d = DIST_BASE[s]; d <= max; d++) { DIST_SYM[d] = s; DIST_SYM_EXTRA[d] = DIST_EXTRA[s]; }
}
// fixed Huffman code lengths
const FIXED_LIT_LEN = new Uint8Array(288);
for (let i = 0; i < 288; i++) FIXED_LIT_LEN[i] = i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8;
// match lengths tried by the DP: every length-symbol boundary up to 32,
// plus the match's own full length
const BOUNDARY_LENS = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31];
// code-length-code symbol order for dynamic headers
const CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

// ---- length-limited Huffman code lengths (boundary package-merge) ----
function lengthLimitedCodeLengths(freq, maxBits) {
  const n = freq.length;
  const bitlengths = new Uint8Array(n);
  const leaves = [];
  for (let i = 0; i < n; i++) if (freq[i] > 0) leaves.push({ weight: freq[i], count: i });
  const numsymbols = leaves.length;
  if (numsymbols === 0) return bitlengths;
  if (numsymbols === 1) { bitlengths[leaves[0].count] = 1; return bitlengths; }
  if (numsymbols === 2) { bitlengths[leaves[0].count] = 1; bitlengths[leaves[1].count] = 1; return bitlengths; }
  if ((1 << maxBits) < numsymbols) throw new Error('too many symbols for maxbits');
  leaves.sort((a, b) => (a.weight - b.weight) || (a.count - b.count));
  let mb = maxBits;
  if (numsymbols - 1 < mb) mb = numsymbols - 1;
  const lists = [];
  const mk = (weight, count, tail) => ({ weight, count, tail });
  const node0 = mk(leaves[0].weight, 1, null);
  const node1 = mk(leaves[1].weight, 2, null);
  for (let i = 0; i < mb; i++) lists.push([node0, node1]);
  function boundaryPM(index) {
    const lastcount = lists[index][1].count;
    if (index === 0 && lastcount >= numsymbols) return;
    const oldchain = lists[index][1];
    const newchain = mk(0, 0, null);
    lists[index][0] = oldchain;
    lists[index][1] = newchain;
    if (index === 0) {
      newchain.weight = leaves[lastcount].weight;
      newchain.count = lastcount + 1;
      newchain.tail = null;
    } else {
      const sum = lists[index - 1][0].weight + lists[index - 1][1].weight;
      if (lastcount < numsymbols && sum > leaves[lastcount].weight) {
        newchain.weight = leaves[lastcount].weight;
        newchain.count = lastcount + 1;
        newchain.tail = oldchain.tail;
      } else {
        newchain.weight = sum;
        newchain.count = lastcount;
        newchain.tail = lists[index - 1][1];
        boundaryPM(index - 1);
        boundaryPM(index - 1);
      }
    }
  }
  function boundaryPMFinal(index) {
    const lastcount = lists[index][1].count;
    const sum = lists[index - 1][0].weight + lists[index - 1][1].weight;
    if (lastcount < numsymbols && sum > leaves[lastcount].weight) {
      lists[index][1] = mk(0, lastcount + 1, lists[index][1].tail);
    } else {
      lists[index][1].tail = lists[index - 1][1];
    }
  }
  const runs = 2 * numsymbols - 4;
  for (let i = 0; i < runs - 1; i++) boundaryPM(mb - 1);
  boundaryPMFinal(mb - 1);
  const chain = [];
  for (let node = lists[mb - 1][1]; node; node = node.tail) chain.push(node.count);
  // C fills counts[15], counts[14], ... from the chain head, so reverse.
  const counts = chain.slice().reverse();
  const m = counts.length;
  let ptr = m - 1, value = 1, val = counts[m - 1];
  while (ptr >= 0) {
    const prev = ptr - 1 >= 0 ? counts[ptr - 1] : 0;
    for (; val > prev; val--) bitlengths[leaves[val - 1].count] = value;
    ptr--;
    value++;
  }
  return bitlengths;
}

// ---- canonical Huffman codes from lengths ----
function canonicalCodes(lengths) {
  let maxLen = 0;
  for (const l of lengths) if (l > maxLen) maxLen = l;
  const blCount = new Array(maxLen + 1).fill(0);
  for (const l of lengths) if (l) blCount[l]++;
  const nextCode = new Array(maxLen + 1).fill(0);
  for (let b = 1; b <= maxLen; b++) nextCode[b] = (nextCode[b - 1] + blCount[b - 1]) << 1;
  const codes = new Uint32Array(lengths.length);
  const rev = new Uint32Array(lengths.length);
  for (let i = 0; i < lengths.length; i++) {
    if (!lengths[i]) continue;
    const c = nextCode[lengths[i]]++;
    codes[i] = c;
    let r = 0;
    for (let b = 0; b < lengths[i]; b++) r = (r << 1) | ((c >> b) & 1);
    rev[i] = r;
  }
  return { codes, rev };
}

// ---- bit writer (LSB-first) ----
class BitWriter {
  constructor(cap) {
    this.buf = new Uint8Array(cap);
    this.pos = 0;
    this.bitbuf = 0;
    this.bitcnt = 0;
  }
  write(bits, len) {
    this.bitbuf |= (bits & ((1 << len) - 1)) << this.bitcnt;
    this.bitcnt += len;
    while (this.bitcnt >= 8) {
      this.buf[this.pos++] = this.bitbuf & 255;
      this.bitbuf >>>= 8;
      this.bitcnt -= 8;
    }
  }
  align() {
    if (this.bitcnt > 0) {
      this.buf[this.pos++] = this.bitbuf & 255;
      this.bitbuf = 0;
      this.bitcnt = 0;
    }
  }
  /** Bit length written so far (before any align). */
  get bitLength() {
    return this.pos * 8 + this.bitcnt;
  }
  /** Append the first `bitLen` bits of `src` (a BitWriter) to this writer. */
  appendBits(src, bitLen) {
    const fullBytes = Math.floor(bitLen / 8);
    const remBits = bitLen % 8;
    if (this.bitcnt === 0) {
      this.buf.set(src.buf.subarray(0, fullBytes), this.pos);
      this.pos += fullBytes;
    } else {
      for (let i = 0; i < fullBytes; i++) this.write(src.buf[i], 8);
    }
    if (remBits) {
      // the trailing partial byte lives in src.bitbuf when it is the
      // writer's pending bits, else in src.buf[fullBytes]
      const rem = fullBytes < src.pos ? src.buf[fullBytes] : src.bitbuf;
      this.write(rem & ((1 << remBits) - 1), remBits);
    }
  }
}

function adler32(data) {
  let a = 1, b = 0;
  for (let i = 0; i < data.length;) {
    const end = Math.min(data.length, i + 5552);
    for (; i < end; i++) { a += data[i]; b += a; }
    a %= 65521; b %= 65521;
  }
  return ((b << 16) | a) >>> 0;
}

// ---- LZ77 match finding (hash chains) ----
const HASH_BITS = 17;
const HASH_SIZE = 1 << HASH_BITS;
const HASH_MASK = HASH_SIZE - 1;
const MAX_CHAIN = 192;
const GOOD_ENOUGH = 258;
function findMatches(data) {
  const n = data.length;
  const lens = new Uint16Array(n);
  const dists = new Uint16Array(n);
  const head = new Int32Array(HASH_SIZE).fill(-1);
  const prev = new Int32Array(n);
  for (let i = 0; i + 2 < n; i++) {
    const h = ((((data[i] * 257 + data[i + 1]) * 257 + data[i + 2]) * 2654435761) >>> (32 - HASH_BITS)) & HASH_MASK;
    const maxLen = Math.min(258, n - i);
    let bestLen = 2, bestDist = 0;
    let j = head[h];
    let chain = 0;
    while (j >= 0 && chain < MAX_CHAIN) {
      const dist = i - j;
      if (dist > 32768) break;
      if (dist > 0 && data[j + bestLen] === data[i + bestLen]) {
        let len = 0;
        while (len < maxLen && data[j + len] === data[i + len]) len++;
        if (len > bestLen) {
          bestLen = len;
          bestDist = dist;
          if (len >= GOOD_ENOUGH) break;
        }
      }
      j = prev[j];
      chain++;
    }
    if (bestLen >= 3) { lens[i] = bestLen; dists[i] = bestDist; }
    prev[i] = head[h];
    head[h] = i;
  }
  return { lens, dists };
}

// ---- cost tables from code lengths ----
function costTables(litLen, distLen) {
  const litCost = new Float64Array(256);
  for (let i = 0; i < 256; i++) litCost[i] = litLen[i];
  const lenCost = new Float64Array(259);
  for (let l = 3; l <= 258; l++) lenCost[l] = litLen[LEN_SYM[l]] + LEN_SYM_EXTRA[l];
  const distCost = new Float64Array(32769);
  for (let d = 1; d <= 32768; d++) distCost[d] = distLen[DIST_SYM[d]] + DIST_SYM_EXTRA[d];
  return { litCost, lenCost, distCost };
}

// ---- forward DP parse ----
function parse(data, lens, dists, litCost, lenCost, distCost) {
  const n = data.length;
  const cost = new Float64Array(n + 1);
  cost.fill(Infinity);
  cost[0] = 0;
  const prevLen = new Uint16Array(n + 1);
  const prevDist = new Uint16Array(n + 1);
  for (let i = 0; i < n; i++) {
    const ci = cost[i];
    const cl = ci + litCost[data[i]];
    if (cl < cost[i + 1]) { cost[i + 1] = cl; prevLen[i + 1] = 1; prevDist[i + 1] = 0; }
    const ml = lens[i];
    if (ml >= 3) {
      const base = ci + distCost[dists[i]];
      for (let k = 0; k < BOUNDARY_LENS.length; k++) {
        const L = BOUNDARY_LENS[k];
        if (L > ml) break;
        const c = base + lenCost[L];
        if (c < cost[i + L]) { cost[i + L] = c; prevLen[i + L] = L; prevDist[i + L] = dists[i]; }
      }
      if (ml > BOUNDARY_LENS[BOUNDARY_LENS.length - 1]) {
        const c = base + lenCost[ml];
        if (c < cost[i + ml]) { cost[i + ml] = c; prevLen[i + ml] = ml; prevDist[i + ml] = dists[i]; }
      }
    }
  }
  return { prevLen, prevDist };
}

// ---- backtrack into op arrays (forward order) ----
function backtrack(data, prevLen, prevDist) {
  const n = data.length;
  const isMatch = [];
  const a = [];
  const b = [];
  let pos = n;
  while (pos > 0) {
    const L = prevLen[pos];
    const D = prevDist[pos];
    if (L === 1) { isMatch.push(0); a.push(data[pos - 1]); b.push(0); }
    else { isMatch.push(1); a.push(L); b.push(D); }
    pos -= L;
  }
  isMatch.reverse(); a.reverse(); b.reverse();
  return { isMatch, a, b };
}

// ---- count frequencies of an op range ----
function countFreq(ops, from, to) {
  const litFreq = new Float64Array(288);
  const distFreq = new Float64Array(30);
  for (let k = from; k < to; k++) {
    if (ops.isMatch[k] === 0) litFreq[ops.a[k]]++;
    else {
      litFreq[LEN_SYM[ops.a[k]]]++;
      distFreq[DIST_SYM[ops.b[k]]]++;
    }
  }
  litFreq[256]++; // end of block
  return { litFreq, distFreq };
}

// ---- RLE-encode a code-length sequence (for dynamic headers) ----
function rleLengths(lengths) {
  const out = []; // [symbol, extraValue, extraBits]
  let i = 0;
  while (i < lengths.length) {
    const v = lengths[i];
    let run = 1;
    while (i + run < lengths.length && lengths[i + run] === v) run++;
    if (v === 0) {
      let r = run;
      while (r >= 11) { const c = Math.min(r, 138); out.push([18, c - 11, 7]); r -= c; }
      if (r >= 3) { out.push([17, r - 3, 3]); r = 0; }
      while (r-- > 0) out.push([0, 0, 0]);
    } else {
      out.push([v, 0, 0]);
      let r = run - 1;
      while (r >= 3) { const c = Math.min(r, 6); out.push([16, c - 3, 2]); r -= c; }
      while (r-- > 0) out.push([v, 0, 0]);
    }
    i += run;
  }
  return out;
}

// ---- emit one block; returns bytes written (via writer) ----
function emitDynamicBlock(w, ops, from, to, last, litLen, distLen) {
  const { rev: litRev } = canonicalCodes(litLen);
  const { rev: distRev } = canonicalCodes(distLen);
  // trim HLIT / HDIST
  let hlit = 286;
  while (hlit > 257 && litLen[hlit - 1] === 0) hlit--;
  let hdist = 30;
  while (hdist > 1 && distLen[hdist - 1] === 0) hdist--;
  const allLens = new Uint8Array(hlit + hdist);
  allLens.set(litLen.subarray(0, hlit), 0);
  allLens.set(distLen.subarray(0, hdist), hlit);
  const rle = rleLengths(allLens);
  const clFreq = new Float64Array(19);
  for (const [s] of rle) clFreq[s]++;
  const clLen = lengthLimitedCodeLengths(clFreq, 7);
  const { rev: clRev } = canonicalCodes(clLen);
  let hclen = 19;
  while (hclen > 4 && clLen[CL_ORDER[hclen - 1]] === 0) hclen--;
  w.write(last ? 1 : 0, 1);
  w.write(2, 2); // dynamic
  w.write(hlit - 257, 5);
  w.write(hdist - 1, 5);
  w.write(hclen - 4, 4);
  for (let k = 0; k < hclen; k++) w.write(clLen[CL_ORDER[k]], 3);
  for (const [s, extra, bits] of rle) {
    w.write(clRev[s], clLen[s]);
    if (bits) w.write(extra, bits);
  }
  for (let k = from; k < to; k++) {
    if (ops.isMatch[k] === 0) {
      w.write(litRev[ops.a[k]], litLen[ops.a[k]]);
    } else {
      const L = ops.a[k], D = ops.b[k];
      const ls = LEN_SYM[L];
      w.write(litRev[ls], litLen[ls]);
      if (LEN_SYM_EXTRA[L]) w.write(L - LEN_BASE[ls - 257], LEN_SYM_EXTRA[L]);
      const ds = DIST_SYM[D];
      w.write(distRev[ds], distLen[ds]);
      if (DIST_SYM_EXTRA[D]) w.write(D - DIST_BASE[ds], DIST_SYM_EXTRA[D]);
    }
  }
  w.write(litRev[256], litLen[256]);
}

function emitFixedBlock(w, ops, from, to, last) {
  const { rev: litRev } = canonicalCodes(FIXED_LIT_LEN);
  const distLen = new Uint8Array(32).fill(5);
  const { rev: distRev } = canonicalCodes(distLen);
  w.write(last ? 1 : 0, 1);
  w.write(1, 2); // fixed
  for (let k = from; k < to; k++) {
    if (ops.isMatch[k] === 0) {
      w.write(litRev[ops.a[k]], FIXED_LIT_LEN[ops.a[k]]);
    } else {
      const L = ops.a[k], D = ops.b[k];
      const ls = LEN_SYM[L];
      w.write(litRev[ls], FIXED_LIT_LEN[ls]);
      if (LEN_SYM_EXTRA[L]) w.write(L - LEN_BASE[ls - 257], LEN_SYM_EXTRA[L]);
      const ds = DIST_SYM[D];
      w.write(distRev[ds], 5);
      if (DIST_SYM_EXTRA[D]) w.write(D - DIST_BASE[ds], DIST_SYM_EXTRA[D]);
    }
  }
  w.write(litRev[256], FIXED_LIT_LEN[256]);
}

// ---- main entry: optimal deflate -> zlib stream ----
const BLOCK_BYTES = 262144;
export function deflateOptimal(data) {
  const n = data.length;
  const { lens, dists } = findMatches(data);
  // pass 1: fixed costs
  let ct = costTables(FIXED_LIT_LEN, new Uint8Array(32).fill(5));
  let { prevLen, prevDist } = parse(data, lens, dists, ct.litCost, ct.lenCost, ct.distCost);
  let ops = backtrack(data, prevLen, prevDist);
  // passes 2-3: dynamic costs, refined each round
  for (let iter = 0; iter < 2; iter++) {
    const { litFreq, distFreq } = countFreq(ops, 0, ops.isMatch.length);
    const litLen = lengthLimitedCodeLengths(litFreq, 15);
    const distLen = lengthLimitedCodeLengths(distFreq, 15);
    if (distLen.every((v) => v === 0)) distLen[0] = 1;
    ct = costTables(litLen, distLen);
    ({ prevLen, prevDist } = parse(data, lens, dists, ct.litCost, ct.lenCost, ct.distCost));
    ops = backtrack(data, prevLen, prevDist);
  }
  // split ops into blocks of ~BLOCK_BYTES input bytes
  const blocks = [];
  let start = 0, bytes = 0;
  for (let k = 0; k < ops.isMatch.length; k++) {
    bytes += ops.isMatch[k] === 0 ? 1 : ops.a[k];
    if (bytes >= BLOCK_BYTES && k + 1 < ops.isMatch.length) {
      blocks.push([start, k + 1]);
      start = k + 1;
      bytes = 0;
    }
  }
  blocks.push([start, ops.isMatch.length]);
  // emit into one continuous bit stream: choose dynamic vs fixed per block
  // by bit length, appending the winner's bits (blocks are not byte aligned)
  const cap = n + 65536;
  const out = new BitWriter(cap + 16);
  out.write(0x78, 8);
  out.write(0x9c, 8);
  for (let bi = 0; bi < blocks.length; bi++) {
    const [from, to] = blocks[bi];
    const last = bi === blocks.length - 1;
    const { litFreq, distFreq } = countFreq(ops, from, to);
    const litLen = lengthLimitedCodeLengths(litFreq, 15);
    const distLen = lengthLimitedCodeLengths(distFreq, 15);
    if (distLen.every((v) => v === 0)) distLen[0] = 1;
    const wDyn = new BitWriter(cap);
    emitDynamicBlock(wDyn, ops, from, to, last, litLen, distLen);
    const wFix = new BitWriter(cap);
    emitFixedBlock(wFix, ops, from, to, last);
    if (wDyn.bitLength <= wFix.bitLength) out.appendBits(wDyn, wDyn.bitLength);
    else out.appendBits(wFix, wFix.bitLength);
  }
  out.align();
  const ad = adler32(data);
  const res = new Uint8Array(out.pos + 4);
  res.set(out.buf.subarray(0, out.pos), 0);
  res[out.pos] = (ad >>> 24) & 255;
  res[out.pos + 1] = (ad >>> 16) & 255;
  res[out.pos + 2] = (ad >>> 8) & 255;
  res[out.pos + 3] = ad & 255;
  return res;
}

// test hooks (also used by the entry's own checks)
export const _test = { findMatches, costTables, parse, backtrack, LEN_SYM, FIXED_LIT_LEN, lengthLimitedCodeLengths, canonicalCodes };

// self-check helper (not used by the entry)
export function checkRoundTrip(data) {
  const z = deflateOptimal(data);
  const back = inflateSync(z);
  if (back.length !== data.length) return false;
  for (let i = 0; i < data.length; i++) if (back[i] !== data[i]) return false;
  return true;
}
