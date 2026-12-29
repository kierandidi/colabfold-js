import { halfToFloat } from "./float16.js";

/**
 * Reading a stored tensor, whatever it was stored as.
 *
 * WHY THERE IS MORE THAN ONE ENCODING. The weights ship quantised - int8 with a
 * float16 scale per 64-weight block, which takes a 355 MiB download to 97 MiB
 * and costs 0.1 pLDDT on the reference fold - except where that would be
 * reckless. The structure module composes rigid transforms across eight
 * iterations, so an error in one frame is carried into the next and lands in
 * the coordinates; the geometry tables are not learned weights at all but the
 * residue-constants literals, where rounding an ideal atom position moves an
 * atom by construction. Those stay float32. See tools/quantize_model.py, which
 * decides it and records the measurements behind it.
 *
 * EVERYTHING COMES BACK AS Float32Array. The shaders read `f32`, so the widening
 * happens here, once, at load - which is the whole point: the page used to spend
 * most of a fold rounding 92.8 million weights to arrive at exactly these values.
 *
 * 🔴 A MISSING dtype IS NOT float32. Every manifest names it on every tensor, so
 * an absent one means a manifest this reader does not understand rather than a
 * default worth guessing - and guessing wrong reads the bytes at the wrong
 * stride, which produces not an error but a different protein.
 */

/**
 * 🔴 A PACKED WIDTH IS NOT IN THIS TABLE AND MUST NOT NEED TO BE. It listed
 * `int5: 1` because int5 was the only packed dtype that existed when it was
 * written, and the entry is never READ - the packed branch below returns before
 * it is used - so it was doing nothing but satisfying the presence check on the
 * line after. The ESM-C bundle ships int3, and the whole of this file handles
 * it: `packedBits` matches any width from one to seven, `readTensor` decodes
 * any of them, and the only thing that refused was this lookup, with
 * "unsupported tensor dtype int3" from a reader that supports it.
 */
const BYTES = { float32: 4, float16: 2, int8: 1 };

/**
 * The width of a sub-byte packed integer dtype, or null.
 *
 * 🔴 NINE BITS IS THE LIMIT AND IT IS NOT ARBITRARY. A code starting at bit
 * offset 7 and running to nine bits ends at bit 16, so two bytes always hold
 * it; past that the reader would need a third and every loop below would grow
 * a case. Nothing here wants more than six.
 */
export function packedBits(dtype) {
  const match = /^int([1-9])$/.exec(dtype);
  if (match === null) return null;
  const bits = Number(match[1]);
  return bits < 8 ? bits : null;
}

// 32 five-bit codes are exactly 160 bits, so a group is exactly 20 bytes and no
// group straddles another. That is why the AF3 export uses group 32.
const INT5_GROUP_BYTES = 20;

/**
 * A typed-array view, copying first when the offset is not aligned to it.
 *
 * 🔴 A SHARD IS NOT ALWAYS ALIGNED WHERE ITS TENSORS ARE. The converter starts
 * every tensor on a four-byte boundary WITHIN a shard, but a reader may hand
 * that shard in as a view into a larger buffer - node's readFile returns a
 * Buffer that can sit at any offset in a pool - and the absolute offset is then
 * whatever the two add up to. `new Float16Array(buffer, odd, n)` throws, so the
 * unaligned case is bought out with a copy rather than left to chance.
 */
function view(Kind, buffer, byteOffset, length) {
  const width = Kind.BYTES_PER_ELEMENT;
  if (byteOffset % width === 0) return new Kind(buffer, byteOffset, length);
  return new Kind(buffer.slice(byteOffset, byteOffset + length * width));
}

/**
 * `length` float16 values at `byteOffset`: a Float16Array view where the runtime has one, else the
 * same values widened into a Float32Array (exact: every float16 is a float32). Safari before 18.2
 * has no Float16Array, and a quantised bundle's scales and zeros are float16.
 */
/**
 * Groups `[firstGroup, lastGroup)` of a float16 table that starts at `byteOffset`, indexed from `firstGroup`.
 *
 * 🔴 A RANGE DECODES ITS OWN GROUPS' SCALES, NOT THE WHOLE TENSOR'S. Where `Float16Array` is native `halves` is a free
 * view and this changes nothing; where it is not - Safari before 18.2 - `halves` decodes in JavaScript, and AF3's
 * trunk weights are STACKED tensors read a block's slice at a time, so every slice decoded all 48 blocks' scales and
 * zeros again. Decoding the AF3 int5 tree took 4.67 s in Safari 16.3 against 0.48 in Chrome on the same M2, and the
 * page waits for it before the first fold.
 */
function rangeHalves(buffer, byteOffset, firstGroup, lastGroup) {
  const raw = halves(buffer, byteOffset + firstGroup * 2, Math.max(0, lastGroup - firstGroup));
  // Widen the small per-group scale/zero table to Float32Array once so inner
  // decode loops read unboxed floats rather than Float16Array elements (~10x on V8).
  return raw instanceof Float32Array ? raw : new Float32Array(raw);
}

/**
 * `length` float16 values at `byteOffset`, as `halves` reads them: a Float16Array view, or the same values widened
 * into a Float32Array where the runtime has no Float16Array (Safari before 18.2). Exported so a device packer reading
 * a quantised bundle's float16 scales agrees with this host decode by construction - webgl/runtime/int5.js.
 */
export function float16Values(buffer, byteOffset, length) {
  return halves(buffer, byteOffset, length);
}

function halves(buffer, byteOffset, length) {
  if (typeof Float16Array === "function") return view(Float16Array, buffer, byteOffset, length);
  const bits = view(Uint16Array, buffer, byteOffset, length);
  const out = new Float32Array(length);
  for (let index = 0; index < length; index += 1) out[index] = halfToFloat(bits[index]);
  return out;
}

// L1-sized staging chunk for narrowing into Float16Array targets.
// Every JS arithmetic result (value * scale + zero) is already IEEE-754 float64,
// so storing into Float64Array performs zero rounding and Float16Array.set()
// narrows directly in one rounding step (bit-identical to output[i] = ...),
// avoiding slow per-element Float16Array indexed stores on V8 (~8x faster).
const F16_STAGE = new Float64Array(4096);

function decodeInt8Slice(codes, scales, block, firstBlock, lastBlock, elements, base, output) {
  for (let block_ = firstBlock; block_ < lastBlock; block_ += 1) {
    const scale = scales[block_ - firstBlock];
    const start = block_ * block;
    const end = Math.min(start + block, elements);
    let out = start - base;
    for (let index = start; index < end; index += 1, out += 1) output[out] = codes[index] * scale;
  }
}

function decodeInChunks(block, firstGroup, lastGroup, elements, outputBase, output, decodeSlice) {
  if (output instanceof Float32Array) {
    decodeSlice(firstGroup, lastGroup, elements, outputBase, output);
    return;
  }
  const step = Math.max(1, Math.floor(F16_STAGE.length / block));
  for (let g = firstGroup; g < lastGroup; g += step) {
    const gEnd = Math.min(lastGroup, g + step);
    const subStart = g * block;
    const subEnd = Math.min(elements, gEnd * block);
    const len = subEnd - subStart;
    const stage = len <= F16_STAGE.length ? F16_STAGE : new Float64Array(len);
    decodeSlice(g, gEnd, subEnd, subStart, stage);
    output.set(len === stage.length ? stage : stage.subarray(0, len), subStart - outputBase);
  }
}

function decodeInt5Group32(codes, scales, zeros, firstGroup, lastGroup, elements, outputBase, output) {
  for (let group = firstGroup; group < lastGroup; group += 1) {
    const scale = scales[group - firstGroup];
    const zero = zeros[group - firstGroup];
    const groupBase = group * INT5_GROUP_BYTES;
    const start = group * 32;
    const end = Math.min(start + 32, elements);
    let index = start;
    let at = groupBase;
    for (let chunk = 0; chunk < 4 && index + 8 <= end; chunk += 1) {
      const b0 = codes[at];
      const b1 = codes[at + 1];
      const b2 = codes[at + 2];
      const b3 = codes[at + 3];
      const b4 = codes[at + 4];
      const out = index - outputBase;
      output[out] = (b0 & 31) * scale + zero;
      output[out + 1] = ((b0 >> 5) | ((b1 & 3) << 3)) * scale + zero;
      output[out + 2] = ((b1 >> 2) & 31) * scale + zero;
      output[out + 3] = ((b1 >> 7) | ((b2 & 15) << 1)) * scale + zero;
      output[out + 4] = ((b2 >> 4) | ((b3 & 1) << 4)) * scale + zero;
      output[out + 5] = ((b3 >> 1) & 31) * scale + zero;
      output[out + 6] = ((b3 >> 6) | ((b4 & 7) << 2)) * scale + zero;
      output[out + 7] = (b4 >> 3) * scale + zero;
      index += 8;
      at += 5;
    }
    let bit = (index - start) * 5;
    for (; index < end; index += 1) {
      const byteAt = groupBase + (bit >> 3);
      const pair = codes[byteAt] | (codes[byteAt + 1] << 8);
      output[index - outputBase] = ((pair >> (bit & 7)) & 31) * scale + zero;
      bit += 5;
    }
  }
}

/** Eight 3-bit codes out of three bytes (24 bits), for any block multiple of 8. */
function decodeInt3(codes, scales, zeros, block, groupBytes, firstGroup, lastGroup, elements, outputBase, output) {
  const wholeChunks = block >>> 3;
  for (let group = firstGroup; group < lastGroup; group += 1) {
    const scale = scales[group - firstGroup];
    const zero = zeros[group - firstGroup];
    const groupBase = group * groupBytes;
    const start = group * block;
    const end = Math.min(start + block, elements);
    let index = start;
    let at = groupBase;
    for (let chunk = 0; chunk < wholeChunks && index + 8 <= end; chunk += 1) {
      const word = codes[at] | (codes[at + 1] << 8) | (codes[at + 2] << 16);
      const out = index - outputBase;
      output[out] = (word & 7) * scale + zero;
      output[out + 1] = ((word >>> 3) & 7) * scale + zero;
      output[out + 2] = ((word >>> 6) & 7) * scale + zero;
      output[out + 3] = ((word >>> 9) & 7) * scale + zero;
      output[out + 4] = ((word >>> 12) & 7) * scale + zero;
      output[out + 5] = ((word >>> 15) & 7) * scale + zero;
      output[out + 6] = ((word >>> 18) & 7) * scale + zero;
      output[out + 7] = ((word >>> 21) & 7) * scale + zero;
      index += 8;
      at += 3;
    }
    let bit = (index - start) * 3;
    for (; index < end; index += 1) {
      const byteAt = groupBase + (bit >> 3);
      const pair = codes[byteAt] | (codes[byteAt + 1] << 8);
      output[index - outputBase] = ((pair >> (bit & 7)) & 7) * scale + zero;
      bit += 3;
    }
  }
}

function decodePackedGeneric(codes, scales, zeros, bits, block, groupBytes, firstGroup, lastGroup, elements, outputBase, output) {
  const mask = (1 << bits) - 1;
  for (let group = firstGroup; group < lastGroup; group += 1) {
    const scale = scales[group - firstGroup];
    const zero = zeros[group - firstGroup];
    const groupBase = group * groupBytes;
    const start = group * block;
    const end = Math.min(start + block, elements);
    let bit = 0;
    for (let index = start; index < end; index += 1) {
      const byte = groupBase + (bit >> 3);
      const value = ((codes[byte] | (codes[byte + 1] << 8)) >> (bit & 7)) & mask;
      output[index - outputBase] = value * scale + zero;
      bit += bits;
    }
  }
}

/** The element count, which the callers all need alongside the byte length. */
export function tensorElements(record) {
  return record.shape.reduce((product, value) => product * value, 1);
}

/**
 * How many bytes one tensor occupies from its byteOffset, for bounds-checking
 * and for working out how long a shard should be.
 *
 * For int8 that spans the codes, the padding between them and the scales, and
 * the scales themselves - `scaleOffset` is absolute, so the span is measured
 * from where the tensor starts rather than recomputed from a padding rule.
 */
export function tensorByteLength(record) {
  const packed = packedBits(record.dtype);
  const width = BYTES[record.dtype];
  if (width === undefined && packed === null) {
    throw new Error(`unsupported tensor dtype ${record.dtype}`);
  }
  const elements = tensorElements(record);
  if (record.dtype !== "int8" && packed === null) {
    return elements * width;
  }
  const { block, scaleOffset, byteOffset = 0 } = record;
  if (!Number.isInteger(block) || block <= 0) {
    throw new Error(`${record.dtype} tensor has no block size`);
  }
  if (!Number.isInteger(scaleOffset)) {
    throw new Error(`${record.dtype} tensor has no scale offset`);
  }
  const groups = Math.ceil(elements / block);
  // A packed asymmetric dtype carries a zero point per group as well as a
  // scale; int8 is symmetric and carries only the scale.
  const trailing = packedBits(record.dtype) === null ? groups * 2 : groups * 4;
  return (scaleOffset - byteOffset) + trailing;
}

/**
 * A tensor as Float32Array, widened from however it was kept.
 *
 * @param {{dtype: string, shape: number[], block?: number, scaleOffset?: number}} record
 * @param {ArrayBuffer} buffer the shard
 * @param {number} byteOffset where this tensor starts in it
 * @param {boolean} [copy] whether the result must own its memory. The node store
 *   copies because it hands back views on a shared read; the browser stores hold
 *   the shard alive themselves and do not need to.
 */
export function readTensor(record, buffer, byteOffset, copy = false,
                           Output = Float32Array) {
  return readTensorRange(record, buffer, byteOffset, 0, tensorElements(record),
                         copy, Output);
}

/**
 * The same tensor, decoded straight into half precision.
 *
 * 🔴 IT SAVES A WHOLE PASS OVER THE WEIGHTS, WHICH ON ESM-C IS 723 ms A FOLD.
 * Decoding to float32 and narrowing afterwards reads and writes 573 M elements
 * twice and allocates 2.3 GB of intermediate; writing f16 as the codes are
 * unpacked does neither. Every caller that immediately narrows should use this.
 *
 * 🔴 AND IT IS NOT BIT-IDENTICAL TO DECODING AND NARROWING BY CONSTRUCTION,
 * THOUGH IT MEASURES AS IF IT WERE. JavaScript computes `code * scale + zero`
 * in float64; storing it to a Float32Array rounds once and narrowing rounds
 * again, while storing straight to a Float16Array rounds once. Double rounding
 * can differ from single rounding where the float32 value lands exactly on a
 * float16 tie - so the two are not the same operation. On ESM-C's int3 codes
 * that case does not arise: **0 of 14,894,208 elements differ**, across four
 * tensors including the two largest. A five-bit code times a float16 scale
 * needs at most sixteen mantissa bits and the sum needs no more than float32
 * carries, which is why. Do not read that as a proof for another packer.
 */
export function readTensorAsFloat16(record, buffer, byteOffset) {
  if (typeof Float16Array !== "function") {
    throw new Error("this runtime has no Float16Array");
  }
  return readTensor(record, buffer, byteOffset, true, Float16Array);
}

/**
 * PART of a tensor, decoded without decoding the rest of it.
 *
 * 🔴 THIS IS WHAT KEEPS A STACKED TENSOR OUT OF THE HEAP. The trunk's 48
 * pairformer blocks are stored as one tensor each with the block as the leading
 * axis - 216 MiB for the single transition alone - and a block wants one slice
 * of it. Decoding the whole thing to hand back a subarray held 562 MiB of
 * float32 for the life of the page.
 *
 * 🔴 THE BLOCK SCALES ARE INDEXED BY ABSOLUTE POSITION, so a range decodes to
 * exactly the values the whole tensor would have at those indices. The range is
 * widened to whole quantisation groups internally - the scale is per group and
 * there is no way to start mid-group without recovering it anyway - and the
 * requested window is handed back as a subarray of that, so at most `block`
 * elements either side are decoded and discarded.
 *
 * @param {number} first  the first element wanted
 * @param {number} count  how many
 */
export function readTensorRange(record, buffer, byteOffset, first, count, copy = false,
                                Output = Float32Array) {
  const elements = tensorElements(record);
  if (!Number.isSafeInteger(first) || !Number.isSafeInteger(count)
    || first < 0 || count < 0 || first + count > elements) {
    throw new RangeError(`range ${first}:${count} lies outside a tensor of ${elements}`);
  }

  if (record.dtype === "int8") {
    const { block } = record;
    const scaleAt = byteOffset + (record.scaleOffset - (record.byteOffset ?? 0));
    const codes = view(Int8Array, buffer, byteOffset, elements);
    const blocks = Math.ceil(elements / block);
    const firstBlock = Math.floor(first / block);
    const lastBlock = Math.min(blocks, Math.ceil((first + count) / block));
    const scales = rangeHalves(buffer, scaleAt, firstBlock, lastBlock);
    const base = firstBlock * block;
    const output = new Output(Math.min(elements, lastBlock * block) - base);
    decodeInChunks(block, firstBlock, lastBlock, elements, base, output,
      (g, gEnd, subEnd, subStart, dst) => decodeInt8Slice(
        codes, scales.subarray(g - firstBlock, gEnd - firstBlock), block, g, gEnd, subEnd, subStart, dst,
      ));
    return output.subarray(first - base, first - base + count);
  }

  // Packed asymmetric sub-byte dtypes (int1..int7): unified setup, specialised
  // unrolled inner loops for int5@32 (8 codes / 5 bytes) and int3 (8 codes / 3 bytes).
  const bits = packedBits(record.dtype);
  if (bits !== null) {
    const { block } = record;
    const base = record.byteOffset ?? 0;
    const scaleAt = byteOffset + (record.scaleOffset - base);
    const zeroAt = byteOffset + (record.zeroOffset - base);
    if (!Number.isInteger(record.zeroOffset)) {
      throw new Error(`${record.dtype} tensor has no zero offset; it is asymmetric`);
    }
    const groups = Math.ceil(elements / block);
    const groupBytes = (block * bits) / 8;
    if (!Number.isInteger(groupBytes)) {
      throw new Error(`${record.dtype} at group ${block} does not pack into whole bytes`);
    }
    const codes = new Uint8Array(buffer, byteOffset, Math.min(groups * groupBytes + 1, buffer.byteLength - byteOffset));
    const firstGroup = Math.floor(first / block);
    const lastGroup = Math.min(groups, Math.ceil((first + count) / block));
    const scales = rangeHalves(buffer, scaleAt, firstGroup, lastGroup);
    const zeros = rangeHalves(buffer, zeroAt, firstGroup, lastGroup);
    const outputBase = firstGroup * block;
    const output = new Output(Math.min(elements, lastGroup * block) - outputBase);
    decodeInChunks(block, firstGroup, lastGroup, elements, outputBase, output,
      (g, gEnd, subEnd, subStart, dst) => {
        const subScales = scales.subarray(g - firstGroup, gEnd - firstGroup);
        const subZeros = zeros.subarray(g - firstGroup, gEnd - firstGroup);
        if (bits === 5 && block === 32) {
          decodeInt5Group32(codes, subScales, subZeros, g, gEnd, subEnd, subStart, dst);
        } else if (bits === 3 && (block & 7) === 0) {
          decodeInt3(codes, subScales, subZeros, block, groupBytes, g, gEnd, subEnd, subStart, dst);
        } else {
          decodePackedGeneric(codes, subScales, subZeros, bits, block, groupBytes, g, gEnd, subEnd, subStart, dst);
        }
      });
    return output.subarray(first - outputBase, first - outputBase + count);
  }

  if (record.dtype === "float16") {
    // ...ALWAYS A COPY, whether or not one was asked for: widening is a new
    // array by definition, so there is no view to hand back. Asked for half
    // precision it is already half precision, and the copy is a memmove.
    return new Output(halves(buffer, byteOffset + first * 2, count));
  }

  if (record.dtype !== "float32") throw new Error(`unsupported tensor dtype ${record.dtype}`);
  const at = byteOffset + first * 4;
  // ...a narrowing caller always gets a new array; only float32 into float32
  // can hand back a view.
  if (Output !== Float32Array) return new Output(view(Float32Array, buffer, at, count));
  return copy
    ? new Float32Array(buffer.slice(at, at + count * 4))
    : view(Float32Array, buffer, at, count);
}
