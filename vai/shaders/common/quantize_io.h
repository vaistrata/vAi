// =============================================================================
// quantize_io.h - read a quantized [R, K]: a weight, the activation
// quantize.comp makes for the integer kernels, or a K / V cache.
//
// One buffer holds every element's quant, row-major, then its fp16 scales
// (vai/engine/quantize.h). A kernel reads it through two aliases: the quants
// as int words (Q8: four per word, Q4: eight) and the scales as float16_t.
// =============================================================================
#ifndef VAI_COMMON_QUANTIZE_IO_H
#define VAI_COMMON_QUANTIZE_IO_H

// K elements a scale of the activation covers (vai::quantizeBlock).
#define QUANTIZE_BLOCK 32u

// Whether dtype `t` is a quantized one.
#define IS_QUANT_DTYPE(t) ((t) != DTYPE_F32 && (t) != DTYPE_F16 && (t) != DTYPE_NONE)

// A quantized dtype is the value [elemPerScale][offset][bits] (vai::Dtype).
#define QUANT_BITS(Q)     ((Q) % 10u)
#define HAS_OFFSET(Q)     ((Q) / 10u % 10u != 0u)
#define ELEM_PER_SCALE(Q) (IS_QUANT_DTYPE(Q) ? (Q) / 100u : 1u)   // 1 for another dtype, so that it divides
#define SCALE_FP16S(Q)    (1u + (Q) / 10u % 10u)                  // fp16s per scale: 2 with an offset

// The scale of element `e` of a quantized [R, K], as an index into `scales`, the float16_t alias of
// its binding. The scales end the bound range, which a view's quants do not reach, and the range is
// whole 4-byte words: an odd number of fp16s ends one short of it.
#define SCALE_INDEX(Q, scales, R, K, e) \
    (uint((scales).length()) - (((R) * (K) / ELEM_PER_SCALE(Q) * SCALE_FP16S(Q) + 1u) & ~1u) + \
     (e) / ELEM_PER_SCALE(Q) * SCALE_FP16S(Q))

// That scale and its offset (0 without one) as vec2. The two fill one word, read through `words`,
// the int alias of the binding.
#define READ_SCALE(Q, words, scales, R, K, e) \
    (HAS_OFFSET(Q) ? unpackHalf2x16(uint((words)[SCALE_INDEX(Q, scales, R, K, e) >> 1])) \
                   : vec2(float((scales)[SCALE_INDEX(Q, scales, R, K, e)]), 0.0))

// Read quant `e` from an int[] buffer of int8 quants as float.
#define READ_I8(buf, e) float(bitfieldExtract((buf)[(e) >> 2], int(8u * ((e) & 3u)), 8))

// The four int8 quants of word `w`, the lowest first, as vec4.
#define READ_4I8(w) \
    vec4(bitfieldExtract((w), 0, 8), bitfieldExtract((w), 8, 8), \
         bitfieldExtract((w), 16, 8), bitfieldExtract((w), 24, 8))

// A Qint4 word holds eight quants around 8: byte j has quant j in its low half and
// quant j + 4 in its high. Read quant `e`, less its 8, as float.
#define READ_I4(buf, e) (float(bitfieldExtract(uint((buf)[(e) >> 3]), int(8u * ((e) & 3u) + ((e) & 4u)), 4)) - 8.0)

// The first / last four quants of Qint4 word `w`, each less its 8, as vec4.
#define READ_4I4_LO(w) \
    (vec4(bitfieldExtract(uint(w), 0, 4), bitfieldExtract(uint(w), 8, 4), \
          bitfieldExtract(uint(w), 16, 4), bitfieldExtract(uint(w), 24, 4)) - 8.0)
#define READ_4I4_HI(w) \
    (vec4(bitfieldExtract(uint(w), 4, 4), bitfieldExtract(uint(w), 12, 4), \
          bitfieldExtract(uint(w), 20, 4), bitfieldExtract(uint(w), 28, 4)) - 8.0)

// The same halves as words of four signed bytes, for the packed integer dot: the
// 8 comes off every byte at once, the top bit keeping the borrows apart.
#define I4_LO_BYTES(w) int((((uint(w) & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u)
#define I4_HI_BYTES(w) int(((((uint(w) >> 4) & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u)

// Read quant `e` of a W of format Q as the float its scale multiplies.
#define READ_QUANT(Q, buf, e) (QUANT_BITS(Q) == 4u ? READ_I4(buf, e) : READ_I8(buf, e))

// The same for the eight quants at `e` (a multiple of 8): the first four and the last four.
#define READ_8QUANTS(Q, buf, e) \
    (QUANT_BITS(Q) == 4u ? mat2x4(READ_4I4_LO((buf)[(e) >> 3]), READ_4I4_HI((buf)[(e) >> 3])) \
                         : mat2x4(READ_4I8((buf)[(e) >> 2]), READ_4I8((buf)[((e) >> 2) + 1u])))

// Quants `q` (a float, a vector or a matrix) under one scale as their values, `s` that scale's READ_SCALE.
#define DEQUANTIZE(Q, q, s) (HAS_OFFSET(Q) ? (q) * (s).x + (s).y : (q) * (s).x)

// Elements 4 i .. 4 i + 3 as their values: a word of int8 quants, or half a Qint4 word.
#define DEQUANTIZE_4(Q, words, scales, R, K, i) \
    DEQUANTIZE(Q, \
               QUANT_BITS(Q) == 4u ? (((i) & 1u) == 0u ? READ_4I4_LO((words)[(i) >> 1]) : READ_4I4_HI((words)[(i) >> 1])) \
                                   : READ_4I8((words)[i]), \
               READ_SCALE(Q, words, scales, R, K, 4u * (i)))

// Four int8 quants (ivec4) as one word, the lowest first: what READ_4I8 reads.
#define PACK_4I8(q) (((q).x & 0xFF) | (((q).y & 0xFF) << 8) | (((q).z & 0xFF) << 16) | ((q).w << 24))

// Eight 4-bit quants, the first four (ivec4 `lo`) and the last four (`hi`), as one Qint4 word.
#define PACK_8I4(lo, hi) PACK_4I8(((lo) + 8) | (((hi) + 8) << 4))

#endif // VAI_COMMON_QUANTIZE_IO_H
