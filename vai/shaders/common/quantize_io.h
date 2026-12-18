// =============================================================================
// quantize_io.h - read a quantized [R, K]: a weight, the activation
// quantize.comp makes for the integer kernels, or a K / V cache.
//
// One buffer holds every element's quant, row-major, then the fp16 scales, one
// per PER_SCALE elements along a row (vai/engine/quantize.h). A kernel reads it
// through two aliases: the quants as int words (Q8: four per word, Q4: eight)
// and the scales as float16_t. Q below is the buffer's dtype.
//     value = scale * quant              or, under HAS_OFFSET(Q),
//     value = scale * quant + offset     an fp16 offset after each scale
// =============================================================================
#ifndef VAI_COMMON_QUANTIZE_IO_H
#define VAI_COMMON_QUANTIZE_IO_H

// What Q holds (vai::quantized()): DTYPE_Q8 or DTYPE_Q4, the elements a scale covers, and the
// fp16s a scale takes, 2 with an offset. ONE_SCALE: the tensor has one scale (perScale -1), and
// PER_SCALE is then -1 as a uint, past any element, so that e / PER_SCALE(Q) is 0.
#define SCALE_BITS(Q)  (((Q) >> 9) & 0x7FFFFu)
#define QUANT_NAME(Q)  ((Q) & 0xFFu)
#define ONE_SCALE(Q)   (SCALE_BITS(Q) == 0x7FFFFu)
#define PER_SCALE(Q)   (SCALE_BITS(Q) == 0u ? 32u : (ONE_SCALE(Q) ? 0xFFFFFFFFu : SCALE_BITS(Q)))
#define SCALE_FP16S(Q) (1u + (((Q) >> 8) & 1u))
#define HAS_OFFSET(Q)  ((((Q) >> 8) & 1u) != 0u)

// The scales n elements have: vai::scaleCount().
#define SCALE_COUNT(Q, n) (ONE_SCALE(Q) ? 1u : (n) / PER_SCALE(Q))

// Whether dtype `t` is a quantized one: those are numbered after the float dtypes and DTYPE_NONE.
#define IS_QUANTIZED(t) ((t) >= DTYPE_Q8)

// The scale of element `e` of a quantized [R, K], as an index into `scales`, the float16_t
// alias of its binding: the scales end the bound range, which a view's quants do not reach.
// The range is bound in whole 4-byte words, as a driver may round it up to them, so an odd
// number of scales ends one fp16 short of it. K is a multiple of PER_SCALE, so scales follow element order.
#define SCALE_INDEX(Q, scales, R, K, e) \
    (uint((scales).length()) - ((SCALE_COUNT(Q, (R) * (K)) * SCALE_FP16S(Q) + 1u) & ~1u) + \
     (e) / PER_SCALE(Q) * SCALE_FP16S(Q))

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
#define READ_QUANT(Q, buf, e) (QUANT_NAME(Q) == DTYPE_Q4 ? READ_I4(buf, e) : READ_I8(buf, e))

// The same for the eight quants at `e` (a multiple of 8): the first four and the last four.
#define READ_8QUANTS(Q, buf, e) \
    (QUANT_NAME(Q) == DTYPE_Q4 ? mat2x4(READ_4I4_LO((buf)[(e) >> 3]), READ_4I4_HI((buf)[(e) >> 3])) \
                               : mat2x4(READ_4I8((buf)[(e) >> 2]), READ_4I8((buf)[((e) >> 2) + 1u])))

// The scale of element `e` and its offset (0 without one) as vec2. The two fill one word, read
// through `words`, the int alias of the binding.
#define READ_SCALE(Q, words, scales, R, K, e) \
    (HAS_OFFSET(Q) ? unpackHalf2x16(uint((words)[SCALE_INDEX(Q, scales, R, K, e) >> 1])) \
                   : vec2(float((scales)[SCALE_INDEX(Q, scales, R, K, e)]), 0.0))

// Quants `q` (a float or a matrix) under one scale as their values, `s` that scale's READ_SCALE.
#define DEQUANTIZE(Q, q, s) (HAS_OFFSET(Q) ? (q) * (s).x + (s).y : (q) * (s).x)

// Elements 4 i .. 4 i + 3 of a quantized [R, K] of int8 quants as their values: one word, under one scale.
#define DEQUANTIZE_4I8(Q, words, scales, R, K, i) \
    DEQUANTIZE(Q, READ_4I8((words)[i]), READ_SCALE(Q, words, scales, R, K, 4u * (i)))

// Four int8 quants (ivec4) as one word, the lowest first: what READ_4I8 reads.
#define PACK_4I8(q) (((q).x & 0xFF) | (((q).y & 0xFF) << 8) | (((q).z & 0xFF) << 16) | ((q).w << 24))

#endif // VAI_COMMON_QUANTIZE_IO_H
