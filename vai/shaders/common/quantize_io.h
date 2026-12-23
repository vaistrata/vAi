// =============================================================================
// quantize_io.h - read a quantized [R, K]: a weight, or the activation
// quantize.comp makes for the integer kernels.
//
// One buffer holds every element's quant, row-major, then an fp16 scale per
// block of QUANTIZE_BLOCK elements along a row (vai/engine/quantize.h). A
// kernel reads it through two aliases: the quants as int words (Q8: four per
// word, Q4: eight) and the scales as float16_t.
// =============================================================================
#ifndef VAI_COMMON_QUANTIZE_IO_H
#define VAI_COMMON_QUANTIZE_IO_H

// K elements a scale covers (vai::quantizeBlock).
#define QUANTIZE_BLOCK 32u

// Whether dtype `t` is a quantized one: a float dtype and DTYPE_NONE are not.
#define IS_QUANT_DTYPE(t) ((t) == DTYPE_Q8 || (t) == DTYPE_Q4)

// The scale of element `e` of a quantized [R, K], as an index into `scales`, the float16_t
// alias of its binding: the R * K / QUANTIZE_BLOCK scales end the bound range, which a view's
// quants do not reach. The range is bound in whole 4-byte words, as a driver may round it up
// to them, so an odd number of scales ends one fp16 short of it. K is whole blocks, so blocks
// follow element order.
#define SCALE_INDEX(scales, R, K, e) \
    (uint((scales).length()) - (((R) * (K) / QUANTIZE_BLOCK + 1u) & ~1u) + (e) / QUANTIZE_BLOCK)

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
#define READ_QUANT(Q, buf, e) ((Q) == DTYPE_Q4 ? READ_I4(buf, e) : READ_I8(buf, e))

// The same for the eight quants at `e` (a multiple of 8): the first four and the last four.
#define READ_8QUANTS(Q, buf, e) \
    ((Q) == DTYPE_Q4 ? mat2x4(READ_4I4_LO((buf)[(e) >> 3]), READ_4I4_HI((buf)[(e) >> 3])) \
                     : mat2x4(READ_4I8((buf)[(e) >> 2]), READ_4I8((buf)[((e) >> 2) + 1u])))

#endif // VAI_COMMON_QUANTIZE_IO_H
