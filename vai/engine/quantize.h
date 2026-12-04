#ifndef VAI_ENGINE_QUANTIZE_H
#define VAI_ENGINE_QUANTIZE_H

#include <cstddef>
#include <cstdint>

namespace vai {

// Number of elements along a row that share one scale. K is a multiple of it.
inline constexpr uint32_t quantizeBlock = 32;

// A quantized buffer holds every element's quant, row-major, then an fp16 scale per block.
// In the functions below `bits` is the width of a quant, 8 or 4, and every number of
// elements is a multiple of quantizeBlock.

// The bytes a buffer laid out for `count` elements takes.
size_t quantizedBytes(uint32_t bits, size_t count) noexcept;

// Fills elements [first, first + count) of a buffer laid out for `total` with the
// quantized `count` fp32 values. Returns false if a value is not finite.
bool quantizeBlocks(uint32_t bits, const float* src, size_t count, void* buffer, size_t total, size_t first);

// Copies elements [srcFirst, srcFirst + count) of a buffer laid out for `srcTotal`,
// their quants and their scales, to element `dstFirst` of one laid out for `dstTotal`.
void copyQuantized(
    uint32_t bits, const void* src, size_t srcTotal, size_t srcFirst, void* dst, size_t dstTotal, size_t dstFirst,
    size_t count);

}   // namespace vai

#endif   // VAI_ENGINE_QUANTIZE_H
