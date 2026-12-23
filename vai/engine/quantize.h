#ifndef VAI_ENGINE_QUANTIZE_H
#define VAI_ENGINE_QUANTIZE_H

#include "error.h"
#include <cstddef>
#include <cstdint>

namespace vai {

enum class Dtype;   // tensor.h

// The k-block of the integer kernels, which is what a scale of the activation they quantize covers.
inline constexpr uint32_t quantizeBlock = 32;


// What a quantized dtype says beyond its bits.
struct QuantScheme
{
    int perScale = 32;     // elements along a row that share one scale
    bool offset = false;   // value = scale * quant + offset, an fp16 beside each scale
};

// `name` under `scheme`: [reserved, 3 bits | perScale, 19 bits | offset | name, 8 bits]. perScale 32 is
// held as 0, so the default scheme is the name itself.
constexpr Dtype makeQuantDtype(Dtype name, QuantScheme scheme) noexcept
{
    const uint32_t per = scheme.perScale == 32 ? 0 : uint32_t(scheme.perScale);
    if !consteval
    {
        // A float name (up to None, tensor.h) has no scheme.
        VAI_ASSERT((per == 0 && !scheme.offset) || (uint32_t(name) & 0xFFu) > 2u);
        VAI_ASSERT(scheme.perScale > 0 && per <= 0x7FFFFu);
    }
    return Dtype(per << 9 | uint32_t(scheme.offset) << 8 | (uint32_t(name) & 0xFFu));
}

// The name `dtype` was made from; a float dtype is its own.
constexpr Dtype quantName(Dtype dtype) noexcept
{
    return Dtype(uint32_t(dtype) & 0xFFu);
}

constexpr int perScale(Dtype dtype) noexcept
{
    const uint32_t per = uint32_t(dtype) >> 9 & 0x7FFFFu;
    return per == 0 ? 32 : int(per);
}

constexpr bool hasOffset(Dtype dtype) noexcept
{
    return (uint32_t(dtype) >> 8 & 1u) != 0;
}


// A buffer holds every element's quant, row-major, then the scales in the same order.

constexpr size_t bytesPerScale(Dtype dtype) noexcept
{
    return hasOffset(dtype) ? 4 : 2;
}

constexpr size_t scaleCount(Dtype dtype, size_t count) noexcept
{
    return count / size_t(perScale(dtype));
}

// Whether a row, a view or a piece may start at element `i`.
constexpr bool startsScale(Dtype dtype, size_t i) noexcept
{
    return i % size_t(perScale(dtype)) == 0;
}

// The bytes the quants of `count` elements take, which is where their scales start.
size_t quantBytes(Dtype dtype, size_t count) noexcept;

// The bytes the scales of `count` elements take.
constexpr size_t scaleBytes(Dtype dtype, size_t count) noexcept
{
    return scaleCount(dtype, count) * bytesPerScale(dtype);
}


// Fills elements [first, first + count) of a buffer laid out for `total` with the
// quantized `count` fp32 values. Returns false if a value is not finite.
bool quantize(Dtype dtype, const float* src, size_t count, void* buffer, size_t total, size_t first);

// Stores `count` fp32 scales, element `first`'s on, with their offsets under a dtype that has them (else
// null). False if one is not finite.
bool storeScales(
    Dtype dtype, const float* scales, const float* offsets, size_t count, void* buffer, size_t total, size_t first);

// Quant `i` of [rows, columns] values packed in 32-bit words: `bits` each from the low end and plus half
// its range, 32 / bits rows of a column to a word.
int packedQuant(const void* words, uint32_t bits, size_t columns, size_t i);

// Stores `count` quants that 32-bit words hold in order, each from the low end and plus half its range, as a
// buffer's elements `first` on.
void storePackedQuants(Dtype dtype, const void* words, size_t count, void* buffer, size_t first);

// Copies `count` elements, quants and scales, from element `srcFirst` of `src`, a buffer laid out for
// `srcTotal`, to elements `first` on of a buffer laid out for `total`.
void copyQuantized(
    Dtype dtype, const void* src, size_t srcTotal, size_t srcFirst, size_t count, void* buffer, size_t total,
    size_t first);

}   // namespace vai

#endif   // VAI_ENGINE_QUANTIZE_H
