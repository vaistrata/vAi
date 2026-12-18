#ifndef VAI_ENGINE_QUANTIZE_H
#define VAI_ENGINE_QUANTIZE_H

#include "error.h"
#include <cstddef>
#include <cstdint>

namespace vai {

enum class Dtype;   // tensor.h

// The k-block of the integer kernels, which is what a scale of the activation they quantize covers.
inline constexpr uint32_t quantizeBlock = 32;


/////////////////////////////////////////////////////////////////////////////////////////
// Scheme - what a quantized dtype says beyond its bits
/////////////////////////////////////////////////////////////////////////////////////////

struct QuantScheme
{
    int perScale = 32;     // elements along a row that share one scale; -1: all of the tensor's
    bool offset = false;   // value = scale * quant + offset, an fp16 beside each scale
};

// `name` under `scheme`: [reserved, 3 bits | perScale, 19 bits | offset | name, 8 bits]. perScale 32 is
// held as 0, so the default scheme is the name itself; the reserved bits are for another form of scale.
constexpr Dtype quantized(Dtype name, QuantScheme scheme) noexcept
{
    constexpr uint32_t all = 0x7FFFFu;
    const uint32_t per = scheme.perScale == 32 ? 0 : scheme.perScale < 0 ? all : uint32_t(scheme.perScale);
    if !consteval
    {
        // A float name (up to None, tensor.h) has no scheme.
        VAI_ASSERT((per == 0 && !scheme.offset) || (uint32_t(name) & 0xFFu) > 2u);
        VAI_ASSERT(scheme.perScale == -1 || (scheme.perScale > 0 && per < all));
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
    return per == 0 ? 32 : per == 0x7FFFFu ? -1 : int(per);
}

constexpr bool hasOffset(Dtype dtype) noexcept
{
    return (uint32_t(dtype) >> 8 & 1u) != 0;
}

constexpr bool hasOneScale(Dtype dtype) noexcept
{
    return perScale(dtype) < 0;
}


/////////////////////////////////////////////////////////////////////////////////////////
// Layout - a buffer holds every element's quant, row-major, then the scales in the same order
/////////////////////////////////////////////////////////////////////////////////////////

constexpr size_t scaleBytes(Dtype dtype) noexcept
{
    return hasOffset(dtype) ? 4 : 2;
}

constexpr size_t scaleCount(Dtype dtype, size_t count) noexcept
{
    return hasOneScale(dtype) ? 1 : count / size_t(perScale(dtype));
}

constexpr size_t scaleIndex(Dtype dtype, size_t i) noexcept
{
    return hasOneScale(dtype) ? 0 : i / size_t(perScale(dtype));
}

// Whether a row, a view or a piece may start at element `i`. Under one scale: at a whole eight quants.
constexpr bool startsScale(Dtype dtype, size_t i) noexcept
{
    return i % size_t(hasOneScale(dtype) ? 8 : perScale(dtype)) == 0;
}

// The bytes a buffer laid out for `count` elements takes.
size_t quantizedTensorBytes(Dtype dtype, size_t count) noexcept;


/////////////////////////////////////////////////////////////////////////////////////////
// Quantizing - fp32 values into a buffer, a piece of the tensor at a time
/////////////////////////////////////////////////////////////////////////////////////////

// Fills elements [first, first + count) of a buffer laid out for `total` with the
// quantized `count` fp32 values. Returns false if a value is not finite.
// Under hasOneScale(), [lo, hi] is the range of the whole tensor.
bool quantizeBlocks(
    Dtype dtype, const float* src, size_t count, void* buffer, size_t total, size_t first, float lo = 0.0f,
    float hi = 0.0f);

// Widens [lo, hi], 0 and 0 to start, to hold `count` values. hi is NaN once a value is.
void valueRange(const float* src, size_t count, float& lo, float& hi) noexcept;

// Copies `count` elements' quants and scales from where they lie to where they go.
void copyQuantized(
    Dtype dtype, const void* srcQuants, const void* srcScales, void* dstQuants, void* dstScales, size_t count);

}   // namespace vai

#endif   // VAI_ENGINE_QUANTIZE_H
