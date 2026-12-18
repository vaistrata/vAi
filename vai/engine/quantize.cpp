#include "quantize.h"
#include "error.h"
#include "tensor.h"   // quantBits()
#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <utility>


namespace vai {

// The bytes the quants of `count` elements take, which is where the scales start.
static constexpr size_t quantBytes(Dtype dtype, size_t count) noexcept
{
    return count * quantBits(dtype) / 8;
}


// tensor.cpp's floatToHalf() with subnormals kept: that one flushes a value under
// 2^-14 to zero, which would lose a small scale.
static inline uint16_t floatToHalfWithSubnormals(float f)
{
    const uint32_t b = std::bit_cast<uint32_t>(f);
    const uint32_t a = b & 0x7FFFFFFFu;
    uint32_t h;
    if (a >= 0x47800000u)   // 65536 and up: inf, NaN stays NaN
        h = a > 0x7F800000u ? 0x7E00u : 0x7C00u;
    else if (a < 0x38800000u)   // under 2^-14: + 0.5 rounds to the subnormal ulp
        h = std::bit_cast<uint32_t>(std::bit_cast<float>(a) + 0.5f) - 0x3F000000u;
    else   // exponent rebiased, mantissa rounded
        h = (a + 0xC8000FFFu + ((a >> 13) & 1u)) >> 13;
    return uint16_t(((b >> 16) & 0x8000u) | h);
}


// A scale that stores as zero: its elements are zeros.
static inline bool tooSmall(float scale)
{
    return !(floatToHalfWithSubnormals(scale) & 0x7FFFu);
}


// The range of n values, zero included. Keeps eight running lanes so that the loop vectorizes.
// A NaN never wins a comparison, so it is tracked separately: hi is NaN then.
static inline std::pair<float, float> rangeOf(const float* x, size_t n)
{
    float lo[8] = {}, hi[8] = {};
    bool nan = false;
    for (size_t j = 0; j < n; j += 8)
    {
        for (size_t l = 0; l < 8; ++l)
        {
            const float v = x[j + l];
            lo[l] = v < lo[l] ? v : lo[l];
            hi[l] = v > hi[l] ? v : hi[l];
            nan |= v != v;
        }
    }

    if (nan)
        return { 0.0f, std::numeric_limits<float>::quiet_NaN() };

    return { *std::min_element(lo, lo + 8), *std::max_element(hi, hi + 8) };
}


// The scale and the offset the range [lo, hi] gives.
static inline std::pair<float, float> scaleOf(Dtype dtype, float lo, float hi, const float* x = nullptr, size_t n = 0)
{
    if (hi != hi)   // quantizeBlocks() reports it
        return { hi, 0.0f };

    const uint32_t bits = quantBits(dtype);
    if (hasOffset(dtype))
    {
        const float scale = (hi - lo) / float((1 << bits) - 1);
        return { scale, tooSmall(scale) ? 0.0f : lo + float(1 << (bits - 1)) * scale };
    }
    if (bits == 8)
        return { std::max(-lo, hi) / 127.0f, 0.0f };

    // Qint4: the value of largest magnitude takes quant 0, so the scale carries its sign.
    float peak = -lo > hi ? lo : hi;
    if (-lo == hi)   // a tie: the first in x
        for (size_t j = 0; j < n; ++j)
            if (std::fabs(x[j]) == hi)
            {
                peak = x[j];
                break;
            }
    return { peak / -8.0f, 0.0f };
}


static inline void fillQint8(const float* x, int8_t* q, size_t n, float invScale)
{
    // round() written as trunc plus its remainder so that the loop vectorizes.
    for (size_t j = 0; j < n; ++j)
    {
        const float v = x[j] * invScale;
        const int t = int(v);
        const float f = v - float(t);
        q[j] = int8_t(t + int(f >= 0.5f) - int(f <= -0.5f));
    }
}

// Quants around 8. Eight make a word, byte j holding quant j and quant j + 4.
static inline void fillQint4(const float* x, int8_t* q, size_t n, float invScale)
{
    for (size_t w = 0; w < n; w += 8)
    {
        int c[8];
        for (size_t i = 0; i < 8; ++i)
            c[i] = std::min(15, int(x[w + i] * invScale + 8.5f));
        for (size_t j = 0; j < 4; ++j)
            q[w / 2 + j] = int8_t(c[j] | c[j + 4] << 4);
    }
}

// With an offset: quants 0 .. levels from lo up, stored less their middle.
static inline void fillRange(const float* x, int8_t* q, size_t n, uint32_t bits, float lo, float invScale)
{
    const int levels = (1 << bits) - 1;
    if (bits == 8)
    {
        for (size_t j = 0; j < n; ++j)
            q[j] = int8_t(std::min(levels, int((x[j] - lo) * invScale + 0.5f)) - 128);
        return;
    }
    for (size_t w = 0; w < n; w += 8)
    {
        int c[8];
        for (size_t i = 0; i < 8; ++i)
            c[i] = std::min(levels, int((x[w + i] - lo) * invScale + 0.5f));
        for (size_t j = 0; j < 4; ++j)
            q[w / 2 + j] = int8_t(c[j] | c[j + 4] << 4);
    }
}


static inline void fillQuants(Dtype dtype, const float* x, int8_t* q, size_t n, float scale, float lo)
{
    const uint32_t bits = quantBits(dtype);
    if (tooSmall(scale))
        std::fill_n(q, n * bits / 8, bits == 8 ? int8_t(0) : int8_t(0x88));
    else if (hasOffset(dtype))
        fillRange(x, q, n, bits, lo, 1.0f / scale);
    else if (bits == 8)
        fillQint8(x, q, n, 1.0f / scale);
    else
        fillQint4(x, q, n, 1.0f / scale);
}


// The quants are rounded with the fp32 scale; the stored scale is fp16.
static inline void storeScale(Dtype dtype, uint16_t* at, float scale, float offset)
{
    at[0] = floatToHalfWithSubnormals(scale);
    if (hasOffset(dtype))
        at[1] = floatToHalfWithSubnormals(offset);
}


size_t quantizedTensorBytes(Dtype dtype, size_t count) noexcept
{
    return quantBytes(dtype, count) + scaleCount(dtype, count) * scaleBytes(dtype);
}


bool quantizeBlocks(
    Dtype dtype, const float* src, size_t count, void* buffer, size_t total, size_t first, float lo, float hi)
{
    VAI_ASSERT(isQuantized(dtype));
    VAI_ASSERT(startsScale(dtype, count) && startsScale(dtype, first) && first + count <= total);

    // One scale for the tensor: the call's elements are one group, under the range given.
    const bool given = hasOneScale(dtype);
    const size_t per = given ? count : size_t(perScale(dtype)), groups = given ? 1 : count / per;

    auto quants = static_cast<int8_t*>(buffer);
    auto scales =
        reinterpret_cast<uint16_t*>(quants + quantBytes(dtype, total) + scaleIndex(dtype, first) * scaleBytes(dtype));
    int8_t* q = quants + quantBytes(dtype, first);
    const size_t perBytes = quantBytes(dtype, per), fp16s = scaleBytes(dtype) / 2;
    bool finite = true;
    for (size_t b = 0; b < groups; ++b, src += per, q += perBytes)
    {
        if (!given)
        {
            const auto range = rangeOf(src, per);
            lo = range.first, hi = range.second;
        }
        const auto [scale, offset] = scaleOf(dtype, lo, hi, given ? nullptr : src, per);
        if (std::isfinite(scale))
            fillQuants(dtype, src, q, per, scale, lo);
        else
            finite = false;
        if (!given || first == 0)   // the tensor's one scale: the piece that starts it stores it
            storeScale(dtype, scales + b * fp16s, scale, offset);
    }
    return finite;
}


void valueRange(const float* src, size_t count, float& lo, float& hi) noexcept
{
    VAI_ASSERT(count % 8 == 0);
    const auto [least, greatest] = rangeOf(src, count);
    lo = std::min(lo, least);
    hi = greatest == greatest ? std::max(hi, greatest) : greatest;   // max() keeps an hi that is NaN
}


void copyQuantized(
    Dtype dtype, const void* srcQuants, const void* srcScales, void* dstQuants, void* dstScales, size_t count)
{
    VAI_ASSERT(isQuantized(dtype) && startsScale(dtype, count));

    const size_t bytes = scaleCount(dtype, count) * scaleBytes(dtype);
    std::copy_n(static_cast<const int8_t*>(srcQuants), quantBytes(dtype, count), static_cast<int8_t*>(dstQuants));
    std::copy_n(static_cast<const int8_t*>(srcScales), bytes, static_cast<int8_t*>(dstScales));
}


}   // namespace vai
