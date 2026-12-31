#include "quantize.h"
#include "error.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>


namespace vai {

// Eight 4-bit quants, each plus 8, as the word they make in a buffer: byte j
// holds quant j and quant j + 4.
static inline void fillNibbles(int8_t* q, const int c[8])
{
    for (size_t j = 0; j < 4; ++j)
        q[j] = int8_t(c[j] | (c[j + 4] << 4));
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


// A scale that a buffer holds as zero: its elements are zeros.
static inline bool tooSmall(float scale)
{
    return !(floatToHalfWithSubnormals(scale) & 0x7FFFu);
}


// The range of n values, zero included. Keeps eight running lanes so that the
// loop vectorizes.
// A NaN never wins a comparison, so it is tracked separately: hi is NaN then.
static std::pair<float, float> rangeOf(const float* x, size_t n)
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
static std::pair<float, float> scaleOf(uint32_t bits, bool hasOffset, float lo, float hi, const float* x, size_t n)
{
    if (hi != hi)   // quantize() reports it
        return { hi, 0.0f };

    if (hasOffset)
    {
        const float scale = (hi - lo) / float((1 << bits) - 1);
        return { scale, tooSmall(scale) ? 0.0f : lo + float(1 << (bits - 1)) * scale };
    }
    if (bits == 8)   // hi first: zeros give +0, not -0
        return { std::max(hi, -lo) / 127.0f, 0.0f };

    // 4 bits: the value of largest magnitude takes quant -8, so the scale
    // carries its sign.
    float peak = -lo > hi ? lo : hi;
    if (-lo == hi)   // a tie: the first in x
        peak = *std::find_if(x, x + n, [hi](float v) { return std::fabs(v) == hi; });
    return { peak / -8.0f, 0.0f };
}


// Without an offset a quant is round(x / scale). With one the values count up
// from lo, 0 .. 255, and a quant is that count less 128, which the offset adds
// back.
static void fillQint8(const float* x, int8_t* q, size_t n, bool hasOffset, float lo, float invScale)
{
    const float base = hasOffset ? lo : 0.0f;
    const int zero = hasOffset ? 128 : 0;

    // round() written as trunc plus its remainder so that the loop vectorizes.
    for (size_t j = 0; j < n; ++j)
    {
        const float v = (x[j] - base) * invScale;
        const int t = int(v);
        const float f = v - float(t);
        q[j] = int8_t(t + int(f >= 0.5f) - int(f <= -0.5f) - zero);
    }
}

// A nibble holds 0 .. 15: the count up from lo with an offset, else the quant
// plus 8, so that 0 .. 15 stand for the quants -8 .. 7. Either way a kernel
// reads the nibble less 8.
static void fillQint4(const float* x, int8_t* q, size_t n, bool hasOffset, float lo, float invScale)
{
    const float base = hasOffset ? lo : 0.0f, bias = hasOffset ? 0.5f : 8.5f;
    for (size_t w = 0; w < n; w += 8)
    {
        int c[8];
        for (size_t i = 0; i < 8; ++i)
            c[i] = std::min(15, int((x[w + i] - base) * invScale + bias));
        fillNibbles(q + w / 2, c);
    }
}


bool quantize(QuantScheme scheme, const float* src, size_t count, void* dst, size_t total, size_t first)
{
    const size_t per = scheme.elemPerScale, perBytes = scheme.quantBytes(per);
    VAI_ASSERT(scheme.bits == 8 || scheme.bits == 4);
    VAI_ASSERT(count % per == 0 && first % per == 0 && first + count <= total);
    VAI_ASSERT(per % 8 == 0);   // rangeOf() and the 4-bit fills take eight values at a time

    auto* scales =
        reinterpret_cast<uint16_t*>(static_cast<char*>(dst) + scheme.quantBytes(total) + scheme.scaleBytes(first));
    auto* q = static_cast<int8_t*>(dst) + scheme.quantBytes(first);
    bool finite = true;
    for (size_t i = 0; i < count / per; ++i, src += per, q += perBytes)
    {
        const auto [lo, hi] = rangeOf(src, per);
        const auto [scale, offset] = scaleOf(scheme.bits, scheme.offset, lo, hi, src, per);
        if (!std::isfinite(scale))
            finite = false;
        else if (tooSmall(scale))
            std::fill_n(q, perBytes, scheme.bits == 8 ? int8_t(0) : int8_t(0x88));
        else if (scheme.bits == 8)
            fillQint8(src, q, per, scheme.offset, lo, 1.0f / scale);
        else
            fillQint4(src, q, per, scheme.offset, lo, 1.0f / scale);

        // The quants are rounded with the fp32 scale; the scale a buffer holds is fp16.
        *scales++ = floatToHalfWithSubnormals(scale);
        if (scheme.offset)
            *scales++ = floatToHalfWithSubnormals(offset);
    }
    return finite;
}


void copyQuantized(
    QuantScheme scheme, const void* src, size_t srcTotal, size_t srcFirst, size_t count, void* dst, size_t total,
    size_t first)
{
    VAI_ASSERT(count % scheme.elemPerScale == 0);
    VAI_ASSERT(srcFirst % scheme.elemPerScale == 0 && srcFirst + count <= srcTotal);
    VAI_ASSERT(first % scheme.elemPerScale == 0 && first + count <= total);

    const auto* s = static_cast<const char*>(src);
    auto* d = static_cast<char*>(dst);
    std::memcpy(d + scheme.quantBytes(first), s + scheme.quantBytes(srcFirst), scheme.quantBytes(count));
    std::memcpy(
        d + scheme.quantBytes(total) + scheme.scaleBytes(first),
        s + scheme.quantBytes(srcTotal) + scheme.scaleBytes(srcFirst),
        scheme.scaleBytes(count));
}


}   // namespace vai
