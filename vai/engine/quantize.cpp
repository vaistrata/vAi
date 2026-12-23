#include "quantize.h"
#include "error.h"
#include "tensor.h"   // quantBits()
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>


namespace vai {

size_t quantBytes(Dtype dtype, size_t count) noexcept
{
    return count * quantBits(dtype) / 8;
}


// Where element `first`'s quants lie in a buffer, and its scale in one laid out for `total` elements.
static inline int8_t* quantsAt(Dtype dtype, void* buffer, size_t first) noexcept
{
    return static_cast<int8_t*>(buffer) + quantBytes(dtype, first);
}

static inline uint16_t* scaleAt(Dtype dtype, void* buffer, size_t total, size_t first) noexcept
{
    return reinterpret_cast<uint16_t*>(quantsAt(dtype, buffer, total) + scaleBytes(dtype, first));
}

// Eight 4-bit quants, each plus 8, as the word they make in a buffer: byte j holds quant j and quant j + 4.
static inline void storeNibbles(int8_t* q, const int c[8]) noexcept
{
    for (size_t j = 0; j < 4; ++j)
        q[j] = int8_t(c[j] | c[j + 4] << 4);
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

// Scale `i` from `scales` on. The quants are rounded with the fp32 scale; the stored scale is fp16.
static inline void storeScale(Dtype dtype, uint16_t* scales, size_t i, float scale, float offset)
{
    uint16_t* at = scales + i * (bytesPerScale(dtype) / 2);
    at[0] = floatToHalfWithSubnormals(scale);
    if (hasOffset(dtype))
        at[1] = floatToHalfWithSubnormals(offset);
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
static inline std::pair<float, float> scaleOf(Dtype dtype, float lo, float hi, const float* x, size_t n)
{
    if (hi != hi)   // quantize() reports it
        return { hi, 0.0f };

    const uint32_t bits = quantBits(dtype);
    if (hasOffset(dtype))
    {
        const float scale = (hi - lo) / float((1 << bits) - 1);
        return { scale, tooSmall(scale) ? 0.0f : lo + float(1 << (bits - 1)) * scale };
    }
    if (bits == 8)   // hi first: zeros give +0, not -0
        return { std::max(hi, -lo) / 127.0f, 0.0f };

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


// Without an offset a quant is round(x / scale). With one the values count up from lo, 0 .. 255, and a
// quant is that count less 128, which the offset adds back.
static inline void fillQint8(const float* x, int8_t* q, size_t n, bool offset, float lo, float invScale)
{
    const float base = offset ? lo : 0.0f;
    const int zero = offset ? 128 : 0;

    // round() written as trunc plus its remainder so that the loop vectorizes.
    for (size_t j = 0; j < n; ++j)
    {
        const float v = (x[j] - base) * invScale;
        const int t = int(v);
        const float f = v - float(t);
        q[j] = int8_t(t + int(f >= 0.5f) - int(f <= -0.5f) - zero);
    }
}

// A nibble holds 0 .. 15: the count up from lo with an offset, else the quant plus 8, so that 0 .. 15
// stand for the quants -8 .. 7. Either way a kernel reads the nibble less 8.
static inline void fillQint4(const float* x, int8_t* q, size_t n, bool offset, float lo, float invScale)
{
    const float base = offset ? lo : 0.0f, bias = offset ? 0.5f : 8.5f;
    for (size_t w = 0; w < n; w += 8)
    {
        int c[8];
        for (size_t i = 0; i < 8; ++i)
            c[i] = std::min(15, int((x[w + i] - base) * invScale + bias));
        storeNibbles(q + w / 2, c);
    }
}


static inline void fillQuants(Dtype dtype, const float* x, int8_t* q, size_t n, float scale, float lo)
{
    const uint32_t bits = quantBits(dtype);
    if (tooSmall(scale))
        std::fill_n(q, quantBytes(dtype, n), bits == 8 ? int8_t(0) : int8_t(0x88));
    else if (bits == 8)
        fillQint8(x, q, n, hasOffset(dtype), lo, 1.0f / scale);
    else
        fillQint4(x, q, n, hasOffset(dtype), lo, 1.0f / scale);
}


bool quantize(Dtype dtype, const float* src, size_t count, void* buffer, size_t total, size_t first)
{
    VAI_ASSERT(isQuantDtype(dtype));
    VAI_ASSERT(startsScale(dtype, count) && startsScale(dtype, first) && first + count <= total);
    VAI_ASSERT(perScale(dtype) % 8 == 0);   // rangeOf() and the 4-bit fills take eight values at a time

    const size_t per = size_t(perScale(dtype)), groups = count / per;
    uint16_t* scales = scaleAt(dtype, buffer, total, first);
    int8_t* q = quantsAt(dtype, buffer, first);
    const size_t perBytes = quantBytes(dtype, per);
    bool finite = true;
    for (size_t b = 0; b < groups; ++b, src += per, q += perBytes)
    {
        const auto [lo, hi] = rangeOf(src, per);
        const auto [scale, offset] = scaleOf(dtype, lo, hi, src, per);
        if (std::isfinite(scale))
            fillQuants(dtype, src, q, per, scale, lo);
        else
            finite = false;
        storeScale(dtype, scales, b, scale, offset);
    }
    return finite;
}


bool storeScales(
    Dtype dtype, const float* scales, const float* offsets, size_t count, void* buffer, size_t total, size_t first)
{
    VAI_ASSERT(isQuantDtype(dtype) && hasOffset(dtype) == bool(offsets) && startsScale(dtype, first));
    VAI_ASSERT(scaleCount(dtype, first) + count <= scaleCount(dtype, total));

    uint16_t* at = scaleAt(dtype, buffer, total, first);
    bool finite = true;
    for (size_t i = 0; i < count; ++i)
    {
        const float offset = offsets ? offsets[i] : 0.0f;
        finite &= std::isfinite(scales[i]) && std::isfinite(offset);
        storeScale(dtype, at, i, scales[i], offset);
    }
    return finite;
}


// Quant `j` of word `w` of 32-bit words that hold `bits` each from the low end, plus half its range.
static inline int wordQuant(const void* words, size_t w, uint32_t bits, size_t j) noexcept
{
    uint32_t word;
    std::memcpy(&word, static_cast<const char*>(words) + w * 4, 4);
    return int(word >> (bits * j) & ((1u << bits) - 1)) - (1 << (bits - 1));
}


int packedQuant(const void* words, uint32_t bits, size_t columns, size_t i)
{
    VAI_ASSERT(bits >= 1 && bits <= 8 && columns != 0);

    const size_t perWord = 32 / bits, row = i / columns, column = i % columns;
    return wordQuant(words, row / perWord * columns + column, bits, row % perWord);
}


void storePackedQuants(Dtype dtype, const void* words, size_t count, void* buffer, size_t first)
{
    VAI_ASSERT(isQuantDtype(dtype) && count % 8 == 0 && first % 8 == 0);

    int8_t* q = quantsAt(dtype, buffer, first);
    if (quantBits(dtype) == 8)   // four a word
    {
        for (size_t i = 0; i < count; ++i)
            q[i] = int8_t(wordQuant(words, i / 4, 8, i % 4));
        return;
    }

    for (size_t w = 0; w < count / 8; ++w)   // eight a word
    {
        int c[8];
        for (size_t j = 0; j < 8; ++j)
            c[j] = wordQuant(words, w, 4, j) + 8;
        storeNibbles(q + w * 4, c);
    }
}


void copyQuantized(
    Dtype dtype, const void* src, size_t srcTotal, size_t srcFirst, size_t count, void* buffer, size_t total,
    size_t first)
{
    VAI_ASSERT(isQuantDtype(dtype) && startsScale(dtype, count));
    VAI_ASSERT(startsScale(dtype, srcFirst) && srcFirst + count <= srcTotal);
    VAI_ASSERT(startsScale(dtype, first) && first + count <= total);

    const auto* from = static_cast<const int8_t*>(src);
    auto* to = static_cast<int8_t*>(buffer);
    std::copy_n(from + quantBytes(dtype, srcFirst), quantBytes(dtype, count), to + quantBytes(dtype, first));
    std::copy_n(
        from + quantBytes(dtype, srcTotal) + scaleBytes(dtype, srcFirst),
        scaleBytes(dtype, count),
        to + quantBytes(dtype, total) + scaleBytes(dtype, first));
}


}   // namespace vai
