#include "quantize.h"
#include "error.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>


namespace vai {

// The bytes the quants of `count` elements take, which is where the scales start.
static constexpr size_t quantBytes(uint32_t bits, size_t count) noexcept
{
    return count * bits / 8;
}


// Keeps eight running maxima so that the loop vectorizes. A NaN never wins a
// comparison, so it is tracked separately and returned.
static inline float blockAmax(const float* x)
{
    float m[8] = {};
    bool nan = false;
    for (size_t j = 0; j < quantizeBlock; j += 8)
    {
        for (size_t l = 0; l < 8; ++l)
        {
            const float a = std::fabs(x[j + l]);
            m[l] = a > m[l] ? a : m[l];
            nan |= a != a;
        }
    }

    if (nan)
        return std::numeric_limits<float>::quiet_NaN();

    float amax = m[0];
    for (size_t l = 1; l < 8; ++l)
        amax = std::max(amax, m[l]);

    return amax;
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


// Quantizes one block: fills its quants and returns its scale.
static float quantizeQint8(const float* x, int8_t* q)
{
    const float amax = blockAmax(x);
    if (!std::isfinite(amax))   // quantizeBlocks() reports it
        return amax;

    const float scale = amax / 127.0f;
    if (!floatToHalfWithSubnormals(scale))   // too small to store: the block is zeros
    {
        std::fill_n(q, quantizeBlock, int8_t(0));
        return scale;
    }

    const float invScale = 1.0f / scale;
    // round() written as trunc plus its remainder so that the loop vectorizes.
    for (size_t j = 0; j < quantizeBlock; ++j)
    {
        const float v = x[j] * invScale;
        const int t = int(v);
        const float f = v - float(t);
        q[j] = int8_t(t + int(f >= 0.5f) - int(f <= -0.5f));
    }
    return scale;
}


// Quantizes one block around 8: the weight of largest magnitude takes quant 0, so the scale
// carries its sign. Eight quants make a word, byte j holding quant j and quant j + 4.
static float quantizeQint4(const float* x, int8_t* q)
{
    const float amax = blockAmax(x);
    if (!std::isfinite(amax))   // quantizeBlocks() reports it
        return amax;

    float peak = 0.0f;
    for (size_t j = 0; j < quantizeBlock; ++j)
        if (std::fabs(x[j]) == amax)
        {
            peak = x[j];
            break;
        }

    const float scale = peak / -8.0f;
    if (!(floatToHalfWithSubnormals(scale) & 0x7FFFu))   // too small to store: the block is zeros
    {
        std::fill_n(q, quantizeBlock / 2, int8_t(0x88));
        return scale;
    }

    const float invScale = 1.0f / scale;
    for (size_t w = 0; w < quantizeBlock; w += 8)
    {
        int c[8];
        for (size_t i = 0; i < 8; ++i)
            c[i] = std::min(15, int(x[w + i] * invScale + 8.5f));
        for (size_t j = 0; j < 4; ++j)
            q[w / 2 + j] = int8_t(c[j] | c[j + 4] << 4);
    }
    return scale;
}


size_t quantizedBytes(uint32_t bits, size_t count) noexcept
{
    return quantBytes(bits, count) + count / quantizeBlock * sizeof(uint16_t);
}


bool quantizeBlocks(uint32_t bits, const float* src, size_t count, void* buffer, size_t total, size_t first)
{
    VAI_ASSERT(bits == 8 || bits == 4);
    VAI_ASSERT(count % quantizeBlock == 0 && first % quantizeBlock == 0 && first + count <= total);

    auto quants = static_cast<int8_t*>(buffer);
    auto scales = reinterpret_cast<uint16_t*>(quants + quantBytes(bits, total)) + first / quantizeBlock;
    int8_t* q = quants + quantBytes(bits, first);
    const size_t blockBytes = quantBytes(bits, quantizeBlock);
    bool finite = true;
    for (size_t b = 0; b < count / quantizeBlock; ++b, src += quantizeBlock, q += blockBytes)
    {
        // The quants are rounded with the fp32 scale; the stored scale is fp16.
        const float scale = bits == 8 ? quantizeQint8(src, q) : quantizeQint4(src, q);
        finite &= std::isfinite(scale);
        scales[b] = floatToHalfWithSubnormals(scale);
    }
    return finite;
}


void copyQuantized(
    uint32_t bits, const void* src, size_t srcTotal, size_t srcFirst, void* dst, size_t dstTotal, size_t dstFirst,
    size_t count)
{
    VAI_ASSERT(bits == 8 || bits == 4);
    VAI_ASSERT(count % quantizeBlock == 0 && srcFirst % quantizeBlock == 0 && dstFirst % quantizeBlock == 0);
    VAI_ASSERT(srcFirst + count <= srcTotal && dstFirst + count <= dstTotal);

    auto from = static_cast<const int8_t*>(src);
    auto to = static_cast<int8_t*>(dst);
    std::copy_n(from + quantBytes(bits, srcFirst), quantBytes(bits, count), to + quantBytes(bits, dstFirst));

    auto fromScales = reinterpret_cast<const uint16_t*>(from + quantBytes(bits, srcTotal));
    auto toScales = reinterpret_cast<uint16_t*>(to + quantBytes(bits, dstTotal));
    std::copy_n(fromScales + srcFirst / quantizeBlock, count / quantizeBlock, toScales + dstFirst / quantizeBlock);
}


}   // namespace vai
