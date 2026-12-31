#ifndef VAI_ENGINE_QUANTIZE_H
#define VAI_ENGINE_QUANTIZE_H

#include <cstddef>
#include <cstdint>
#include <vector>

namespace vai {

// The block of vAi's own quantization, as ggml's: the elements a scale covers
// in a weight or an activation it quantizes.
inline constexpr uint32_t quantizeBlock = 32;

// How a quantized buffer is laid out: every element's quant, row-major, then
// the fp16 scales in the same order.
struct QuantScheme
{
    uint32_t elemPerScale;   // the elements of a row one scale covers
    bool offset;             // value = scale * quant + offset, an fp16 beside each scale
    uint32_t bits;           // the width of a quant: 8 or 4

    // The bytes `count` quants take.
    size_t quantBytes(size_t count) const noexcept { return count * bits / 8; }

    // The bytes the scales of `count` elements take.
    size_t scaleBytes(size_t count) const noexcept { return count / elemPerScale * (offset ? 4 : 2); }

    // Whether a tensor of `shape` can be laid out so: two axes or more, the last in whole scales.
    bool fits(const std::vector<uint32_t>& shape) const noexcept
    {
        return shape.size() >= 2 && shape.back() % elemPerScale == 0;
    }
};


// Below, every number of elements is whole scales.

// Quantizes `count` fp32 values into elements [first, first + count) of a buffer
// laid out for `total`. Returns false if a value is not finite.
bool quantize(QuantScheme scheme, const float* src, size_t count, void* dst, size_t total, size_t first);

// Copies the quants and scales of `count` elements from element `srcFirst` of
// `src`, laid out for `srcTotal`, to element `first` of `dst`, laid out for `total`.
void copyQuantized(
    QuantScheme scheme, const void* src, size_t srcTotal, size_t srcFirst, size_t count, void* dst, size_t total,
    size_t first);

}   // namespace vai

#endif   // VAI_ENGINE_QUANTIZE_H
