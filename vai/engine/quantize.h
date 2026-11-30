#ifndef VAI_ENGINE_QUANTIZE_H
#define VAI_ENGINE_QUANTIZE_H

#include "tensor.h"
#include <cstdint>

namespace vai {

enum class QuantType { None, Qint8, Qint4 };

constexpr Dtype dtypeFromQuantType(QuantType type, Dtype wDefaultDtype) noexcept
{
    switch (type)
    {
    case QuantType::Qint8:
        return Dtype::Qint8;
    case QuantType::Qint4:
        return Dtype::Qint4;
    case QuantType::None:
        break;
    }
    return wDefaultDtype;
}

// Number of elements along a row that share one scale. K is a multiple of it.
inline constexpr uint32_t quantizeBlock = 32;

// Fills elements [first, first + count) of a buffer laid out for `total` with the
// quantized `count` fp32 values. Returns false if a value is not finite.
bool quantizeBlocks(Dtype dt, const float* src, size_t count, void* buffer, size_t total, size_t first);

}   // namespace vai

#endif   // VAI_ENGINE_QUANTIZE_H
