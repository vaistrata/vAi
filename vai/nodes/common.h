#ifndef VAI_NODES_COMMON_H
#define VAI_NODES_COMMON_H

// Shared base for every builtin-node header: the Node/Tensor engine API, the
// std headers the node implementations use, the vai::ActType enum, and the build
// macros (SHADER_SPV / CEIL_DIV / SPEC_ID_ACT_TYPE). Each nodes/*.h includes
// this so the domain headers are self-contained and independent of one another.
#include "vai/engine/neural-net.h"
#include "vai/engine/graph-flow.h"
#include "vai/engine/quantize.h"

#include <tuple>
#include <array>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <map>
#include "vai/shaders/common/spec_constants.h"

// (M + N - 1) / N overflows when N is near 2^32 (RADV's maxComputeWorkGroupCount[0]).
#define CEIL_DIV(M, N) ((M) / (N) + ((M) % (N) != 0 ? 1 : 0))
#define ROUNDUP(M, N) (CEIL_DIV(M, N) * (N))
#define ROUNDUP_POW2(M, N) (((M) + (N) - 1) & ~((N) - 1))   // N must be a power of 2
#define SHADER_SPV(name) SHADER_OUTPUT_DIR "/" name ".comp.spv"
#define SPV_BLOB(name) eva::SpvBlob::readFrom(SHADER_SPV(name))

namespace vai {

// Defined in neural-net.cpp; bound by initVAIEngine(). Every node header's
// descriptor setup references it. For the device, use Node::device().
extern eva::DescriptorPool gVaiDestSetPool;

enum class ActType : uint32_t {
    None,
    Relu,
    Gelu,       // exact, through erf
    GeluTanh,   // the tanh approximation (gelu_pytorch_tanh)
    Silu,
    Sigmoid,
    Max
};

// Where Convolution folds its "residual" in, relative to the activation.
enum class ResidualOrder : uint32_t {
    AfterActivation = 0,    // a following Add (e.g. YOLO's bottleneck)
    BeforeActivation = 1,   // an Add ahead of the activation (e.g. ResNet's block)
};

// How each rotated pair gets its position; values match rope.comp's POS_*.
enum class RopePosType : uint32_t {
    Sequential,   // token tq at a start position + tq
    Grid2D,       // a ViT's raster grid: half the pairs turn by the row, half by the column
    MRoPE,        // (t, h, w) per token from the model; the pairs alternate t, h, w
};

// RoPE parameters, HF's rope_parameters. They describe a model, not a layer, so a
// model config carries one and each attention passes it with its own headDim.
struct RopeConfig
{
    RopePosType posType = RopePosType::Sequential;
    float base;
    float factor = 1.0f;           // 1: unscaled; else divides the frequencies (Llama3: the long wavelengths)
    uint32_t originalMaxPos = 0;   // 0: no Llama3 band; else Llama3 scales by the bounds below
    float lowFreqFactor = 1.0f;    // Llama3
    float highFreqFactor = 4.0f;   // Llama3
    std::array<uint32_t, 3> mropeSection = {};   // MRoPE: pairs on (t, h, w), interleaved
    uint32_t tileSize = 1;                       // Grid2D: tokens come in tileSize x tileSize tiles; 1 = raster
};


// The product of the axes ahead of the last innerAxes: the rows, sequences or
// images a node sweeps in one dispatch.
inline uint32_t outerSize(const std::vector<uint32_t>& shape, size_t innerAxes = 1)
{
    uint32_t n = 1;
    for (size_t i = 0; i + innerAxes < shape.size(); ++i)
        n *= shape[i];
    return n;
}

// The weight in `slot` rewritten once into `packed`, which comes with its shape and takes the slot. The tensor
// that was there goes back to its pool unless something else holds it. The kernel binds 0 = packed, 1 = it.
template <typename Constants>
inline void rewriteWeight(
    NodeSlot& slot, Tensor packed, eva::ComputePipeline pipe, const Constants& constants, uint32_t gx, uint32_t gy = 1u)
{
    const Node& node = slot.parent();
    Tensor& weight = slot.getValueRef();
    // TRANSFER_DST only to match the uploaded weights: the pool reuses a buffer for the same usage alone.
    packed.bindBuffer(node.bufferPool().requestBuffer(
        eva::BUFFER_USAGE::STORAGE_BUFFER | eva::BUFFER_USAGE::TRANSFER_DST,
        eva::MEMORY_PROPERTY::DEVICE_LOCAL,
        packed.numBytes(),
        packed.numBytes()));
    auto set = gVaiDestSetPool(pipe.descSetLayout(0));
    set.write({ packed.buffer(), weight.buffer() });

    node.prepareCmds()
        .bindPipeline(pipe)
        .bindDescSets({ set })
        .setPushConstants(0, sizeof(constants), &constants)
        .dispatch(gx, gy, 1u)
        .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / packed.buffer() / eva::SYNC_SCOPE::COMPUTE_READ);

    // The GPU has yet to read the buffer let go here: the next rewrite or upload into it waits by its barrier.
    weight = std::move(packed);
}

// The SM version of an NVIDIA GPU: its CUDA compute capability as major * 10 + minor (RTX 3090: 86,
// RTX 4090: 89, RTX 5090: 120). Vulkan does not report it, so it comes from the chip family the PCI device
// ID lies in. 0: another vendor, or an ID outside these families.
inline uint32_t nvSmVersion(eva::Device device)
{
    struct ChipFamily
    {
        uint32_t firstId, lastId, smVersion;
    };
    static constexpr ChipFamily families[] = {
        { 0x1e00u, 0x1fffu, 75u },    // TU102, TU104, TU106, TU117
        { 0x2080u, 0x20ffu, 80u },    // GA100
        { 0x2180u, 0x21ffu, 75u },    // TU116
        { 0x2200u, 0x223fu, 86u },    // GA102
        { 0x2300u, 0x23ffu, 90u },    // GH100
        { 0x2400u, 0x25ffu, 86u },    // GA103, GA104, GA106, GA107
        { 0x2680u, 0x28ffu, 89u },    // AD102, AD103, AD104, AD106, AD107
        { 0x2900u, 0x297fu, 100u },   // GB100
        { 0x2b80u, 0x2dffu, 120u },   // GB202, GB203, GB206, GB207
        { 0x2e00u, 0x2e7fu, 121u },   // GB10, N1X
        { 0x2f00u, 0x2f7fu, 120u },   // GB205
        { 0x3180u, 0x31ffu, 103u },   // B300
    };
    if (device.vendorID() != eva::VENDOR_ID::NVIDIA)
        return 0u;
    const uint32_t id = device.deviceID();
    for (const ChipFamily& family : families)
        if (family.firstId <= id && id <= family.lastId)
            return family.smVersion;
    return 0u;
}

}   // namespace vai

#endif   // VAI_NODES_COMMON_H
