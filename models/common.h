#ifndef MODELS_COMMON_H
#define MODELS_COMMON_H

#include "vai/groups/transformer.h"
#include <stdexcept>
#include <string_view>


namespace model::common {

// SigLIP So400m's encoder, whichever patch size it was trained over.
constexpr vai::TransformerConfig so400m()
{
    return {
        .nBlocks = 27,
        .embedDim = 1152,
        .headDim = 72,
        .ffnHiddenDim = 4304,
        .ffnActType = vai::ActType::GeluTanh,
        .normEps = 1e-6f,
    };
}


// Gemma. variant: "2B" or "300M". nBlocks, headDim and numKVHeads hold at every width,
// which is what lets pi0 pair its two stacks block for block on one K/V cache.
constexpr vai::TransformerConfig gemma(std::string_view variant)
{
    const bool is2B = variant == "2B";
    if (!is2B && variant != "300M")
        throw std::invalid_argument("unknown Gemma variant");
    return {
        .nBlocks = 18,
        .embedDim = is2B ? 2048u : 1024u,
        .headDim = 256,
        .numQHeads = 8,
        .numKVHeads = 1,
        .ffnHiddenDim = is2B ? 16384u : 4096u,
        .ffnActType = vai::ActType::GeluTanh,
        .normEps = 1e-6f,
        .ropeCfg = vai::RopeConfig{ .base = 10000.0f },
    };
}

}   // namespace model::common


#endif   // MODELS_COMMON_H
