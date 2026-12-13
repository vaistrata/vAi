#ifndef PRODUCTION_LLAMA3_PROFILE_H
#define PRODUCTION_LLAMA3_PROFILE_H

#include "net.h"
#include <cstdint>
#include <string>

namespace model::production::llama3 {

// Tags by kernel shape, so same-shape nodes fall into one row.
template <>
inline void Net::defineProfileTags<"profile0">(vai::ProfileTagger& tag)
{
    const auto& trf = modelCfg.trf;
    const uint32_t D = trf.embedDim;
    const uint32_t Dkv = trf.headDim * trf.numKVHeads;
    const uint32_t Dff = trf.ffnHiddenDim;
    const uint32_t V = modelCfg.vocabSize;

    auto lin = [](uint32_t in, uint32_t out) {
        return "Linear.[" + std::to_string(in) + "x" + std::to_string(out) + "]";
    };

    for (uint32_t i = 0; i < modelCfg.trf.nBlocks; ++i)
    {
        auto& b = decoder.blocks[i];
        tag(b.norm1, "RmsNorm");
        tag(b.mhAttn.projQ, lin(D, D));
        tag(b.mhAttn.projK, lin(D, Dkv));
        tag(b.mhAttn.projV, lin(D, Dkv));
        if (b.mhAttn.cacheMgr)
            tag(*b.mhAttn.cacheMgr, "CacheManager");
        tag(b.mhAttn.attn, "Attn");
        tag(b.mhAttn.projOut, lin(D, D));
        tag(b.norm2, "RmsNorm");
        tag(b.ffn.gateValue, lin(D, 2 * Dff));
        tag(b.ffn.gatedMul, "GatedMul");
        tag(b.ffn.out, lin(Dff, D));
    }
    if (auto& norm = decoder.finalNorm)
        tag(*norm, "RmsNorm");
    tag(lmHead, lin(D, V));
    tag(topkSampling, "Sampling");
}

}   // namespace model::production::llama3

#endif   // PRODUCTION_LLAMA3_PROFILE_H
