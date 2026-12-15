#ifndef PRODUCTION_GPT2_PROFILE_H
#define PRODUCTION_GPT2_PROFILE_H

#include "net.h"
#include <cstdint>
#include <string>

namespace model::production::gpt2 {

// Tags by kernel shape, so same-shape nodes fall into one row.
template <>
inline void Net::defineProfileTags<"profile0">(vai::ProfileTagger& tag)
{
    const uint32_t D = modelCfg.trf.embedDim;
    const uint32_t V = modelCfg.vocabSize;

    auto lin = [](uint32_t in, uint32_t out) {
        return "Linear.[" + std::to_string(in) + "x" + std::to_string(out) + "]";
    };

    for (uint32_t i = 0; i < modelCfg.trf.nBlocks; ++i)
    {
        auto& b = decoder.blocks[i];
        tag(b.norm1, "LayerNorm");
        tag(b.mhAttn.projQKV, lin(D, 3 * D));
        tag(b.mhAttn.attn, "Attn");
        tag(b.mhAttn.projOut, lin(D, D));
        tag(b.norm2, "LayerNorm");
        tag(b.ffn.fc1, lin(D, 4 * D));
        tag(b.ffn.fc2, lin(4 * D, D));
    }
    if (auto& norm = decoder.finalNorm)
        tag(*norm, "LayerNorm");
    tag(lmHead, lin(D, V));
    tag(topkSampling, "Sampling");
}

}   // namespace model::production::gpt2

#endif   // PRODUCTION_GPT2_PROFILE_H
