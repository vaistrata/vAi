#ifndef PRODUCTION_PALIGEMMA_PROFILE_H
#define PRODUCTION_PALIGEMMA_PROFILE_H

#include "net.h"
#include <cstdint>
#include <string>

namespace model::production::paligemma {

// Tags by kernel shape, so same-shape nodes across a tower fall into one row.
template <>
inline void Net::defineProfileTags<"profile0">(vai::ProfileTagger& tag)
{
    auto lin = [](const char* tower, uint32_t in, uint32_t out) {
        return std::string(tower) + ".Linear.[" + std::to_string(in) + "x" + std::to_string(out) + "]";
    };

    const uint32_t Dv = modelCfg.vision.embedDim;
    const uint32_t Dvff = modelCfg.vision.ffnHiddenDim;

    for (auto& b : encoder.blocks)
    {
        tag(b.norm1, "Vision.LayerNorm");
        tag(b.mhAttn.projQ, lin("Vision", Dv, Dv));
        tag(b.mhAttn.projK, lin("Vision", Dv, Dv));
        tag(b.mhAttn.projV, lin("Vision", Dv, Dv));
        tag(b.mhAttn.attn, "Vision.Attn");
        tag(b.mhAttn.projOut, lin("Vision", Dv, Dv));
        tag(b.norm2, "Vision.LayerNorm");
        tag(b.ffn.fc1, lin("Vision", Dv, Dvff));
        tag(b.ffn.fc2, lin("Vision", Dvff, Dv));
    }
    tag(patchEmbed.perPatches, "Vision.Permute");
    tag(patchEmbed.project, lin("Vision", patchEmbed.K, Dv));
    if (auto& norm = encoder.finalNorm)
        tag(*norm, "Vision.LayerNorm");
    tag(projector, lin("Vision", Dv, modelCfg.language.embedDim));

    const auto& langCfg = modelCfg.language;
    const uint32_t D = langCfg.embedDim;
    const uint32_t Dq = langCfg.numQHeads * langCfg.headDim;
    const uint32_t Dkv = langCfg.numKVHeads * langCfg.headDim;
    const uint32_t Dff = langCfg.ffnHiddenDim;
    const uint32_t V = modelCfg.vocabSize;

    for (auto& b : decoder.blocks)
    {
        tag(b.norm1, "Text.RmsNorm");
        tag(b.mhAttn.projQ, lin("Text", D, Dq));
        tag(b.mhAttn.projK, lin("Text", D, Dkv));
        tag(b.mhAttn.projV, lin("Text", D, Dkv));
        if (b.mhAttn.cacheMgr)
            tag(*b.mhAttn.cacheMgr, "Text.CacheManager");
        tag(b.mhAttn.attn, "Text.Attn");
        tag(b.mhAttn.projOut, lin("Text", Dq, D));
        tag(b.norm2, "Text.RmsNorm");
        tag(b.ffn.gateValue, lin("Text", D, 2 * Dff));
        tag(b.ffn.gatedMul, "Text.GatedMul");
        tag(b.ffn.out, lin("Text", Dff, D));
    }
    tag(embedding, "Text.Embedding");
    if (auto& norm = decoder.finalNorm)
        tag(*norm, "Text.RmsNorm");
    tag(lmHead, lin("Text", D, V));
    tag(topkSampling, "Text.Sampling");
}

}   // namespace model::production::paligemma

#endif   // PRODUCTION_PALIGEMMA_PROFILE_H
