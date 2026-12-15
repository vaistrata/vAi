#ifndef EXPERIMENTAL_LFM2VL_PROFILE_H
#define EXPERIMENTAL_LFM2VL_PROFILE_H

#include "net.h"
#include <cstdint>
#include <string>

namespace model::experimental::lfm2vl {

// Tags by kernel shape, so same-shape nodes across a tower fall into one row.
template <>
inline void Net::defineProfileTags<"profile0">(vai::ProfileTagger& tag)
{
    auto lin = [](const char* tower, uint32_t in, uint32_t out) {
        return std::string(tower) + ".Linear.[" + std::to_string(in) + "x" + std::to_string(out) + "]";
    };

    const uint32_t Dv = modelCfg.vision.embedDim;
    const uint32_t Dvff = modelCfg.vision.ffnHiddenDim;
    const uint32_t f2 = modelCfg.mergeSize * modelCfg.mergeSize;

    auto& ve = visionEncoder;
    for (auto& b : ve.encoder.blocks)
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
    tag(ve.patchEmbed, lin("Vision", 3 * modelCfg.patchSize * modelCfg.patchSize, Dv));
    if (auto& norm = ve.encoder.finalNorm)
        tag(*norm, "Vision.LayerNorm");
    tag(ve.connector.unshuffle, "Vision.PixelUnshuffle");
    tag(ve.connector.linear1, lin("Vision", f2 * Dv, modelCfg.projHiddenDim));
    tag(ve.connector.linear2, lin("Vision", modelCfg.projHiddenDim, modelCfg.language.embedDim));

    const auto& trf = modelCfg.language;
    const uint32_t D = trf.embedDim;
    const uint32_t Dq = trf.numQHeads * trf.headDim;
    const uint32_t Dkv = trf.numKVHeads * trf.headDim;
    const uint32_t Dff = trf.ffnHiddenDim;

    // The QK norm and cache manager nodes are optional members of the attention block.
    auto tagOptional = [&tag](auto& node, const char* name) {
        if (node)
            tag(*node, name);
    };
    for (auto& b : decoder.attnBlocks)
    {
        tag(b.norm1, "Text.RmsNorm");
        tag(b.mhAttn.projQ, lin("Text", D, Dq));
        tag(b.mhAttn.projK, lin("Text", D, Dkv));
        tag(b.mhAttn.projV, lin("Text", D, Dkv));
        tagOptional(b.mhAttn.normQ, "Text.QKNorm");
        tagOptional(b.mhAttn.normK, "Text.QKNorm");
        tagOptional(b.mhAttn.cacheMgr, "Text.CacheManager");
        tag(b.mhAttn.attn, "Text.Attn");
        tag(b.mhAttn.projOut, lin("Text", Dq, D));
        tag(b.norm2, "Text.RmsNorm");
        tag(b.ffn.gateValue, lin("Text", D, 2 * Dff));
        tag(b.ffn.gatedMul, "Text.GatedMul");
        tag(b.ffn.out, lin("Text", Dff, D));
    }
    for (auto& b : decoder.convBlocks)
    {
        tag(b.norm1, "Text.RmsNorm");
        tag(b.mixer.inProj, lin("Text", D, 3 * D));
        tag(b.mixer.shortConv, "Text.ShortConv");
        tag(b.mixer.outProj, lin("Text", D, D));
        tag(b.norm2, "Text.RmsNorm");
        tag(b.ffn.gateValue, lin("Text", D, 2 * Dff));
        tag(b.ffn.gatedMul, "Text.GatedMul");
        tag(b.ffn.out, lin("Text", Dff, D));
    }
    tag(embedding, "Text.Embedding");
    tag(decoder.finalNorm, "Text.RmsNorm");
    tag(lmHead, lin("Text", D, modelCfg.vocabSize));
    tag(topkSampling, "Text.Sampling");
}

}   // namespace model::experimental::lfm2vl

#endif   // EXPERIMENTAL_LFM2VL_PROFILE_H
