#ifndef EXPERIMENTAL_QWEN3VL_PROFILE_H
#define EXPERIMENTAL_QWEN3VL_PROFILE_H

#include "net.h"
#include <cstdint>
#include <string>

namespace model::experimental::qwen3vl {

// Tags by kernel shape, so same-shape nodes across a tower fall into one row.
template <>
inline void Net::defineProfileTags<"profile0">(vai::ProfileTagger& tag)
{
    auto lin = [](const char* tower, uint32_t in, uint32_t out) {
        return std::string(tower) + ".Linear.[" + std::to_string(in) + "x" + std::to_string(out) + "]";
    };

    const uint32_t Dv = modelCfg.vision.embedDim;
    const uint32_t Dvff = modelCfg.vision.ffnHiddenDim;
    const uint32_t D = modelCfg.language.embedDim;

    auto& vision = visionEncoder;
    for (auto& b : vision.encoder.blocks)
    {
        tag(b.norm1, "Vision.LayerNorm");
        tag(b.mhAttn.projQKV, lin("Vision", Dv, 3 * Dv));
        if (b.mhAttn.cacheMgr)
            tag(*b.mhAttn.cacheMgr, "Vision.CacheManager");
        tag(b.mhAttn.attn, "Vision.Attn");
        tag(b.mhAttn.projOut, lin("Vision", Dv, Dv));
        tag(b.norm2, "Vision.LayerNorm");
        tag(b.ffn.fc1, lin("Vision", Dv, Dvff));
        tag(b.ffn.fc2, lin("Vision", Dvff, Dv));
    }
    tag(vision.patchEmbed.perPatches, "Vision.Permute");
    tag(vision.patchEmbed.project, lin("Vision", vision.patchEmbed.K, Dv));
    tag(vision.posEmbed, "Vision.PosEmbed");

    if (auto& norm = vision.encoder.finalNorm)
        tag(*norm, "Vision.LayerNorm");
    tag(vision.connector.projector.fc1, lin("Vision", 4 * Dv, 4 * Dv));
    tag(vision.connector.projector.fc2, lin("Vision", 4 * Dv, D));
    for (auto& c : vision.deepConnectors)
    {
        if (c.tokenNorm)
            tag(*c.tokenNorm, "Vision.LayerNorm");
        tag(c.projector.fc1, lin("Vision", 4 * Dv, 4 * Dv));
        tag(c.projector.fc2, lin("Vision", 4 * Dv, D));
    }
    tag(imageCopy, "Vision.IndexCopy");

    const auto& langCfg = modelCfg.language;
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
        if (b.mhAttn.normQ && b.mhAttn.normK)
        {
            tag(*b.mhAttn.normQ, "Text.RmsNorm.QK");
            tag(*b.mhAttn.normK, "Text.RmsNorm.QK");
        }
        if (b.mhAttn.cacheMgr)
            tag(*b.mhAttn.cacheMgr, "Text.CacheManager");
        tag(b.mhAttn.attn, "Text.Attn");
        tag(b.mhAttn.projOut, lin("Text", Dq, D));
        tag(b.norm2, "Text.RmsNorm");
        tag(b.ffn.gateValue, lin("Text", D, 2 * Dff));
        tag(b.ffn.gatedMul, "Text.GatedMul");
        tag(b.ffn.out, lin("Text", Dff, D));
    }
    for (auto& add : decoder.deepAdds)
        tag(add, "Text.IndexAdd");
    tag(embedding, "Text.Embedding");
    tag(decoder.finalNorm, "Text.RmsNorm");
    tag(lmHead, lin("Text", D, V));
    tag(topkSampling, "Text.Sampling");
}

}   // namespace model::experimental::qwen3vl

#endif   // EXPERIMENTAL_QWEN3VL_PROFILE_H
