#ifndef PRODUCTION_GEMMA3_PROFILE_H
#define PRODUCTION_GEMMA3_PROFILE_H

#include "net.h"
#include <cstdint>
#include <string>

namespace model::production::gemma3 {

// Tags by kernel shape, so same-shape nodes across a tower fall into one row.
template <>
inline void Net::defineProfileTags<"profile0">(vai::ProfileTagger& tag)
{
    auto towerLin = [](const char* tower, uint32_t in, uint32_t out) {
        return std::string(tower) + ".Linear.[" + std::to_string(in) + "x" + std::to_string(out) + "]";
    };
    const auto& trf = modelCfg.language;
    const uint32_t D = trf.embedDim;
    const uint32_t H = trf.numQHeads;
    const uint32_t Hkv = trf.numKVHeads;
    const uint32_t Dh = trf.headDim;
    const uint32_t Dq = H * Dh;
    const uint32_t Dkv = Hkv * Dh;
    const uint32_t Dff = trf.ffnHiddenDim;
    const uint32_t V = modelCfg.vocabSize;

    if (modelCfg.vision && visionEncoder)
    {
        const auto& v = *modelCfg.vision;
        auto& vision = visionEncoder.value();

        for (auto& b : vision.encoder.blocks)
        {
            tag(b.norm1, "Vision.LayerNorm");
            tag(b.mhAttn.projQ, towerLin("Vision", v.embedDim, v.embedDim));
            tag(b.mhAttn.projK, towerLin("Vision", v.embedDim, v.embedDim));
            tag(b.mhAttn.projV, towerLin("Vision", v.embedDim, v.embedDim));
            tag(b.mhAttn.attn, "Vision.Attn");
            tag(b.mhAttn.projOut, towerLin("Vision", v.embedDim, v.embedDim));
            tag(b.norm2, "Vision.LayerNorm");
            tag(b.ffn.fc1, towerLin("Vision", v.embedDim, v.ffnHiddenDim));
            tag(b.ffn.fc2, towerLin("Vision", v.ffnHiddenDim, v.embedDim));
        }

        tag(vision.patchEmbed.perPatches, "Vision.Permute");
        tag(vision.patchEmbed.project, towerLin("Vision", vision.patchEmbed.K, v.embedDim));
        if (auto& norm = vision.encoder.finalNorm)
            tag(*norm, "Vision.LayerNorm");

        tag(vision.connector.pool, "Vision.Pool");
        tag(vision.connector.tokenNorm, "Vision.RmsNorm");
        tag(vision.connector.projector, towerLin("Vision", v.embedDim, trf.embedDim));

        tag(imageCopy, "Vision.IndexCopy");
    }

    const std::string textPrefix = visionEncoder ? "Text." : "";

    auto textTag = [&textPrefix](const char* name) { return textPrefix + name; };

    auto textLin = [&textPrefix](uint32_t in, uint32_t out) {
        return textPrefix + "Linear.[" + std::to_string(in) + "x" + std::to_string(out) + "]";
    };

    for (uint32_t i = 0; i < trf.nBlocks; ++i)
    {
        auto& b = decoder.blocks[i];
        tag(b.norm1, textTag("RmsNorm"));
        tag(b.mhAttn.projQ, textLin(D, Dq));
        tag(b.mhAttn.projK, textLin(D, Dkv));
        tag(b.mhAttn.projV, textLin(D, Dkv));
        if (b.mhAttn.normQ && b.mhAttn.normK)
        {
            tag(*b.mhAttn.normQ, textTag("RmsNorm.QK"));
            tag(*b.mhAttn.normK, textTag("RmsNorm.QK"));
        }
        if (b.mhAttn.cacheMgr)
            tag(*b.mhAttn.cacheMgr, textTag("CacheManager"));

        tag(b.mhAttn.attn, textTag(group::isGlobalBlock(i) ? "Attn.global" : "Attn.local"));

        tag(b.mhAttn.projOut, textLin(Dq, D));
        tag(b.norm2, textTag("RmsNorm"));
        tag(b.norm3, textTag("RmsNorm"));
        tag(b.ffn.gateValue, textLin(D, 2 * Dff));
        tag(b.ffn.gatedMul, textTag("GatedMul"));
        tag(b.ffn.out, textLin(Dff, D));
        tag(b.norm4, textTag("RmsNorm"));
    }

    if (visionEncoder)
        tag(embedding, "Text.Embedding");
    tag(decoder.finalNorm, textTag("RmsNorm"));
    tag(lmHead, textLin(D, V));
    tag(topkSampling, textTag("Sampling"));
}

}   // namespace model::production::gemma3

#endif   // PRODUCTION_GEMMA3_PROFILE_H
