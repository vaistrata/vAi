#ifndef PRODUCTION_PI05_PROFILE_H
#define PRODUCTION_PI05_PROFILE_H

#include "net.h"
#include <cstdint>
#include <string>

namespace model::production::pi05 {

// Tags by kernel shape, so same-shape nodes across a tower fall into one row.
template <>
inline void Net::defineProfileTags<"profile0">(vai::ProfileTagger& tag)
{
    auto lin = [](const char* tower, uint32_t in, uint32_t out) {
        return std::string(tower) + ".Linear.[" + std::to_string(in) + "x" + std::to_string(out) + "]";
    };

    const uint32_t Dv = modelCfg.vision.embedDim;
    const uint32_t Dvff = modelCfg.vision.ffnHiddenDim;

    for (auto& b : visionEncoder.blocks)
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
    if (auto& norm = visionEncoder.finalNorm)
        tag(*norm, "Vision.LayerNorm");
    tag(projector, lin("Vision", Dv, modelCfg.language.embedDim));

    const auto& langCfg = modelCfg.language;
    const uint32_t Dq = langCfg.numQHeads * langCfg.headDim;
    const uint32_t Dkv = langCfg.numKVHeads * langCfg.headDim;

    auto tagGemma = [&](auto& gemma, const char* tower, uint32_t D, uint32_t Dff) {
        for (auto& b : gemma.blocks)
        {
            tag(b.norm1, std::string(tower) + ".RmsNorm");
            tag(b.mhAttn.projQ, lin(tower, D, Dq));
            tag(b.mhAttn.projK, lin(tower, D, Dkv));
            tag(b.mhAttn.projV, lin(tower, D, Dkv));
            if (b.mhAttn.cacheMgr)
                tag(*b.mhAttn.cacheMgr, std::string(tower) + ".CacheManager");
            tag(b.mhAttn.attn, std::string(tower) + ".Attn");
            tag(b.mhAttn.projOut, lin(tower, Dq, D));
            tag(b.norm2, std::string(tower) + ".RmsNorm");
            tag(b.ffn.gateValue, lin(tower, D, 2 * Dff));
            tag(b.ffn.gatedMul, std::string(tower) + ".GatedMul");
            tag(b.ffn.out, lin(tower, Dff, D));
        }
    };

    tagGemma(languageEncoder, "Language", langCfg.embedDim, langCfg.ffnHiddenDim);
    tagGemma(actionDecoder, "Action", modelCfg.action.embedDim, modelCfg.action.ffnHiddenDim);
    if (auto& norm = languageEncoder.finalNorm)
        tag(*norm, "Language.RmsNorm");
    tag(actionDecoder.finalNorm, "Action.RmsNorm");

    // The expert's gated residuals, EleAffine in place of Gemma's folded adds.
    for (auto& b : actionDecoder.blocks)
    {
        tag(b.fma1, "Action.EleAffine");
        tag(b.fma2, "Action.EleAffine");
    }

    tag(promptEmbed, "Language.Embedding");
    tag(actionProj, "Action.ActionProj");
    tag(condTable, "Action.CyclicTableReader");
    tag(velocityHead, "Action.VelocityHead");
}

}   // namespace model::production::pi05

#endif   // PRODUCTION_PI05_PROFILE_H
