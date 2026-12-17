#ifndef PRODUCTION_GR00T17_PROFILE_H
#define PRODUCTION_GR00T17_PROFILE_H

#include "net.h"
#include <cstdint>
#include <string>
#include <variant>

namespace model::production::gr00t17 {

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

    for (auto& b : languageEncoder.blocks)
    {
        tag(b.norm1, "Language.RmsNorm");
        tag(b.mhAttn.projQKV, lin("Language", D, Dq + 2 * Dkv));
        if (b.mhAttn.normQK)
            tag(*b.mhAttn.normQK, "Language.RmsNorm.QK");
        if (b.mhAttn.cacheMgr)
            tag(*b.mhAttn.cacheMgr, "Language.CacheManager");
        tag(b.mhAttn.attn, "Language.Attn");
        tag(b.mhAttn.projOut, lin("Language", Dq, D));
        tag(b.norm2, "Language.RmsNorm");
        tag(b.ffn.gateValue, lin("Language", D, 2 * Dff));
        tag(b.ffn.gatedMul, "Language.GatedMul");
        tag(b.ffn.out, lin("Language", Dff, D));
    }
    for (auto& add : languageEncoder.deepAdds)
        tag(add, "Language.IndexAdd");
    tag(embedding, "Language.Embedding");

    // The action head's pass over the backbone tokens, and what the prefill leaves the steps.
    const uint32_t Dvl = modelCfg.context.embedDim;
    const uint32_t Dvlff = modelCfg.context.ffnHiddenDim;
    tag(vlln, "VL.LayerNorm");
    for (auto& b : vlSelfAttention.blocks)
    {
        tag(b.norm1, "VL.LayerNorm");
        tag(b.mhAttn.projQKV, lin("VL", Dvl, 3 * Dvl));
        if (b.mhAttn.cacheMgr)
            tag(*b.mhAttn.cacheMgr, "VL.CacheManager");
        tag(b.mhAttn.attn, "VL.Attn");
        tag(b.mhAttn.projOut, lin("VL", Dvl, Dvl));
        tag(b.norm2, "VL.LayerNorm");
        tag(b.ffn.fc1, lin("VL", Dvl, Dvlff));
        tag(b.ffn.fc2, lin("VL", Dvlff, Dvl));
    }
    tag(imageTokens, "VL.IndexSelect");
    tag(textTokens, "VL.IndexSelect");

    const uint32_t Da = modelCfg.action.embedDim;
    const uint32_t Daff = modelCfg.action.ffnHiddenDim;
    for (auto* kv : { &textKv, &imageKv })
    {
        tag(kv->proj, lin("VL", Dvl, kv->proj.config_.outDim));
        tag(kv->perKV, "VL.Permute");
    }
    tag(stateEncoder.fc1, lin("State", modelCfg.stateDim, modelCfg.hiddenDim));
    tag(stateEncoder.fc2, lin("State", modelCfg.hiddenDim, Da));

    for (auto& b : actionDiT.blocks)
    {
        tag(b.norm1, "Action.LayerNorm");
        if (auto* self = std::get_if<group::ActionDiTBlock::SelfAttention>(&b.attn))
        {
            tag(self->projQKV, lin("Action", Da, 3 * Da));
            if (self->cacheMgr)
                tag(*self->cacheMgr, "Action.CacheManager");
            tag(self->attn, "Action.Attn");
            tag(self->projOut, lin("Action", Da, Da));
        }
        else if (auto* cross = std::get_if<group::CrossAttention>(&b.attn))
        {
            tag(cross->projQ, lin("Action", Da, Da));
            tag(cross->attn, "Action.CrossAttn");
            tag(cross->projOut, lin("Action", Da, Da));
        }
        tag(b.norm3, "Action.LayerNorm");
        tag(b.ffn.fc1, lin("Action", Da, Daff));
        tag(b.ffn.fc2, lin("Action", Daff, Da));
    }
    tag(actionDiT.finalNorm, "Action.LayerNorm");

    tag(stepTable, "Action.CyclicTableReader");
    tag(actionEncoder.fc1, lin("Action", modelCfg.actionDim, Da));
    tag(actionEncoder.fc2, lin("Action", Da, Da));
    tag(catStateActions, "Action.Concat");
    tag(actionDecoder.fc1, lin("Action", Da, modelCfg.hiddenDim));
    tag(actionDecoder.fc2, "Action.VelocityHead");
}

}   // namespace model::production::gr00t17

#endif   // PRODUCTION_GR00T17_PROFILE_H
