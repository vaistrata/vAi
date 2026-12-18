#ifndef EXPERIMENTAL_GR00T17_PROFILE_H
#define EXPERIMENTAL_GR00T17_PROFILE_H

#include "net.h"
#include <string>
#include <variant>

namespace model::experimental::gr00t17 {

// Tags a linear under `tower` by its kernel shape.
inline void tagLinear(vai::ProfileTagger& tag, const std::string& tower, const vai::node::Linear& linear)
{
    const auto& c = linear.config_;
    tag(linear, tower + ".Linear.[" + std::to_string(c.inDim) + "x" + std::to_string(c.outDim) + "]");
}


// Tags by kernel shape, so same-shape nodes across a tower fall into one row.
template <>
inline void PrefillNet::defineProfileTags<"profile0">(vai::ProfileTagger& tag)
{
    auto& vision = visionEncoder;
    for (auto& b : vision.encoder.blocks)
    {
        tag(b.norm1, "Vision.LayerNorm");
        tagLinear(tag, "Vision", b.mhAttn.projQKV);
        if (b.mhAttn.cacheMgr)
            tag(*b.mhAttn.cacheMgr, "Vision.CacheManager");
        tag(b.mhAttn.attn, "Vision.Attn");
        tagLinear(tag, "Vision", b.mhAttn.projOut);
        tag(b.norm2, "Vision.LayerNorm");
        tagLinear(tag, "Vision", b.ffn.fc1);
        tagLinear(tag, "Vision", b.ffn.fc2);
    }
    tag(vision.patchEmbed.perPatches, "Vision.Permute");
    tagLinear(tag, "Vision", vision.patchEmbed.project);
    tag(vision.posEmbed, "Vision.PosEmbed");

    if (auto& norm = vision.encoder.finalNorm)
        tag(*norm, "Vision.LayerNorm");
    tagLinear(tag, "Vision", vision.connector.projector.fc1);
    tagLinear(tag, "Vision", vision.connector.projector.fc2);
    for (auto& c : vision.deepConnectors)
    {
        if (c.tokenNorm)
            tag(*c.tokenNorm, "Vision.LayerNorm");
        tagLinear(tag, "Vision", c.projector.fc1);
        tagLinear(tag, "Vision", c.projector.fc2);
    }
    tag(imageCopy, "Vision.IndexCopy");

    for (auto& b : languageEncoder.blocks)
    {
        tag(b.norm1, "Language.RmsNorm");
        tagLinear(tag, "Language", b.mhAttn.projQKV);
        if (b.mhAttn.normQK)
            tag(*b.mhAttn.normQK, "Language.RmsNorm.QK");
        if (b.mhAttn.cacheMgr)
            tag(*b.mhAttn.cacheMgr, "Language.CacheManager");
        tag(b.mhAttn.attn, "Language.Attn");
        tagLinear(tag, "Language", b.mhAttn.projOut);
        tag(b.norm2, "Language.RmsNorm");
        tagLinear(tag, "Language", b.ffn.gateValue);
        tag(b.ffn.gatedMul, "Language.GatedMul");
        tagLinear(tag, "Language", b.ffn.out);
    }
    for (auto& add : languageEncoder.deepAdds)
        tag(add, "Language.IndexAdd");
    tag(embedding, "Language.Embedding");

    // The action head's pass over the backbone tokens, and what the prefill leaves the steps.
    tag(vlln, "VL.LayerNorm");
    for (auto& b : vlSelfAttention.blocks)
    {
        tag(b.norm1, "VL.LayerNorm");
        tagLinear(tag, "VL", b.mhAttn.projQKV);
        if (b.mhAttn.cacheMgr)
            tag(*b.mhAttn.cacheMgr, "VL.CacheManager");
        tag(b.mhAttn.attn, "VL.Attn");
        tagLinear(tag, "VL", b.mhAttn.projOut);
        tag(b.norm2, "VL.LayerNorm");
        tagLinear(tag, "VL", b.ffn.fc1);
        tagLinear(tag, "VL", b.ffn.fc2);
    }
    tag(imageTokens, "VL.IndexSelect");
    tag(textTokens, "VL.IndexSelect");

    for (auto* kv : { &textKv, &imageKv })
    {
        tagLinear(tag, "VL", kv->proj);
        tag(kv->perKV, "VL.Permute");
    }
    tagLinear(tag, "State", stateEncoder.fc1);
    tagLinear(tag, "State", stateEncoder.fc2);
}


// Tags by kernel shape, so same-shape nodes fall into one row.
template <>
inline void DecodeNet::defineProfileTags<"profile0">(vai::ProfileTagger& tag)
{
    for (auto& b : actionDiT.blocks)
    {
        tag(b.norm1, "Action.LayerNorm");
        if (auto* self = std::get_if<group::ActionDiTBlock::SelfAttention>(&b.attn))
        {
            tagLinear(tag, "Action", self->projQKV);
            if (self->cacheMgr)
                tag(*self->cacheMgr, "Action.CacheManager");
            tag(self->attn, "Action.Attn");
            tagLinear(tag, "Action", self->projOut);
        }
        else if (auto* cross = std::get_if<group::CrossAttention>(&b.attn))
        {
            tagLinear(tag, "Action", cross->projQ);
            tag(cross->attn, "Action.CrossAttn");
            tagLinear(tag, "Action", cross->projOut);
        }
        tag(b.norm3, "Action.LayerNorm");
        tagLinear(tag, "Action", b.ffn.fc1);
        tagLinear(tag, "Action", b.ffn.fc2);
    }
    tag(actionDiT.finalNorm, "Action.LayerNorm");

    tag(stepTable, "Action.CyclicTableReader");
    tagLinear(tag, "Action", actionEncoder.fc1);
    tagLinear(tag, "Action", actionEncoder.fc2);
    tag(catStateActions, "Action.Concat");
    tagLinear(tag, "Action", actionDecoder.fc1);
    tag(actionDecoder.fc2, "Action.VelocityHead");
}

}   // namespace model::experimental::gr00t17

#endif   // EXPERIMENTAL_GR00T17_PROFILE_H
