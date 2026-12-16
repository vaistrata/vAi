#ifndef EXPERIMENTAL_PI05_PROFILE_H
#define EXPERIMENTAL_PI05_PROFILE_H

#include "net.h"
#include <string>

namespace model::experimental::pi05 {

// Tags a linear under `tower` by its kernel shape.
inline void tagLinear(vai::ProfileTagger& tag, const std::string& tower, const vai::node::Linear& linear)
{
    const auto& c = linear.config_;
    tag(linear, tower + ".Linear.[" + std::to_string(c.inDim) + "x" + std::to_string(c.outDim) + "]");
}


// Tags a Gemma stack's blocks under `tower`.
template <typename Stack>
void tagGemma(vai::ProfileTagger& tag, const std::string& tower, Stack& gemma)
{
    for (auto& b : gemma.blocks)
    {
        auto& a = b.mhAttn;
        tag(b.norm1, tower + ".RmsNorm");
        tagLinear(tag, tower, a.projQKV);
        if (a.cacheMgr)
            tag(*a.cacheMgr, tower + ".CacheManager");
        tag(a.attn, tower + ".Attn");
        tagLinear(tag, tower, a.projOut);
        tag(b.norm2, tower + ".RmsNorm");
        tagLinear(tag, tower, b.ffn.gateValue);
        tag(b.ffn.gatedMul, tower + ".GatedMul");
        tagLinear(tag, tower, b.ffn.out);
    }
}


// Tags by kernel shape, so same-shape nodes across a tower fall into one row.
template <>
inline void PrefillNet::defineProfileTags<"profile0">(vai::ProfileTagger& tag)
{
    for (auto& b : visionEncoder.blocks)
    {
        tag(b.norm1, "Vision.LayerNorm");
        tagLinear(tag, "Vision", b.mhAttn.projQKV);
        tag(b.mhAttn.attn, "Vision.Attn");
        tagLinear(tag, "Vision", b.mhAttn.projOut);
        tag(b.norm2, "Vision.LayerNorm");
        tagLinear(tag, "Vision", b.ffn.fc1);
        tagLinear(tag, "Vision", b.ffn.fc2);
    }
    tag(patchEmbed.perPatches, "Vision.Permute");
    tagLinear(tag, "Vision", patchEmbed.project);
    if (auto& norm = visionEncoder.finalNorm)
        tag(*norm, "Vision.LayerNorm");
    tagLinear(tag, "Vision", projector);

    tagGemma(tag, "Language", languageEncoder);
    if (auto& norm = languageEncoder.finalNorm)
        tag(*norm, "Language.RmsNorm");
    tag(promptEmbed, "Language.Embedding");
}


// Tags by kernel shape, so same-shape nodes fall into one row.
template <>
inline void DecodeNet::defineProfileTags<"profile0">(vai::ProfileTagger& tag)
{
    tagGemma(tag, "Action", actionDecoder);
    tag(actionDecoder.finalNorm, "Action.RmsNorm");

    // The expert's gated residuals, EleAffine in place of Gemma's folded adds.
    for (auto& b : actionDecoder.blocks)
    {
        tag(b.fma1, "Action.EleAffine");
        tag(b.fma2, "Action.EleAffine");
    }

    tag(actionProj, "Action.ActionProj");
    tag(condTable, "Action.CyclicTableReader");
    tag(velocityHead, "Action.VelocityHead");
}

}   // namespace model::experimental::pi05

#endif   // EXPERIMENTAL_PI05_PROFILE_H
