#ifndef PRODUCTION_ACT_PROFILE_H
#define PRODUCTION_ACT_PROFILE_H

#include "net.h"
#include <cstdint>
#include <string>

namespace model::production::act {

// Tags by kernel shape, so same-shape nodes across a tower fall into one row.
template <>
inline void Net::defineProfileTags<"profile0">(vai::ProfileTagger& tag)
{
    auto lin = [](const char* tower, uint32_t in, uint32_t out) {
        return std::string(tower) + ".Linear.[" + std::to_string(in) + "x" + std::to_string(out) + "]";
    };

    // One row per conv kernel, stride and Ci x Co.
    auto tagConv = [&tag](const vai::node::Convolution& conv) {
        const auto& c = conv.config_;
        tag(conv,
            "Vision.Conv" + std::to_string(c.kernelSize) + "x" + std::to_string(c.kernelSize) + "s" +
                std::to_string(c.stride) + ".[" + std::to_string(c.inChannels) + "x" + std::to_string(c.outChannels) +
                "]");
    };

    const uint32_t D = modelCfg.embedDim;
    const uint32_t Dff = modelCfg.ffnHiddenDim;

    tagConv(imageEncoder.conv1.conv);
    tag(imageEncoder.maxPool, "Vision.MaxPool");
    for (auto& b : imageEncoder.blocks)
    {
        tagConv(b.conv1.conv);
        tagConv(b.conv2.conv);
        if (b.shortcut)
            tagConv(b.shortcut->conv);
    }
    tag(transpose, "Vision.Permute");
    tag(imageProj, lin("Vision", vai::group::ResNet18::outChannels, D));

    tag(latentStateProj, lin("Encoder", modelCfg.stateDim, 2 * D));
    tag(catTokens, "Encoder.Concat");
    for (auto& b : encoder)
    {
        tag(b.mhAttn.projQKV, lin("Encoder", D, 3 * D));
        if (b.mhAttn.cacheMgr)
            tag(*b.mhAttn.cacheMgr, "Encoder.CacheManager");
        tag(b.mhAttn.attn, "Encoder.Attn");
        tag(b.mhAttn.projOut, lin("Encoder", D, D));
        tag(b.norm1, "Encoder.LayerNorm");
        tag(b.ffn.fc1, lin("Encoder", D, Dff));
        tag(b.ffn.fc2, lin("Encoder", Dff, D));
        tag(b.norm2, "Encoder.LayerNorm");
    }

    auto& dec = decoder;
    tag(dec.projKV, lin("Decoder", D, 2 * D));
    tag(dec.perKV, "Decoder.Permute");
    tag(dec.attn, "Decoder.Attn");
    tag(dec.projOut, lin("Decoder", D, D));
    tag(dec.norm1, "Decoder.LayerNorm");
    tag(dec.ffn.fc1, lin("Decoder", D, Dff));
    tag(dec.ffn.fc2, lin("Decoder", Dff, D));
    tag(dec.norm2, "Decoder.LayerNorm");
    tag(decoderNorm, "Decoder.LayerNorm");
    tag(actionHead, lin("Decoder", D, modelCfg.actionDim));
}

}   // namespace model::production::act

#endif   // PRODUCTION_ACT_PROFILE_H
