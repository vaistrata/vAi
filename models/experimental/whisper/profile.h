#ifndef EXPERIMENTAL_WHISPER_PROFILE_H
#define EXPERIMENTAL_WHISPER_PROFILE_H

#include "net.h"
#include <cstdint>
#include <string>

namespace model::experimental::whisper {

// Tags by kernel shape, so same-shape nodes fall into one row.
template <>
inline void Net::defineProfileTags<"profile0">(vai::ProfileTagger& tag)
{
    const uint32_t D = modelCfg.embedDim();
    const uint32_t V = modelCfg.vocabSize;

    auto lin = [](uint32_t in, uint32_t out) {
        return "Linear.[" + std::to_string(in) + "x" + std::to_string(out) + "]";
    };

    auto& enc = encoder;
    tag(enc.conv1, "Conv");
    tag(enc.conv2, "Conv");
    for (auto& b : enc.transformer.blocks)
    {
        tag(b.norm1, "LayerNorm");
        tag(b.mhAttn.projQ, lin(D, D));
        tag(b.mhAttn.projK, lin(D, D));
        tag(b.mhAttn.projV, lin(D, D));
        tag(b.mhAttn.attn, "Attn");
        tag(b.mhAttn.projOut, lin(D, D));
        tag(b.norm2, "LayerNorm");
        tag(b.ffn.fc1, lin(D, 4 * D));
        tag(b.ffn.fc2, lin(4 * D, D));
    }
    if (auto& norm = enc.transformer.finalNorm)
        tag(*norm, "LayerNorm");
    for (size_t i = 0; i < enc.crossK.size(); ++i)
    {
        tag(enc.crossK[i], "CrossKV " + lin(D, D));
        tag(enc.crossV[i], "CrossKV " + lin(D, D));
    }

    auto& dec = decoder;
    for (auto& b : dec.layers)
    {
        tag(b.selfNorm, "LayerNorm");
        tag(b.selfAttn.projQ, lin(D, D));
        tag(b.selfAttn.projK, lin(D, D));
        tag(b.selfAttn.projV, lin(D, D));
        tag(b.selfAttn.attn, "SelfAttn");
        tag(b.selfAttn.projOut, lin(D, D));
        tag(b.crossNorm, "LayerNorm");
        tag(b.crossQ, lin(D, D));
        tag(b.crossAttn, "CrossAttn");
        tag(b.crossOut, lin(D, D));
        tag(b.ffnNorm, "LayerNorm");
        tag(b.ffn.fc1, lin(D, 4 * D));
        tag(b.ffn.fc2, lin(4 * D, D));
    }
    tag(dec.finalNorm, "LayerNorm");
    tag(dec.lmHead, lin(D, V));
    tag(dec.argmax, "Argmax");
}

}   // namespace model::experimental::whisper

#endif   // EXPERIMENTAL_WHISPER_PROFILE_H
