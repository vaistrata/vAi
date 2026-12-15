#ifndef EXPERIMENTAL_DA3_PROFILE_H
#define EXPERIMENTAL_DA3_PROFILE_H

#include "net.h"
#include <cstdint>
#include <string>

namespace model::experimental::da3 {

// Tags by kernel shape, so same-shape nodes across the encoder or the head fall into one row.
template <>
inline void Net::defineProfileTags<"profile0">(vai::ProfileTagger& tag)
{
    auto tagLin = [&tag](const char* part, vai::node::Linear& linear) {
        const auto& c = linear.config_;
        tag(linear, std::string(part) + ".Linear.[" + std::to_string(c.inDim) + "x" + std::to_string(c.outDim) + "]");
    };

    // The any-view half adds the QK norm and the RoPE, and its odd blocks attend across the views.
    auto& vision = visionEncoder;

    tag(vision.patchEmbed.perPatches, "Encoder.Permute");
    tagLin("Encoder", vision.patchEmbed.project);
    tag(vision.classToken, "Encoder.Expand");
    tag(vision.withClass, "Encoder.Concat");
    tag(vision.posEmbed, "Encoder.InterpPosEmbed");
    if (vision.refViewSelect && vision.cameraToken && vision.cameraCopy)
    {
        tag(*vision.refViewSelect, "Encoder.RefViewSelect");
        tag(*vision.cameraToken, "Encoder.Embedding");
        tag(*vision.cameraCopy, "Encoder.IndexCopy");
    }

    for (uint32_t i = 0; i < modelCfg.trf.nBlocks; ++i)
    {
        auto& b = vision.blocks[i];
        tag(b.norm1, "Encoder.LayerNorm");
        tagLin("Encoder", b.mhAttn.projQKV);
        if (b.mhAttn.sliceQ && b.mhAttn.sliceK && b.mhAttn.sliceV)
        {
            tag(*b.mhAttn.sliceQ, "Encoder.Slice");
            tag(*b.mhAttn.sliceK, "Encoder.Slice");
            tag(*b.mhAttn.sliceV, "Encoder.Slice");
        }
        if (b.mhAttn.normQ && b.mhAttn.normK)
        {
            tag(*b.mhAttn.normQ, "Encoder.LayerNorm.QK");
            tag(*b.mhAttn.normK, "Encoder.LayerNorm.QK");
        }
        if (b.mhAttn.ropeQ && b.mhAttn.ropeK)
        {
            tag(*b.mhAttn.ropeQ, "Encoder.Rope2D");
            tag(*b.mhAttn.ropeK, "Encoder.Rope2D");
        }
        tag(b.mhAttn.attn,
            group::isGlobalBlock(modelCfg.anyViewStart, i) ? "Encoder.Attn.global" : "Encoder.Attn.local");
        tagLin("Encoder", b.mhAttn.projOut);
        tag(b.ls1, "Encoder.EleAffine");
        tag(b.norm2, "Encoder.LayerNorm");
        tagLin("Encoder", b.ffn.fc1);
        tagLin("Encoder", b.ffn.fc2);
        tag(b.ls2, "Encoder.EleAffine");
    }
    for (auto& norm : vision.outNorm)
        tag(norm, "Encoder.LayerNorm");
    for (auto& cat : vision.catLocal)
        tag(cat, "Encoder.Concat");
    for (auto& slice : vision.patchTokens)
        tag(slice, "Encoder.Slice");

    // One row per conv kernel, stride and Ci x Co.
    auto tagConv = [&tag](vai::node::Convolution& conv) {
        const auto& c = conv.config_;
        tag(conv,
            "Head.Conv" + std::to_string(c.kernelSize) + "x" + std::to_string(c.kernelSize) + "s" +
                std::to_string(c.stride) + ".[" + std::to_string(c.inChannels) + "x" + std::to_string(c.outChannels) +
                "]");
    };
    auto tagUnit = [&](group::ResidualConvUnit& unit) {
        tag(unit.act, "Head.Relu");
        tagConv(unit.conv1);
        tagConv(unit.conv2);
    };

    for (auto& norm : head.tokenNorm)
        tag(norm, "Head.LayerNorm");
    for (auto& planes : head.toPlanes)
        tag(planes, "Head.Permute");
    for (auto& project : head.project)
        tagConv(project);
    for (auto& add : head.positionAdd)
        if (add)
            tag(*add, "Head.UvPosEmbed");
    for (auto& up : head.upsample)
    {
        const auto& c = up.config_;
        tag(up,
            "Head.ConvTranspose" + std::to_string(c.kernelSize) + "x" + std::to_string(c.kernelSize) + ".[" +
                std::to_string(c.inChannels) + "x" + std::to_string(c.outChannels) + "]");
    }
    tagConv(head.reduce);
    for (auto& conv : head.layerRn)
        tagConv(conv);
    for (auto& fusion : head.refine)
    {
        if (fusion.skipUnit && fusion.merge)
        {
            tagUnit(*fusion.skipUnit);
            tag(*fusion.merge, "Head.Add");
        }
        tagUnit(fusion.unit);
        tag(fusion.resize, "Head.BilinearResize");
        tagConv(fusion.outConv);
    }
    tagConv(head.outputConv1);
    tag(head.toImage, "Head.BilinearResize");
    if (head.positionShift)
        tag(*head.positionShift, "Head.UvPosEmbed");
    tagConv(head.depthConv1);
    tagConv(head.depthConv2);
    tag(head.depth, "Head.Exp");
    if (head.confidence)
        tag(*head.confidence, "Head.Exp");
    if (head.skyConv1 && head.sky)
    {
        tagConv(*head.skyConv1);
        tagConv(*head.sky);
    }

    // Only the any-view checkpoints have the camera decoder.
    if (cameraDecoder)
    {
        auto& camera = *cameraDecoder;
        tagLin("Camera", camera.fc1);
        tagLin("Camera", camera.fc2);
        tagLin("Camera", camera.translation);
        tagLin("Camera", camera.rotation);
        tagLin("Camera", camera.fov);
        tag(camera.pose, "Camera.Concat");
    }
}

}   // namespace model::experimental::da3

#endif   // EXPERIMENTAL_DA3_PROFILE_H
