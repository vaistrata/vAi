#ifndef EXPERIMENTAL_RTDETRV2_PROFILE_H
#define EXPERIMENTAL_RTDETRV2_PROFILE_H

#include "net.h"
#include <cstdint>
#include <string>

namespace model::experimental::rtdetrv2 {

// Tags by stage and input shape, so matching nodes fall into one row.
template <>
inline void Net::defineProfileTags<"profile0">(vai::ProfileTagger& tag)
{
    auto tagConv = [&tag](vai::node::Convolution& node, const std::string& stage, uint32_t spatial) {
        const auto& cfg = node.config_;
        tag(node,
            stage + ".Conv" + std::to_string(cfg.kernelSize) + "x" + std::to_string(cfg.kernelSize) + "s" +
                std::to_string(cfg.stride) + ".[" + std::to_string(cfg.inChannels) + "x" +
                std::to_string(cfg.outChannels) + "@" + std::to_string(spatial) + "]");
    };
    auto tagLinear = [&tag](vai::node::Linear& node, const std::string& stage, uint32_t tokens) {
        tag(node,
            stage + ".Linear.[" + std::to_string(tokens) + "x" + std::to_string(node.config_.inDim) + "x" +
                std::to_string(node.config_.outDim) + "]");
    };
    auto tagAttention =
        [&](group::MultiHeadAttention<QkvLayout::Separate>& attention, const std::string& stage, uint32_t tokens) {
            tagLinear(attention.toQK, stage, tokens);
            tagLinear(attention.toV, stage, tokens);
            tagLinear(attention.toOut, stage, tokens);
            tag(attention.attn,
                stage + ".Attention.[" + std::to_string(tokens) + "x" + std::to_string(attention.D) + "]");
            if (attention.posAdd)
                tag(*attention.posAdd, stage + ".PositionAdd");
        };
    auto tagCsp = [&](group::CSPLayer& csp, uint32_t spatial) {
        tagConv(csp.conv1, "Encoder", spatial);
        tagConv(csp.conv2, "Encoder", spatial);
        tagConv(csp.repVgg0, "Encoder", spatial);
        tagConv(csp.repVgg1, "Encoder", spatial);
        tagConv(csp.repVgg2, "Encoder", spatial);
        if (csp.optionConv)
            tagConv(*csp.optionConv, "Encoder", spatial);
    };

    uint32_t spatial = 640;
    tagConv(backbone.stem0, "Backbone", spatial);
    spatial /= backbone.stem0.config_.stride;
    tagConv(backbone.stem1, "Backbone", spatial);
    spatial /= backbone.stem1.config_.stride;
    tagConv(backbone.stem2, "Backbone", spatial);
    spatial /= backbone.stem2.config_.stride;
    tag(backbone.maxPool, "Backbone.MaxPool");
    spatial /= 2;
    for (auto& block : backbone.blocks)
    {
        uint32_t shortcutSpatial = spatial;
        for (auto& conv : block.main)
        {
            tagConv(conv, "Backbone", spatial);
            spatial /= conv.config_.stride;
        }
        if (auto& avgPool = block.avgPool; avgPool.has_value())
        {
            tag(*avgPool, "Backbone.AveragePooling");
            shortcutSpatial /= 2;
        }
        if (auto& shortcut = block.shortcut; shortcut.has_value())
            tagConv(*shortcut, "Backbone", shortcutSpatial);
    }

    tagConv(encoder.proj0, "Encoder", 80);
    tagConv(encoder.proj1, "Encoder", 40);
    tagConv(encoder.proj2, "Encoder", 20);
    tag(encoder.toHWC, "Encoder.Permute");
    tag(encoder.toCHW, "Encoder.Permute");
    auto& layer = encoder.encoder;
    tagAttention(layer.attention, "Encoder", 400);
    tagLinear(layer.fc1, "Encoder", 400);
    tagLinear(layer.fc2, "Encoder", 400);
    tag(layer.norm1, "Encoder.LayerNorm");
    tag(layer.norm2, "Encoder.LayerNorm");
    tag(layer.sum1, "Encoder.Add");
    tag(layer.sum2, "Encoder.Add");
    tag(layer.gelu, "Encoder.GELU");
    tagConv(encoder.fpnConv0, "Encoder", 20);
    tagConv(encoder.panConv0, "Encoder", 80);
    tagCsp(encoder.fpn0, 40);
    tagCsp(encoder.pan0, 40);
    tag(encoder.upsample0, "Encoder.Upsample");
    tag(encoder.fpnConcat0, "Encoder.Concat");
    tag(encoder.panConcat0, "Encoder.Concat");
    tagConv(encoder.fpnConv1, "Encoder", 40);
    tagConv(encoder.panConv1, "Encoder", 40);
    tagCsp(encoder.fpn1, 80);
    tagCsp(encoder.pan1, 20);
    tag(encoder.upsample1, "Encoder.Upsample");
    tag(encoder.fpnConcat1, "Encoder.Concat");
    tag(encoder.panConcat1, "Encoder.Concat");

    tagConv(proj0, "DecoderInput", 80);
    tag(tokenPermute0, "DecoderInput.Permute");
    tagConv(proj1, "DecoderInput", 40);
    tag(tokenPermute1, "DecoderInput.Permute");
    tagConv(proj2, "DecoderInput", 20);
    tag(tokenPermute2, "DecoderInput.Permute");
    tag(memory, "DecoderInput.Concat");

    tagLinear(querySelection.proj, "QuerySelection", 8400);
    tagLinear(querySelection.classHead, "QuerySelection", 8400);
    tag(querySelection.norm, "QuerySelection.LayerNorm");
    tagLinear(querySelection.bbox0, "QuerySelection", 300);
    tagLinear(querySelection.bbox1, "QuerySelection", 300);
    tagLinear(querySelection.bbox2, "QuerySelection", 300);
    tag(querySelection.anchorAdd, "QuerySelection.AnchorAdd");
    tag(querySelection.queryScore, "QuerySelection.Score");
    tag(querySelection.topk, "QuerySelection.TopK");
    tag(querySelection.querySelect, "QuerySelection.GatherMemory");
    tag(querySelection.anchorSelect, "QuerySelection.GatherAnchors");

    tagLinear(decoder.valueProjection, "Decoder.CrossAttention.Values", 8400);
    tag(decoder.initBoxes, "Decoder.InitBoxes.Sigmoid");
    for (auto& block : decoder.blocks)
    {
        auto& layer = block.layer;
        tagLinear(block.pos0, "Decoder.Position", 300);
        tagLinear(block.pos1, "Decoder.Position", 300);
        tagAttention(layer.self, "Decoder.SelfAttention", 300);
        auto& cross = layer.cross;
        tag(cross.queryPosAdd, "Decoder.CrossAttention.PositionAdd");
        tagLinear(cross.offsets, "Decoder.CrossAttention", 300);
        tagLinear(cross.logits, "Decoder.CrossAttention", 300);
        tagLinear(cross.out, "Decoder.CrossAttention", 300);
        tag(cross.attnCore, "Decoder.CrossAttention.DeformableAttention");
        tag(layer.sum1, "Decoder.Add");
        tag(layer.sum2, "Decoder.Add");
        tag(layer.sum3, "Decoder.Add");
        tag(layer.norm1, "Decoder.LayerNorm");
        tag(layer.norm2, "Decoder.LayerNorm");
        tag(layer.norm3, "Decoder.LayerNorm");
        tagLinear(layer.fc1, "Decoder.FFN", 300);
        tagLinear(layer.fc2, "Decoder.FFN", 300);
        tagLinear(block.bbox0, "Decoder.Box", 300);
        tagLinear(block.bbox1, "Decoder.Box", 300);
        tagLinear(block.bbox2, "Decoder.Box", 300);
        tag(block.refine, "Decoder.Box.Refine");
        if (block.classHead)
            tagLinear(*block.classHead, "Decoder.ClassHead", 300);
    }
}

}   // namespace model::experimental::rtdetrv2

#endif   // EXPERIMENTAL_RTDETRV2_PROFILE_H
