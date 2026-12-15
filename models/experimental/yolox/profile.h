#ifndef EXPERIMENTAL_YOLOX_PROFILE_H
#define EXPERIMENTAL_YOLOX_PROFILE_H

#include "net.h"
#include <cstdint>
#include <optional>
#include <string>

namespace model::experimental::yolox {

// Tags by kernel shape and feature-map size, so matching convs fall into one row.
template <>
inline void Net::defineProfileTags<"profile0">(vai::ProfileTagger& tag)
{
    auto tagConv = [&tag](vai::node::Convolution& conv, uint32_t spatial) {
        const auto& c = conv.config_;
        tag(conv,
            "Conv" + std::to_string(c.kernelSize) + "x" + std::to_string(c.kernelSize) + "s" +
                std::to_string(c.stride) + ".[" + std::to_string(c.inChannels) + "x" + std::to_string(c.outChannels) +
                "@" + std::to_string(spatial) + "]");
    };
    auto tagBottleneck = [&](group::Bottleneck& block, uint32_t spatial) {
        tagConv(block.conv1, spatial);
        tagConv(block.conv2, spatial);
    };
    auto tagCsp = [&](group::CSPLayer& csp, uint32_t spatial) {
        tagConv(csp.conv12, spatial);
        tag(csp.conv1, "conv1.RowSlice");
        tag(csp.conv2, "conv2.RowSlice");
        for (auto& block : csp.bottlenecks)
            tagBottleneck(block, spatial);
        tagConv(csp.conv3, spatial);
    };

    const uint32_t h = runtimeCfg.imageSize;
    tag(backbone.stem,
        "Focus.[3x" + std::to_string(backbone.stem.config_.outChannels) + "@" + std::to_string(h / 2u) + "]");
    tagConv(backbone.stage1.conv, h / 2u);
    tagCsp(backbone.stage1.csp, h / 4u);
    tagConv(backbone.stage2.conv, h / 4u);
    tagCsp(backbone.stage2.csp, h / 8u);
    tagConv(backbone.stage3.conv, h / 8u);
    tagCsp(backbone.stage3.csp, h / 16u);
    tagConv(backbone.stage4.conv, h / 16u);
    if (!backbone.stage4.spp.has_value())
        throw std::bad_optional_access();
    auto& spp = backbone.stage4.spp.value();
    tagConv(spp.conv1, h / 32u);
    tag(spp.pool5, "SPP.Pool5x5");
    tag(spp.pool9, "SPP.Pool9x9");
    tag(spp.pool13, "SPP.Pool13x13");
    tag(spp.concat, "SPP.Concat");
    tagConv(spp.conv2, h / 32u);
    tagCsp(backbone.stage4.csp, h / 32u);

    tagConv(neck.fpnConv0, h / 32u);
    tagCsp(neck.fpn0, h / 16u);
    tagConv(neck.fpnConv1, h / 16u);
    tagCsp(neck.fpn1, h / 8u);
    tagConv(neck.panConv0, h / 8u);
    tagCsp(neck.pan0, h / 16u);
    tagConv(neck.panConv1, h / 16u);
    tagCsp(neck.pan1, h / 32u);

    for (uint32_t i = 0; i < 3u; ++i)
    {
        const uint32_t spatial = h / (8u << i);
        tagConv(head.stem[i], spatial);
        tagConv(head.fusedConv[i], spatial);
        tag(head.clsSlice[i], "clsConv1.RowSlice");
        tag(head.regSlice[i], "regConv1.RowSlice");
        tagConv(head.clsConv2[i], spatial);
        tagConv(head.clsPred[i], spatial);
        tagConv(head.regConv2[i], spatial);
        tagConv(head.regObjPred[i], spatial);
    }
    tag(detector, "Decode");
}

}   // namespace model::experimental::yolox

#endif   // EXPERIMENTAL_YOLOX_PROFILE_H
