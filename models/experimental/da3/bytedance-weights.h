/*=============================================================================
  Written by   jroot@vaistrata.com
  Checkpoint   Each variant reads data/ckpts/da3/bytedance/<ModelConfig::variant>/model.safetensors,
               taken from the matching repo on HuggingFace:
                 small          depth-anything/DA3-SMALL
                 base           depth-anything/DA3-BASE
                 mono-large     depth-anything/DA3MONO-LARGE
                 metric-large   depth-anything/DA3METRIC-LARGE
=============================================================================*/

#ifndef EXPERIMENTAL_DA3_BYTEDANCE_WEIGHTS_H
#define EXPERIMENTAL_DA3_BYTEDANCE_WEIGHTS_H

#include "net.h"
#include "vai/engine/weights.h"
#include <string>


namespace model::experimental::da3::bytedance {

/////////////////////////////////////////////////////////////////////////////////////////
// Weight loading - maps HuggingFace safetensors key names to model members
//
// cam_enc and the head's *_aux branch stay unloaded: the net takes no posed input
// and estimates no rays.
/////////////////////////////////////////////////////////////////////////////////////////
inline void loadWeights(Net& net, const vai::Checkpoint& ckpt)
{
    // Weights load at the net's wDefaultDtype; norm and LayerScale coefficients and the
    // tables their kernels read as fp32.
    const vai::Dtype wDt = net.config().wDefaultDtype;
    const vai::Dtype normDt = vai::Dtype::Fp32;

    const ModelConfig& cfg = net.modelCfg;
    const uint32_t D = cfg.trf.embedDim;

    auto loadLin = [&](vai::node::Linear& lin, const std::string& prefix) {
        lin["weight"] = vai::Tensor(ckpt[prefix + ".weight"], wDt);
        lin["bias"] = vai::Tensor(ckpt[prefix + ".bias"], wDt);
    };

    auto loadLayerNorm = [&](vai::node::LayerNorm& ln, const std::string& prefix) {
        ln["scale"] = vai::Tensor(ckpt[prefix + ".weight"], normDt);
        ln["shift"] = vai::Tensor(ckpt[prefix + ".bias"], normDt);
    };

    auto loadConv = [&](vai::node::Convolution& conv, const std::string& prefix, bool hasBias = true) {
        conv["weight"] = vai::Tensor(ckpt[prefix + ".weight"], wDt);
        if (hasBias)
            conv["bias"] = vai::Tensor(ckpt[prefix + ".bias"], wDt);
    };

    // Vision encoder
    {
        const std::string root = "model.backbone.pretrained.";
        auto& vision = net.visionEncoder;

        // pos_embed is [1, 1 + side * side, D]: the class token's position, then the grid's.
        {
            auto& patch = vision.patchEmbed;
            patch.project["weight"] = vai::Tensor(ckpt[root + "patch_embed.proj.weight"], wDt).reshape({ D, patch.K });
            patch.project["bias"] = vai::Tensor(ckpt[root + "patch_embed.proj.bias"], wDt);
            vision.classToken["in0"] =
                vai::Tensor(ckpt[root + "cls_token"], net.config().oDefaultDtype).reshape({ 1, D });

            vai::Tensor pos(ckpt[root + "pos_embed"], wDt);
            vision.posEmbed["table"] = pos.reshape({ pos.shape()[1], D });
        }

        // The camera token: row 0 for the reference view, row 1 for every other.
        if (vision.cameraToken)
            (*vision.cameraToken)["weight"] =
                vai::Tensor(ckpt[root + "camera_token"], vai::Dtype::Fp32).reshape({ 2, D });

        for (uint32_t i = 0; i < cfg.trf.nBlocks; ++i)
        {
            const std::string prefix = root + "blocks." + std::to_string(i) + ".";
            auto& block = vision.blocks[i];

            loadLayerNorm(block.norm1, prefix + "norm1");
            loadLayerNorm(block.norm2, prefix + "norm2");

            // qkv is already [3][H][Dh] over its output rows, the order the block splits in.
            loadLin(block.mhAttn.projQKV, prefix + "attn.qkv");
            if (block.mhAttn.normQ && block.mhAttn.normK)
            {
                loadLayerNorm(*block.mhAttn.normQ, prefix + "attn.q_norm");
                loadLayerNorm(*block.mhAttn.normK, prefix + "attn.k_norm");
            }
            loadLin(block.mhAttn.projOut, prefix + "attn.proj");
            block.mhAttn.projOut["scale"] = vai::Tensor(ckpt[prefix + "ls1.gamma"], normDt);

            loadLin(block.ffn.fc1, prefix + "mlp.fc1");
            loadLin(block.ffn.fc2, prefix + "mlp.fc2");
            block.ffn.fc2["scale"] = vai::Tensor(ckpt[prefix + "ls2.gamma"], normDt);
        }

        // One closing norm, applied at each tapped block.
        {
            const vai::Tensor scale(ckpt[root + "norm.weight"], normDt);
            const vai::Tensor shift(ckpt[root + "norm.bias"], normDt);
            for (auto& norm : vision.outNorm)
            {
                norm["scale"] = scale;
                norm["shift"] = shift;
            }
        }
    }

    // Head
    {
        const std::string root = "model.head.";
        const std::string scratch = root + "scratch.";
        auto& head = net.head;
        const bool dual = cfg.anyViewStart.has_value();

        if (dual)
        {
            const vai::Tensor scale(ckpt[root + "norm.weight"], normDt);
            const vai::Tensor shift(ckpt[root + "norm.bias"], normDt);
            for (auto& norm : head.tokenNorm)
            {
                norm["scale"] = scale;
                norm["shift"] = shift;
            }
        }

        for (uint32_t i = 0; i < group::DptHead::numStages; ++i)
        {
            const std::string projectKey = root + "projects." + std::to_string(i);
            loadConv(head.project[i], projectKey);

            if (i < head.upsample.size())
            {
                const std::string key = root + "resize_layers." + std::to_string(i);
                head.upsample[i]["weight"] = vai::Tensor(ckpt[key + ".weight"], wDt);
                head.upsample[i]["bias"] = vai::Tensor(ckpt[key + ".bias"], wDt);
            }

            loadConv(head.layerRn[i], scratch + "layer" + std::to_string(i + 1) + "_rn", false);

            const std::string refine = scratch + "refinenet" + std::to_string(i + 1) + ".";
            auto& fusion = head.refine[i];
            if (fusion.skipUnit)
            {
                loadConv(fusion.skipUnit->conv1, refine + "resConfUnit1.conv1");
                loadConv(fusion.skipUnit->conv2, refine + "resConfUnit1.conv2");
            }
            loadConv(fusion.unit.conv1, refine + "resConfUnit2.conv1");
            loadConv(fusion.unit.conv2, refine + "resConfUnit2.conv2");
            loadConv(fusion.outConv, refine + "out_conv");
        }
        loadConv(head.reduce, root + "resize_layers.3");

        loadConv(head.outputConv1, scratch + "output_conv1");
        loadConv(head.depthConv1, scratch + "output_conv2.0");
        loadConv(head.depthConv2, scratch + "output_conv2.2");

        if (head.skyConv1 && head.sky)
        {
            loadConv(*head.skyConv1, scratch + "sky_output_conv2.0");
            loadConv(*head.sky, scratch + "sky_output_conv2.2");
        }
    }

    // Camera decoder
    if (net.cameraDecoder)
    {
        const std::string root = "model.cam_dec.";
        auto& decoder = *net.cameraDecoder;
        loadLin(decoder.fc1, root + "backbone.0");
        loadLin(decoder.fc2, root + "backbone.2");
        loadLin(decoder.translation, root + "fc_t");
        loadLin(decoder.rotation, root + "fc_qvec");
        loadLin(decoder.fov, root + "fc_fov.0");
    }
}

}   // namespace model::experimental::da3::bytedance


// loadWeights<"bytedance">(net) — composes the path in Checkpoint and loads it.
template <>
inline void loadWeights<"bytedance", model::experimental::da3::Net>(model::experimental::da3::Net& net)
{
    const std::string dir = std::string(VAI_DATA_DIR "/ckpts/da3/bytedance/") + net.modelCfg.variant;
    model::experimental::da3::bytedance::loadWeights(net, vai::Checkpoint(dir));
}

#endif   // EXPERIMENTAL_DA3_BYTEDANCE_WEIGHTS_H
