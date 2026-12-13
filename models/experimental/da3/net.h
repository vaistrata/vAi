/*=============================================================================
  Written by   jroot@vaistrata.com
  Model        Depth Anything 3 (Small / Base / Mono-Large / Metric-Large)
=============================================================================*/

#ifndef EXPERIMENTAL_DA3_NET_H
#define EXPERIMENTAL_DA3_NET_H

#include "groups/camera-decoder.h"
#include "groups/dpt-head.h"
#include "groups/vision-encoder.h"
#include <array>
#include <optional>
#include <string>


namespace model::experimental::da3 {


/////////////////////////////////////////////////////////////////////////////////////////
// ModelConfig - Depth Anything 3 (small / base: any-view, mono-large / metric-large: monocular)
/////////////////////////////////////////////////////////////////////////////////////////
struct ModelConfig
{
    const char* variant;                    // checkpoint folder under data/ckpts/da3/bytedance/
    uint32_t patchSize = 14;                // pixels per patch side
    std::array<uint32_t, 4> outLayers;      // the blocks whose tokens feed the head; any-view: global ones
    std::optional<uint32_t> anyViewStart;   // first block of the any-view half (alt_start); monocular: none
    uint32_t headFeatures;                  // the DPT head's width once its four maps are fused
    std::array<uint32_t, 4> headChannels;   // the head's width at each of its four stages
    bool metric = false;                    // depth is meters once multiplied by focal / 300 (scaleToMeters())

    vai::TransformerConfig trf;   // the DINOv2 encoder

    // A feature the head reads: [local, global] in the any-view half.
    constexpr uint32_t featureDim() const { return anyViewStart ? 2 * trf.embedDim : trf.embedDim; }

    static constexpr ModelConfig small()
    {
        return {
            .variant = "small",
            .outLayers = { 5, 7, 9, 11 },
            .anyViewStart = 4,
            .headFeatures = 64,
            .headChannels = { 48, 96, 192, 384 },
            .trf = vm(12, 384, true),
        };
    }
    static constexpr ModelConfig base()
    {
        return {
            .variant = "base",
            .outLayers = { 5, 7, 9, 11 },
            .anyViewStart = 4,
            .headFeatures = 128,
            .headChannels = { 96, 192, 384, 768 },
            .trf = vm(12, 768, true),
        };
    }
    static constexpr ModelConfig monoLarge()
    {
        return {
            .variant = "mono-large",
            .outLayers = { 4, 11, 17, 23 },
            .headFeatures = 256,
            .headChannels = { 256, 512, 1024, 1024 },
            .trf = vm(24, 1024, false),
        };
    }
    static constexpr ModelConfig metricLarge()
    {
        return {
            .variant = "metric-large",
            .outLayers = { 4, 11, 17, 23 },
            .headFeatures = 256,
            .headChannels = { 256, 512, 1024, 1024 },
            .metric = true,
            .trf = vm(24, 1024, false),
        };
    }

private:
    // DINOv2 ViT-*/14: 64-wide heads and a GELU MLP four times the width. The image size
    // is the run's, so the weights pin none. anyView: the any-view half's QK norm and 2D
    // RoPE, which da3's attention turns by its own Rope2D (the original's layout, the
    // camera token ahead of the grid), not by the core's Grid2D.
    static constexpr vai::TransformerConfig vm(uint32_t nBlocks, uint32_t embedDim, bool anyView)
    {
        return {
            .nBlocks = nBlocks,
            .embedDim = embedDim,
            .headDim = 64,
            .ffnHiddenDim = 4 * embedDim,
            .ffnActType = vai::ActType::Gelu,
            .normEps = 1e-6f,
            .withQkNorm = anyView,   // da3's attention: a LayerNorm (eps 1e-5), not the core's RMS norm
            .ropeCfg =
                anyView
                    ? std::optional(vai::RopeConfig{
                          .posType = vai::RopePosType::Grid2D,
                          .base = 100.0f,
                      })
                    : std::nullopt,
        };
    }
};


struct RuntimeConfig
{
    uint32_t imageHeight = 504;
    uint32_t imageWidth = 504;   // both sides multiples of the patch size, as resizeForModel() gives
    RefViewStrategy refViewStrategy = RefViewStrategy::SaddleBalanced;
};


/////////////////////////////////////////////////////////////////////////////////////////
// Net - Depth Anything 3
// Input:  inImages    [S, 3, H, W]   S views, at most maxViews for the any-view checkpoints;
//                                    RGB, ImageNet-standardized (processing.h)
// Output: depth       [S, H, W]      fp32. Any-view: up to one scale per scene.
//                                    Mono-Large: relative. Metric-Large: meters once
//                                    multiplied by focal / 300.
//         confidence  [S, H, W]      fp32, >= 1; any-view only
//         pose        [S, 9]         fp32 pose encoding, any-view only (decodePose())
//         sky         [S, H, W]      fp32, >= 0, sky where it is at least 0.3; monocular only
//         refView     [S, 1]         raw uint32, 0 at the reference view and 1 at the others;
//                                    any-view only
//
// An output the checkpoint does not produce has no boundary: asking for it is an error.
// The poses of an any-view pass are relative to its reference view (see VisionEncoder).
/////////////////////////////////////////////////////////////////////////////////////////
struct Net : public vai::NeuralNet
{
    ModelConfig modelCfg;
    RuntimeConfig runtimeCfg;

    // The views an any-view pass may bring.
    static constexpr uint32_t maxViews = node::RefViewSelect::maxViews;

    group::VisionEncoder visionEncoder;
    group::DptHead head;
    std::optional<group::CameraDecoder> cameraDecoder;

    eva::Buffer cameraRow;   // [1], the row of a view the camera token goes over

    Net(const vai::NeuralNetConfig& netCfg, const ModelConfig& modelCfg, const RuntimeConfig& runtimeCfg = {})
    : NeuralNet(netCfg)
    , modelCfg(modelCfg)
    , runtimeCfg(runtimeCfg)
    , visionEncoder({
          .base = modelCfg.trf,
          .patchSize = modelCfg.patchSize,
          .outLayers = modelCfg.outLayers,
          .anyViewStart = modelCfg.anyViewStart,
          .imageHeight = runtimeCfg.imageHeight,
          .imageWidth = runtimeCfg.imageWidth,
          .refViewStrategy = runtimeCfg.refViewStrategy,
      })
    , head({
          .features = modelCfg.headFeatures,
          .outChannels = modelCfg.headChannels,
          .dual = modelCfg.anyViewStart.has_value(),
          .inDim = modelCfg.featureDim(),
          .gridHeight = visionEncoder.gridHeight,
          .gridWidth = visionEncoder.gridWidth,
          .imageHeight = runtimeCfg.imageHeight,
          .imageWidth = runtimeCfg.imageWidth,
      })
    {
        // Built in place: a moved group keeps pointing at the slots it left behind.
        if (modelCfg.anyViewStart)
            cameraDecoder.emplace(group::CameraDecoder::Config{ .dim = modelCfg.featureDim() });

        // clang-format off
        input("inImages") - visionEncoder;
        for (uint32_t i = 0; i < group::DptHead::numStages; ++i)
        {
            const std::string feat = "feat" + std::to_string(i);
            visionEncoder/feat - feat/head;
        }
        head/"depth" - output("depth");

        if (cameraDecoder)
        {
            group::CameraDecoder& decoder = *cameraDecoder;
            head/"confidence" - output("confidence");
            visionEncoder/"camera" - decoder - output("pose");
            visionEncoder/"refView" - output("refView");
        }
        else
            head/"sky" - output("sky");
        // clang-format on

        // Each output's last node writes fp32 for the host, whatever oDefaultDtype is.
        head.depth.setODtype(vai::Dtype::Fp32, dtypeKey());
        if (head.confidence)
            head.confidence->setODtype(vai::Dtype::Fp32, dtypeKey());
        if (cameraDecoder)
            cameraDecoder->pose.setODtype(vai::Dtype::Fp32, dtypeKey());
        if (head.sky)
            head.sky->setODtype(vai::Dtype::Fp32, dtypeKey());

        visionEncoder.setGridWidth(visionEncoder.gridWidth);
        if (modelCfg.anyViewStart)
        {
            visionEncoder.setGridHeight(visionEncoder.gridHeight);

            // The camera token goes over a view's first row, the class token's.
            cameraRow = hostBuffer(1);
            *(uint32_t*)cameraRow.map() = 0;
            visionEncoder.setCameraRow(cameraRow);
        }
    }

    // One specialization per profile name, in profile.h; enableProfile<Name>() calls it.
    template <vai::FixedString Name>
    void defineProfileTags(vai::ProfileTagger& tag) = delete;

private:
    eva::Buffer hostBuffer(uint32_t words)
    {
        return device().createBuffer({
            .size = words * sizeof(uint32_t),
            .usage = eva::BUFFER_USAGE::STORAGE_BUFFER,
            .reqMemProps = eva::MEMORY_PROPERTY::HOST_VISIBLE | eva::MEMORY_PROPERTY::HOST_COHERENT,
        });
    }
};


}   // namespace model::experimental::da3

#endif   // EXPERIMENTAL_DA3_NET_H
