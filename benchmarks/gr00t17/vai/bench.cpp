#include "models/experimental/gr00t17/net.h"
#include "models/experimental/gr00t17/nvidia-weights.h"
#include "../common/vla-config.h"
#include "bench-utils.h"
#include <cstdio>
#include <exception>
#include <string_view>

namespace gr00t = model::experimental::gr00t17;
namespace common = bench::gr00t17;


int main(int argc, char** argv)
try
{
    constexpr auto& config = common::vlaConfigs::libero10;
    constexpr auto model = gr00t::ModelConfig::get(config.embodiment);
    static_assert(std::string_view(model.variant) == config.checkpoint);
    static_assert(model.embodiment.frameCount() == config.cameras && model.tokensPerImage() == config.tokensPerImage);
    static_assert(model.embodiment.visionInputSize().width == config.imageSize);
    static_assert(model.embodiment.visionInputSize().height == config.imageSize);
    static_assert(model.stateDim == common::Gr00tModel::stateDim && model.embodiment.stateWidth() == config.stateWidth);
    static_assert(model.actionDim == common::Gr00tModel::actionDim && model.actionChunk == config.actionChunk);
    static_assert(
        model.embodiment.actionSteps == config.actionSteps && model.embodiment.actionWidth() == config.actionWidth);

    VLABenchOptions options;
    if (!common::parseBenchOptions(argc, argv, config, options))
        return 0;

    const auto inputs = common::prepareInputs(config);
    const auto device = vai::getVaiDevice();
    printf("device: vendorID 0x%04x, deviceID 0x%04x\n", device.vendorID(), device.deviceID());
    common::printVlaConfig(config, inputs);

    gr00t::Net net(
        { .device = device, .wDefaultDtype = vai::Dtype::Fp16, .oDefaultDtype = vai::Dtype::Fp16 },
        model,
        { .maxTokens = common::Gr00tModel::maxPromptTokens, .denoiseSteps = config.denoiseSteps });
    loadWeights<"nvidia">(net);

    const auto promptLength = static_cast<uint32_t>(inputs.tokens.size());
    vai::Tensor images({ config.cameras, common::Gr00tModel::imageChannels, config.imageSize, config.imageSize });
    vai::Tensor tokens({ promptLength });
    vai::Tensor state({ 1, model.stateDim });
    vai::Tensor action({ model.actionChunk, model.actionDim });

    auto predict = [&] {
        images.setData(inputs.pixels.data());
        tokens.setData(inputs.tokens.data());
        state.setData(inputs.state.data());
        action.setData(inputs.noise.data());
        net.predict(images, tokens, state, &action);
        action.downloadToHost();
    };

    return runVLABench(
        "vAi",
        int(config.imageTokens()),
        int(promptLength - config.imageTokens()),
        options,
        model.actionChunk,
        model.actionDim,
        predict,
        [&] { return action.getData<float>(); });
}
catch (const std::exception& e)
{
    fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
