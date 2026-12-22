#include "net.h"
#include "nvidia-weights.h"
#include "../common/vla-config.h"
#include "bench-utils.h"
#include "vulkan-timer.h"
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string_view>
#include <vector>

namespace gr00t = model::experimental::gr00t17;
namespace common = bench::gr00t17;


void usage(const char* argv0)
{
    fprintf(
        stderr,
        "usage: %s [--referenceInputs DIR] [--showActions] [--atol N] [--rtol N] [--warmup N] [--reps N]\n",
        argv0);
    fprintf(stderr, "  --referenceInputs  save FP32 images and noise for reference.py and exit before GPU setup\n");
    fprintf(stderr, "  --showActions  print the first five actions after the table\n");
    fprintf(
        stderr,
        "  --atol/--rtol  tolerances against %s (default: 0.002 / 0.001)\n",
        common::xdofConfig.referencePath().string().c_str());
    fprintf(stderr, "  --warmup/--reps  untimed and timed predictions (default: 3 / 20)\n");
}


int main(int argc, char** argv)
{
    constexpr auto& config = common::xdofConfig;
    constexpr auto model = gr00t::ModelConfig::get(config.embodiment.name);
    constexpr auto size = model.embodiment.visionInputSize();
    static_assert(model.embodiment.frameCount() == config.frames && model.tokensPerImage() == config.tokensPerImage);
    static_assert(size.width == config.imageWidth && size.height == config.imageHeight);
    static_assert(model.stateDim == common::Gr00tModel::stateDim && model.embodiment.stateWidth() == config.stateWidth);
    static_assert(model.actionDim == common::Gr00tModel::actionDim && model.actionChunk == config.actionChunk);
    static_assert(
        model.embodiment.actionSteps == config.actionSteps && model.embodiment.actionWidth() == config.actionWidth);
    static_assert(std::string_view(model.variant) == config.checkpoint);

    VLABenchOptions options;
    const char* referenceDir = nullptr;

    for (int i = 1; i < argc; ++i)
    {
        if (!strcmp(argv[i], "--showActions"))
        {
            options.showActions = true;
            continue;
        }
        if (!strcmp(argv[i], "--help"))
        {
            usage(argv[0]);
            return 0;
        }
        if (!strcmp(argv[i], "--referenceInputs"))
        {
            if (++i == argc || !*argv[i])
            {
                fprintf(stderr, "error: --referenceInputs needs a path\n");
                usage(argv[0]);
                return 1;
            }
            referenceDir = argv[i];
            continue;
        }
        if (!strcmp(argv[i], "--atol") || !strcmp(argv[i], "--rtol"))
        {
            const char* key = argv[i];
            if (++i == argc)
            {
                fprintf(stderr, "error: %s needs a value\n", key);
                usage(argv[0]);
                return 1;
            }
            double tolerance = 0.0;
            if (!parseNumber(argv[i], tolerance) || tolerance < 0)
            {
                fprintf(stderr, "error: invalid tolerance for %s\n", key);
                usage(argv[0]);
                return 1;
            }
            (!strcmp(key, "--atol") ? options.atol : options.rtol) = tolerance;
            continue;
        }
        if (!strcmp(argv[i], "--warmup") || !strcmp(argv[i], "--reps"))
        {
            const char* key = argv[i];
            if (++i == argc)
            {
                fprintf(stderr, "error: %s needs a value\n", key);
                usage(argv[0]);
                return 1;
            }
            int count = 0;
            if (!parseInt(argv[i], count) || count < 1)
            {
                fprintf(stderr, "error: invalid count for %s\n", key);
                usage(argv[0]);
                return 1;
            }
            (!strcmp(key, "--warmup") ? options.nWarm : options.nReps) = count;
            continue;
        }
        fprintf(stderr, "error: unknown option: %s\n", argv[i]);
        usage(argv[0]);
        return 1;
    }

    if (referenceDir)
    {
        common::Inputs inputs;
        common::loadImagesAndNoise(config, inputs);
        auto save = [&](const char* name, const std::vector<float>& values) {
            const auto path = std::filesystem::path(referenceDir) / name;
            std::ofstream file(path, std::ios::binary);
            file.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float));
            file.close();
            if (!file)
                common::fail("cannot write " + path.string());
        };
        save("images.bin", inputs.pixels);
        save("noise.bin", inputs.noise);
        return 0;
    }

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
    vai::Tensor images({ config.frames, common::Gr00tModel::imageChannels, config.imageHeight, config.imageWidth });
    vai::Tensor tokens({ promptLength });
    vai::Tensor state({ 1, model.stateDim });
    vai::Tensor action({ model.actionChunk, model.actionDim });

    images.setData(inputs.pixels.data());
    tokens.setData(inputs.tokens.data());
    state.setData(inputs.state.data());
    bench::VulkanTimer timer(device);
    auto predict = [&] { timer.predict(net, action, inputs.noise.data(), images, tokens, state); };

    options.referencePath = config.referencePath().string();
    options.denoiseSteps = config.denoiseSteps;
    options.checkedSteps = config.actionSteps;
    options.checkedDims = config.actionWidth;

    return runVLABench(
        "vAi",
        int(config.imageTokens()),
        int(promptLength - config.imageTokens()),
        options,
        model.actionChunk,
        model.actionDim,
        predict,
        [&] { return action.getData<float>(); },
        [&] { return timer.elapsed(); });
}
