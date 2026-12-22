#include "net.h"
#include "lerobot-weights.h"
#include "../common/vla-config.h"
#include "eva-runtime.h"
#include "bench-utils.h"
#include "vulkan-timer.h"
#include <cstdio>
#include <cstring>

using namespace vai;
namespace pi05 = model::experimental::pi05;
namespace common = bench::pi05;


void usage(const char* argv0)
{
    fprintf(stderr, "usage: %s [--showActions] [--atol N] [--rtol N]\n", argv0);
    fprintf(stderr, "  --showActions  print the first five actions after the table\n");
    fprintf(
        stderr,
        "  --atol/--rtol  tolerances against %s (default: 0.002 / 0.001)\n",
        common::openpiLibero.referencePath().string().c_str());
}


int main(int argc, char** argv)
{
    const common::VlaConfig& config = common::openpiLibero;
    VLABenchOptions options;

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
        fprintf(stderr, "error: unknown argument '%s'\n", argv[i]);
        usage(argv[0]);
        return 1;
    }

    eva::Device device = getVaiDevice();
    printf("device: vendorID 0x%04x, deviceID 0x%04x\n", device.vendorID(), device.deviceID());

    // Load model. The chunk and the step count are the configuration's, not the checkpoint's.
    pi05::ModelConfig modelCfg = pi05::ModelConfig::get();
    printf("model: pi0.5 %s\n", modelCfg.variant);
    fflush(stdout);
    if (modelCfg.actionDim != common::Pi05Model::actionDim || modelCfg.imageSize != common::Pi05Model::imageSize ||
        config.cameras > modelCfg.maxCameras)
    {
        fprintf(stderr, "error: the vAi model does not match the bench configuration\n");
        return 1;
    }

    // clang-format off
    pi05::Net net({
        .device = device,
        .wDefaultDtype = Dtype::Fp16,
        .oDefaultDtype = Dtype::Fp16,
    }, modelCfg, {
        .numCameras = config.cameras,
        .actionChunk = config.actionChunk,
        .denoiseSteps = config.denoiseSteps,
    });
    // clang-format on

    // Load weights
    loadWeights<"lerobot">(net);

    // vAi takes its images in SigLIP's range whichever framework it is compared with.
    const common::Inputs inputs = common::prepareInputs(config, common::signedCHW);
    const uint32_t B = config.cameras;
    const uint32_t C = common::Pi05Model::imageChannels;
    const uint32_t S = common::Pi05Model::imageSize;
    const uint32_t nPrompt = (uint32_t)inputs.tokens.size();

    // Reused across predictions, as the demos do: a new Tensor would land on a different
    // device buffer.
    Tensor inImages({ B, C, S, S });
    Tensor inTokenIds({ nPrompt });
    Tensor nextAction({ config.actionChunk, common::Pi05Model::actionDim });

    inImages.setData(inputs.pixels.data());
    inTokenIds.setData(inputs.tokens.data());
    bench::VulkanTimer timer(device);
    auto predict = [&] { timer.predict(net, nextAction, inputs.noise.data(), inImages, inTokenIds); };
    auto actions = [&] { return nextAction.getData<float>(); };

    common::printVlaConfig(config, inputs);
    options.referencePath = config.referencePath().string();
    options.denoiseSteps = config.denoiseSteps;

    return runVLABench(
        "vAi",
        int(config.imageTokens()),
        int(nPrompt),
        options,
        config.actionChunk,
        common::Pi05Model::actionDim,
        predict,
        actions,
        [&] { return timer.elapsed(); });
}
