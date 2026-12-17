#include "net.h"
#include "dtypes.h"
#include "lerobot-weights.h"
#include "../common/vla-config.h"
#include "eva-runtime.h"
#include "bench-utils.h"
#include <cstdio>
#include <cstring>

using namespace vai;
namespace pi05 = model::experimental::pi05;
namespace common = bench::pi05;


void usage(const char* argv0)
{
    fprintf(stderr, "usage: %s [--comparison NAME] [--showActions] [--inferenceOnly] [--atol N] [--rtol N]\n", argv0);
    fprintf(
        stderr,
        "  --comparison     the configuration of the framework compared with (default: %s), one of:",
        common::comparisons[0].name);
    for (const common::Comparison& c : common::comparisons)
        fprintf(stderr, " %s", c.name);
    fprintf(stderr, "\n");
    fprintf(stderr, "  --showActions    print the first five actions after the table\n");
    fprintf(stderr, "  --inferenceOnly  time the prediction alone: inputs uploaded before, actions read back after\n");
    fprintf(stderr, "  --atol/--rtol    tolerances against the configuration's reference (default: 0.002 / 0.001)\n");
}


int main(int argc, char** argv)
{
    VLABenchOptions options;
    const char* comparison = common::comparisons[0].name;

    for (int i = 1; i < argc; ++i)
    {
        if (!strcmp(argv[i], "--inferenceOnly"))
        {
            options.inferenceOnly = true;
            continue;
        }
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
        if (!strcmp(argv[i], "--comparison"))
        {
            if (++i == argc)
            {
                fprintf(stderr, "error: --comparison needs a name\n");
                usage(argv[0]);
                return 1;
            }
            comparison = argv[i];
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
        fprintf(stderr, "error: unknown argument '%s'\n", argv[i]);
        usage(argv[0]);
        return 1;
    }

    const common::VlaConfig* found = common::findVlaConfig(comparison);
    if (!found)
    {
        fprintf(stderr, "error: unknown --comparison '%s'\n", comparison);
        usage(argv[0]);
        return 1;
    }
    const common::VlaConfig& config = *found;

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

    // OpenVINO runs its graphs in fp16 throughout, so vAi does too beside it.
    const bool fp16Outputs = !strcmp(comparison, "openvino");

    // clang-format off
    pi05::Net net({
        .device = device,
        .wDefaultDtype = Dtype::Fp16,
        .oDefaultDtype = fp16Outputs ? Dtype::Fp16 : Dtype::Fp32,
    }, modelCfg, {
        .numCameras = config.cameras,
        .actionChunk = config.actionChunk,
        .denoiseSteps = config.denoiseSteps,
    });
    // clang-format on

    if (fp16Outputs)
    {
        net.prefillNet.selectDtypes<"fp16">();
        net.decodeNet.selectDtypes<"fp16">();
    }

    // Load weights
    loadWeights<"lerobot">(net);

    // vAi takes its images in SigLIP's range whichever framework it is compared with.
    const common::Inputs inputs = common::prepareInputs(config, common::signedCHW);
    const uint32_t B = config.cameras;
    const uint32_t C = common::Pi05Model::imageChannels;
    const uint32_t S = common::Pi05Model::imageSize;
    const uint32_t nPrompt = (uint32_t)inputs.tokens.size();
    if (nPrompt > modelCfg.maxPromptTokens)
    {
        fprintf(stderr, "error: the prompt has %u tokens, the model allows %u\n", nPrompt, modelCfg.maxPromptTokens);
        return 1;
    }

    // Reused across predictions, as the demos do: a new Tensor would land on a different
    // device buffer.
    Tensor inImages({ B, C, S, S });
    Tensor inTokenIds({ nPrompt });
    Tensor nextAction({ config.actionChunk, common::Pi05Model::actionDim });

    // Upload every input on each call. Readback waits for the complete action chunk.
    auto predict = [&] {
        inImages.setData(inputs.pixels.data());
        inTokenIds.setData(inputs.tokens.data());
        nextAction.setData(inputs.noise.data());
        net.prefill(inImages, inTokenIds);
        net.decode(&nextAction);
        nextAction.getData<float>();
    };

    // --inferenceOnly: the inputs go up with the first, untimed prediction and stay. The actions are
    // written in place, so the noise is copied back over them on the device before each one.
    eva::Buffer noise;
    auto prepare = [&] {
        if (!nextAction.gpuBufferBound())
        {
            inImages.setData(inputs.pixels.data());
            inTokenIds.setData(inputs.tokens.data());
            nextAction.setData(inputs.noise.data());
            noise = device.createBuffer({
                .size = nextAction.numBytes(),
                .usage = eva::BUFFER_USAGE::TRANSFER_SRC,
                .reqMemProps = eva::MEMORY_PROPERTY::HOST_VISIBLE | eva::MEMORY_PROPERTY::HOST_COHERENT,
            });
            memcpy(noise.map(), inputs.noise.data(), nextAction.numBytes());
            return;
        }
        const eva::BufferRange dst = nextAction.buffer();
        device.newCommandBuffer(eva::queue_compute)
            .begin(eva::COMMAND_BUFFER_USAGE::ONE_TIME_SUBMIT)
            .copyBuffer(noise, dst.buffer, 0, dst.offset, nextAction.numBytes())
            .barrier(eva::SYNC_SCOPE::TRANSFER_DST / dst / eva::SYNC_SCOPE::COMPUTE_READ)
            .end()
            .submit()
            .wait();
    };
    auto infer = [&] {
        net.prefill(inImages, inTokenIds);
        net.decode(&nextAction);
        net.sync();
    };
    auto actions = [&] { return nextAction.getData<float>(); };

    common::printVlaConfig(config, inputs);
    options.referencePath = config.referencePath().string();
    options.denoiseSteps = config.denoiseSteps;

    if (options.inferenceOnly)
        options.prepare = prepare;
    auto timed = [&] { options.inferenceOnly ? infer() : predict(); };

    return runVLABench(
        "vAi",
        int(config.imageTokens()),
        int(nPrompt),
        options,
        config.actionChunk,
        common::Pi05Model::actionDim,
        timed,
        actions);
}
