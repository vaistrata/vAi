#include "net.h"
#include "nvidia-weights.h"
#include "../common/vla-config.h"
#include "eva-runtime.h"
#include "bench-utils.h"
#include <cstdio>
#include <cstring>

using namespace vai;
namespace gr00t = model::experimental::gr00t17;
namespace common = bench::gr00t17;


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

    // Load model. The embodiment is the configuration's; so are the chunk and the step count,
    // not the checkpoint's.
    const gr00t::ModelConfig modelCfg = gr00t::ModelConfig::get(config.embodiment);
    const gr00t::Embodiment& emb = modelCfg.embodiment;
    printf("model: GR00T N1.7 %s\n", modelCfg.variant);
    fflush(stdout);
    if (strcmp(modelCfg.variant, common::Gr00tModel::variant) || modelCfg.stateDim != common::Gr00tModel::stateDim ||
        modelCfg.actionDim != common::Gr00tModel::actionDim ||
        modelCfg.tokensPerImage() != common::Gr00tModel::tokensPerImage(emb))
    {
        fprintf(stderr, "error: the vAi model does not match the bench configuration\n");
        return 1;
    }

    const gr00t::RuntimeConfig runtimeCfg = {
        .actionChunk = config.actionChunk,
        .denoiseSteps = config.denoiseSteps,
    };

    // clang-format off
    gr00t::Net net({
        .device = device,
        .wDefaultDtype = Dtype::Fp16,
    }, modelCfg, runtimeCfg);
    // clang-format on

    // Load weights
    loadWeights<"nvidia">(net);

    const common::Inputs inputs = common::prepareInputs(config);
    const uint32_t B = emb.frameCount();
    const uint32_t C = common::Gr00tModel::imageChannels;
    const uint32_t nPrompt = (uint32_t)inputs.tokens.size();
    const uint32_t nImage = config.imageTokens();
    if (nPrompt <= modelCfg.imagesEnd() || nPrompt > runtimeCfg.maxTokens)
    {
        fprintf(
            stderr,
            "error: the prompt has %u tokens, the model takes %u to %u\n",
            nPrompt,
            modelCfg.imagesEnd() + 1,
            runtimeCfg.maxTokens);
        return 1;
    }

    // Reused across predictions, as the demos do: a new Tensor would land on a different
    // device buffer.
    Tensor inImages({ B, C, inputs.height, inputs.width });
    Tensor inTokenIds({ nPrompt });
    Tensor inState({ 1, common::Gr00tModel::stateDim });
    Tensor nextAction({ config.actionChunk, common::Gr00tModel::actionDim });

    // Upload every input on each call. Readback waits for the complete action chunk.
    auto predict = [&] {
        inImages.setData(inputs.pixels.data());
        inTokenIds.setData(inputs.tokens.data());
        inState.setData(inputs.state.data());
        nextAction.setData(inputs.noise.data());

        net.predict(inImages, inTokenIds, inState, &nextAction);
        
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
            inState.setData(inputs.state.data());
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
        net.predict(inImages, inTokenIds, inState, &nextAction);
        net.sync();
    };
    auto actions = [&] { return nextAction.getData<float>(); };

    common::printVlaConfig(config, inputs);
    options.referencePath = config.referencePath().string();
    options.denoiseSteps = config.denoiseSteps;
    // The columns past the embodiment's action keys are padding, which no robot reads.
    options.checkedDims = emb.actionWidth();

    if (options.inferenceOnly)
        options.prepare = prepare;
    auto timed = [&] { options.inferenceOnly ? infer() : predict(); };

    return runVLABench(
        "vAi",
        int(nImage),
        int(nPrompt - nImage),
        options,
        config.actionChunk,
        common::Gr00tModel::actionDim,
        timed,
        actions);
}
