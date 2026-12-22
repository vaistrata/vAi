#include "action/gr00tPolicyRunner.h"
#include "common/gr00tBindings.h"
#include "multimodal/gr00tVisualRunner.h"
#include "../common/vla-config.h"
#include "bench-utils.h"
#include "cuda-timer.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <system_error>
#include <vector>

namespace fs = std::filesystem;
namespace gr = trt_edgellm::gr00t;
namespace common = bench::gr00t17;


std::vector<unsigned char> rgbFrames(const std::vector<float>& pixels, const common::VlaConfig& config)
{
    const size_t C = common::Gr00tModel::imageChannels;
    const size_t plane = size_t(config.imageWidth) * config.imageHeight;
    std::vector<unsigned char> rgb(pixels.size());
    for (size_t camera = 0; camera < config.frames; ++camera)
        for (size_t channel = 0; channel < C; ++channel)
            for (size_t i = 0; i < plane; ++i)
            {
                const float value = pixels[(camera * C + channel) * plane + i] * 127.5F + 127.5F;
                if (value < 0 || value > 255)
                    common::fail("expected normalized pixels in [-1, 1]");
                rgb[(camera * plane + i) * C + channel] = static_cast<unsigned char>(std::lround(value));
            }
    return rgb;
}


std::vector<half> visionPatches(const std::vector<float>& pixels, const common::VlaConfig& config)
{
    std::vector<half> patches;
    patches.reserve(config.pixelCount() * 2);
    for (uint32_t frame = 0; frame < config.frames; ++frame)
        for (uint32_t y = 0; y < config.imageHeight; y += 32)
            for (uint32_t x = 0; x < config.imageWidth; x += 32)
                for (unsigned block = 0; block < 4; ++block)
                    for (unsigned c = 0; c < 3; ++c)
                        for (int t = 0; t < 2; ++t)
                            for (unsigned row = 0; row < 16; ++row)
                            {
                                const size_t offset =
                                    ((frame * 3 + c) * config.imageHeight + y + block / 2 * 16 + row) *
                                        config.imageWidth +
                                    x + block % 2 * 16;
                                for (unsigned col = 0; col < 16; ++col)
                                    patches.push_back(__float2half(pixels[offset + col]));
                            }
    return patches;
}


void usage(const char* argv0)
{
    fprintf(
        stderr, "usage: %s [--engineDir PATH] [--showActions] [--atol N] [--rtol N] [--warmup N] [--reps N]\n", argv0);
    fprintf(
        stderr,
        "  --engineDir    prebuilt Edge-LLM engines (default: %s)\n",
        (common::xdofConfig.dataDir() / "engines").string().c_str());
    fprintf(stderr, "  EDGELLM_PLUGIN_PATH overrides the Edge-LLM plugin library\n");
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
    fs::path engineDir = config.dataDir() / "engines";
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
        if (!strcmp(argv[i], "--engineDir"))
        {
            if (++i == argc || !*argv[i])
            {
                fprintf(stderr, "error: --engineDir needs a path\n");
                usage(argv[0]);
                return 1;
            }
            engineDir = argv[i];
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

    int count = 0;
    if (!bench::checkCuda(cudaGetDeviceCount(&count), "cudaGetDeviceCount"))
        return 1;
    if (!count)
        common::fail("no CUDA devices found");
    std::vector<std::string> devices;
    for (int i = 0; i < count; ++i)
    {
        cudaDeviceProp props{};
        if (!bench::checkCuda(cudaGetDeviceProperties(&props, i), "cudaGetDeviceProperties"))
            return 1;
        devices.emplace_back(props.name);
    }
    const int device = pickGpu(devices);
    if (!bench::checkCuda(cudaSetDevice(device), "cudaSetDevice"))
        return 1;
    printf("device: CUDA %d, %s\n", device, devices[device].c_str());

    if (setenv("EDGELLM_PLUGIN_PATH", VAI_EDGELLM_PLUGIN_PATH, 0) != 0)
        common::fail("cannot set EDGELLM_PLUGIN_PATH");
    const auto plugin = trt_edgellm::loadEdgellmPluginLib();
    if (!plugin)
        common::fail("cannot load the Edge-LLM plugin, check EDGELLM_PLUGIN_PATH");

    printf("model: GR00T N1.7 %s\nengines: %s\n", config.checkpoint, engineDir.c_str());
    fflush(stdout);

    cudaStream_t stream{};
    if (!bench::checkCuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags"))
        return 1;
    const std::unique_ptr<CUstream_st, decltype(&cudaStreamDestroy)> owner(stream, cudaStreamDestroy);
    const auto inputs = common::prepareInputs(config);
    const auto rgb = rgbFrames(inputs.pixels, config);

    const fs::path policyPath = engineDir / "action/policy.json";
    if (std::error_code status; !fs::is_regular_file(policyPath, status))
        common::fail("missing " + policyPath.string() + ", build the engines as benchmarks/SETUP.md describes");
    const auto contract = gr::loadJsonFile(policyPath, "policy");
    if (contract.value("embodiment_tag", "") != config.embodiment.name ||
        contract.value("embodiment_id", -1) != int(config.embodiment.id) ||
        contract.value("external_policy", "") != "vai_xdof" || contract.value("frames", 0U) != config.frames ||
        contract.value("tokens_per_view", 0U) != config.tokensPerImage)
        common::fail("expected the XDOF engine bundle, build it as benchmarks/SETUP.md describes");
    const auto instruction = common::processing::formalizeLanguage(vlaTask);
    const auto patches = visionPatches(inputs.pixels, config);

    gr::Gr00tPolicyRunner runner(engineDir.string(), stream);
    const auto& engineConfig = runner.getConfig();
    if (engineConfig.actionHorizon != int32_t(config.actionChunk) ||
        engineConfig.numDenoiseSteps != int32_t(config.denoiseSteps) ||
        engineConfig.actionDim != int32_t(common::Gr00tModel::actionDim) ||
        engineConfig.stateDim != int32_t(common::Gr00tModel::stateDim))
        common::fail(
            "the engines do not match the bench configuration; rebuild them from the " +
            std::string(config.checkpoint) + " checkpoint or set --engineDir");

    gr::Gr00tVisualRunner visual(
        engineDir.string(), engineConfig.maxVlLen, engineConfig.headDim, config.imageHeight, 1.0F, stream);
    runner.setInitialNoise(inputs.noise);
    runner.setUseCudaGraph(true);
    printf("cuda graph: always on\n");

    const size_t frameBytes = rgb.size() / config.frames;
    std::vector<gr::Gr00tFrame> frames;
    for (uint32_t camera = 0; camera < config.frames; ++camera)
        frames.push_back({ rgb.data() + camera * frameBytes, int64_t(config.imageHeight), int64_t(config.imageWidth) });

    if (visual.encode(frames, instruction, stream).inputIds != inputs.tokens)
        common::fail("Edge-LLM's prompt differs from " + config.tokensPath().string());

    if (!bench::checkCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize"))
        return 1;
    visual.uploadPatches(patches.data(), patches.size(), stream);

    bench::CudaTimer timer;
    std::vector<float> nextAction;
    auto predict = [&] {
        timer.start(stream);
        const auto& vl = visual.inferPrepared(stream);
        runner.prefill(
            vl.inputsEmbeds, vl.deepstackEmbeds, vl.ropeCosSin, vl.positionIds, 1, int32_t(vl.inputIds.size()), stream);
        timer.prefilled(stream);
        runner.setCrossMasks(vl.textMask, vl.imageMask, stream);
        runner.setState(inputs.state, stream);
        nextAction = runner.generate(stream, timer.denoiseStart(), timer.denoiseEnd());
        if (nextAction.size() != config.actionCount())
            common::fail("TensorRT returned an unexpected action chunk size");
    };

    common::printVlaConfig(config, inputs);
    options.referencePath = config.referencePath().string();
    options.denoiseSteps = config.denoiseSteps;
    options.checkedSteps = config.actionSteps;
    options.checkedDims = config.actionWidth;
    auto actions = [&] { return (const float*)nextAction.data(); };

    return runVLABench(
        "TensorRT Edge-LLM",
        int(config.imageTokens()),
        int(inputs.tokens.size() - config.imageTokens()),
        options,
        config.actionChunk,
        common::Gr00tModel::actionDim,
        predict,
        actions,
        [&] { return timer.elapsed(); });
}
