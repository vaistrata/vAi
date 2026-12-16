#include "action/gr00tPolicy.h"
#include "action/gr00tPolicyRunner.h"
#include "common/gr00tBindings.h"
#include "multimodal/gr00tVisualRunner.h"
#include "../common/vla-config.h"
#include "bench-utils.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace fs = std::filesystem;
namespace gr = trt_edgellm::gr00t;
namespace common = bench::gr00t17;


std::vector<unsigned char> rgbFrames(const std::vector<float>& pixels, const common::VlaConfig& config)
{
    const size_t C = common::Gr00tModel::imageChannels;
    const size_t plane = size_t(config.imageSize) * config.imageSize;
    std::vector<unsigned char> rgb(pixels.size());
    for (size_t camera = 0; camera < config.cameras; ++camera)
        for (size_t channel = 0; channel < C; ++channel)
            for (size_t i = 0; i < plane; ++i)
            {
                const float value = pixels[(camera * C + channel) * plane + i] * 127.5F + 127.5F;
                if (value < 0 || value > 255)
                    throw std::runtime_error("expected pixels in [-1, 1] in " + config.imagesPath().string());
                rgb[(camera * plane + i) * C + channel] = static_cast<unsigned char>(std::lround(value));
            }
    return rgb;
}


int main(int argc, char** argv)
try
{
    const common::VlaConfig& config = common::vlaConfigs::libero10;
    fs::path engineDir = config.dataDir() / "engines";
    VLABenchOptions options;
    for (int i = 1; i < argc; ++i)
    {
        const std::string_view arg = argv[i];
        if (arg == "--help")
        {
            printf(
                "usage: %s [--engineDir PATH] [--showActions] [--atol N] [--rtol N] [--warmup N] [--reps N]\n"
                "  --engineDir    prebuilt Edge-LLM engines (default: %s)\n"
                "  EDGELLM_PLUGIN_PATH overrides the Edge-LLM plugin library\n"
                "  --showActions  print the first five actions after the table\n"
                "  --atol/--rtol  tolerances against %s (default: 0.002 / 0.001)\n"
                "  --warmup/--reps  untimed and timed predictions (default: 3 / 20)\n",
                argv[0],
                engineDir.c_str(),
                config.referencePath().c_str());
            return 0;
        }
        if (arg == "--showActions")
        {
            options.showActions = true;
            continue;
        }
        if (++i == argc || !*argv[i] || std::string_view(argv[i]).starts_with("--"))
            throw std::invalid_argument("missing value for " + std::string(arg));
        if (arg == "--engineDir")
            engineDir = argv[i];
        else if (arg == "--warmup" || arg == "--reps")
        {
            int& count = arg == "--warmup" ? options.nWarm : options.nReps;
            if (!parseInt(argv[i], count) || count < 1)
                throw std::invalid_argument("expected a positive count for " + std::string(arg));
        }
        else if (arg == "--atol" || arg == "--rtol")
        {
            double& tolerance = arg == "--atol" ? options.atol : options.rtol;
            if (!parseNumber(argv[i], tolerance) || tolerance < 0)
                throw std::invalid_argument("expected a nonnegative tolerance for " + std::string(arg));
        }
        else
            throw std::invalid_argument("unknown option " + std::string(arg));
    }

    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (!count)
        throw std::runtime_error("no CUDA devices found");
    std::vector<std::string> devices;
    for (int i = 0; i < count; ++i)
    {
        cudaDeviceProp props{};
        CUDA_CHECK(cudaGetDeviceProperties(&props, i));
        devices.emplace_back(props.name);
    }
    const int device = pickGpu(devices);
    CUDA_CHECK(cudaSetDevice(device));
    printf("device: CUDA %d, %s\n", device, devices[device].c_str());

    const common::Inputs inputs = common::prepareInputs(config);
    const auto rgb = rgbFrames(inputs.pixels, config);
    const std::string task = gr::loadJsonFile(config.observationPath(), "observation").at("task").get<std::string>();

    if (setenv("EDGELLM_PLUGIN_PATH", VAI_EDGELLM_PLUGIN_PATH, 0) != 0)
        throw std::runtime_error("cannot set EDGELLM_PLUGIN_PATH");
    const auto plugin = trt_edgellm::loadEdgellmPluginLib();
    if (!plugin)
        throw std::runtime_error("cannot load the Edge-LLM plugin, check EDGELLM_PLUGIN_PATH");

    printf("model: GR00T N1.7 %s\nengines: %s\n", config.checkpoint, engineDir.c_str());
    fflush(stdout);

    cudaStream_t stream{};
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    const std::unique_ptr<CUstream_st, decltype(&cudaStreamDestroy)> owner(stream, cudaStreamDestroy);
    const gr::Gr00tPolicy policy(engineDir.string());
    gr::Gr00tPolicyRunner runner(engineDir.string(), stream);
    const auto& engineConfig = runner.getConfig();
    if (policy.embodimentTag() != config.embodiment || policy.horizon() != int32_t(config.actionSteps) ||
        policy.action().totalDim() != int32_t(config.actionWidth) ||
        policy.state().totalDim() != int32_t(config.stateWidth) ||
        engineConfig.actionHorizon != int32_t(config.actionChunk) ||
        engineConfig.actionDim != int32_t(common::Gr00tModel::actionDim) ||
        engineConfig.stateDim != int32_t(common::Gr00tModel::stateDim) ||
        engineConfig.numDenoiseSteps != int32_t(config.denoiseSteps) ||
        policy.videoKeys() != std::vector<std::string>(std::begin(common::vlaCameras), std::end(common::vlaCameras)) ||
        policy.vision().shortestEdge != int32_t(config.imageSize) ||
        policy.vision().tokensPerView != int32_t(config.tokensPerImage))
        throw std::runtime_error(
            "the engines do not match the bench configuration; rebuild them from the " +
            std::string(config.checkpoint) + " checkpoint or set --engineDir");

    // The pixels already went through the eval transform. With a crop fraction of 1,
    // encode() copies them and does not transform them again.
    gr::Gr00tVisualRunner visual(
        engineDir.string(), engineConfig.maxVlLen, engineConfig.headDim, policy.vision().shortestEdge, 1.0F, stream);
    runner.setInitialNoise(inputs.noise);
    runner.setUseCudaGraph(true);
    printf("cuda graph: always on\n");

    const std::string instruction = policy.formalizeInstruction(task);
    const size_t frameBytes = rgb.size() / config.cameras;
    std::vector<gr::Gr00tFrame> frames;
    for (uint32_t camera = 0; camera < config.cameras; ++camera)
        frames.push_back({ rgb.data() + camera * frameBytes, int64_t(config.imageSize), int64_t(config.imageSize) });

    // Edge-LLM tokenizes the task itself; the other frameworks take reference.py's tokens.
    if (visual.encode(frames, instruction, stream).inputIds != inputs.tokens)
        throw std::runtime_error("Edge-LLM's prompt differs from " + config.tokensPath().string());

    std::vector<float> nextAction;
    auto predict = [&] {
        const auto& vl = visual.encode(frames, instruction, stream);
        runner.prefill(
            vl.inputsEmbeds, vl.deepstackEmbeds, vl.ropeCosSin, vl.positionIds, 1, int32_t(vl.inputIds.size()), stream);
        runner.setCrossMasks(vl.textMask, vl.imageMask, stream);
        runner.setState(inputs.state, stream);
        nextAction = runner.generate(stream);
        if (nextAction.size() != config.actionCount())
            throw std::runtime_error("TensorRT returned an unexpected action chunk size");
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
        actions);
}
catch (const std::exception& e)
{
    fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
