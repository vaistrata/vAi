#ifndef BENCHMARKS_GR00T17_COMMON_VLA_CONFIG_H
#define BENCHMARKS_GR00T17_COMMON_VLA_CONFIG_H

#include "models/production/gr00t17/processing.h"
#include "bench-utils.h"
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace bench::gr00t17 {

struct Gr00tModel
{
    static constexpr uint32_t imageChannels = 3;
    static constexpr uint32_t stateDim = 132;    // padded
    static constexpr uint32_t actionDim = 132;   // padded
    static constexpr uint32_t maxPromptTokens = 1024;
    static constexpr int32_t vocabSize = 151936;
    static constexpr int32_t imageTokenId = 151655;   // <|image_pad|>
    static constexpr uint32_t promptHeadTokens = 3;   // <|im_start|> user \n
    static constexpr uint32_t imageWrapTokens = 2;    // <|vision_start|> and <|vision_end|>
};


inline constexpr uint64_t vlaNoiseSeed = 42;


struct VlaConfig
{
    const char* checkpoint;   // folder under data/ckpts/gr00t17/nvidia/ and data/benchmarks/gr00t17/
    const char* embodiment;
    uint32_t cameras;
    uint32_t imageSize;
    uint32_t tokensPerImage;
    uint32_t actionChunk;
    uint32_t denoiseSteps;
    uint32_t stateWidth;
    uint32_t actionSteps;   // leading actions of the chunk the embodiment uses
    uint32_t actionWidth;   // leading dims of an action the embodiment uses

    constexpr size_t actionCount() const { return size_t(actionChunk) * Gr00tModel::actionDim; }
    constexpr size_t pixelCount() const { return size_t(cameras) * Gr00tModel::imageChannels * imageSize * imageSize; }
    constexpr uint32_t imageTokens() const { return cameras * tokensPerImage; }

    std::filesystem::path dataDir() const
    {
        return std::filesystem::path(VAI_DATA_DIR) / "benchmarks/gr00t17" / checkpoint;
    }

    std::filesystem::path observationPath() const { return dataDir() / "observation.json"; }
    std::filesystem::path referencePath() const { return dataDir() / ("reference_" + suffix()); }
    std::filesystem::path noisePath() const { return dataDir() / ("noise_" + suffix()); }
    std::filesystem::path imagesPath() const { return dataDir() / ("images_" + suffix()); }
    std::filesystem::path tokensPath() const { return dataDir() / ("tokens_" + suffix()); }
    std::filesystem::path statePath() const { return dataDir() / ("state_" + suffix()); }

    std::string suffix() const
    {
        return std::to_string(cameras) + "_" + std::to_string(actionChunk) + "_" + std::to_string(denoiseSteps) +
               ".bin";
    }
};


namespace vlaConfigs {
// clang-format off
// nvidia/GR00T-N1.7-LIBERO, folder libero_10.
inline constexpr VlaConfig libero10 { .checkpoint = "libero_10", .embodiment = "libero_sim", .cameras = 2, .imageSize = 256, .tokensPerImage = 64, .actionChunk = 40, .denoiseSteps = 4, .stateWidth = 8, .actionSteps = 16, .actionWidth = 7 };
// clang-format on
}   // namespace vlaConfigs


inline constexpr auto vlaCameras = model::production::gr00t17::liberoSim.cameras;


inline bool parseBenchOptions(
    int argc, char** argv, const VlaConfig& config, VLABenchOptions& options,
    std::filesystem::path* engineDir = nullptr)
{
    options.referencePath = config.referencePath().string();
    options.denoiseSteps = config.denoiseSteps;
    options.checkedSteps = config.actionSteps;
    options.checkedDims = config.actionWidth;

    for (int i = 1; i < argc; ++i)
    {
        const std::string_view arg = argv[i];
        if (arg == "--help")
        {
            printf(
                "usage: %s%s [--showActions] [--atol N] [--rtol N] [--warmup N] [--reps N]\n",
                argv[0],
                engineDir ? " [--engineDir PATH]" : "");
            if (engineDir)
                printf(
                    "  --engineDir    prebuilt Edge-LLM engines (default: %s)\n"
                    "  EDGELLM_PLUGIN_PATH overrides the Edge-LLM plugin library\n",
                    engineDir->string().c_str());
            printf(
                "  --showActions  print the first five actions after the table\n"
                "  --atol/--rtol  tolerances against %s (default: 0.002 / 0.001)\n"
                "  --warmup/--reps  untimed and timed predictions (default: 3 / 20)\n",
                options.referencePath.c_str());
            return false;
        }
        if (arg == "--showActions")
        {
            options.showActions = true;
            continue;
        }
        if (++i == argc || !*argv[i] || std::string_view(argv[i]).starts_with("--"))
            throw std::invalid_argument("missing value for " + std::string(arg));
        if (engineDir && arg == "--engineDir")
            *engineDir = argv[i];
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
    return true;
}


struct Inputs
{
    std::vector<float> pixels;   // [cameras, C, S, S] in [-1, 1]
    std::vector<int32_t> tokens;
    std::vector<float> state;   // normalized, stateDim wide
    std::vector<float> noise;   // [actionChunk, actionDim]
    bool noiseFromFile = false;
};


inline std::vector<int32_t> readTokens(const VlaConfig& config)
{
    const std::string path = config.tokensPath().string();
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const auto bytes = file.tellg();
    if (!file || bytes <= 0 || bytes > std::streamoff(Gr00tModel::maxPromptTokens * sizeof(int32_t)) ||
        size_t(bytes) % sizeof(int32_t))
        throw std::runtime_error(
            "expected up to " + std::to_string(Gr00tModel::maxPromptTokens) + " INT32 tokens in " + path +
            ", run gr00t17/scripts/reference.py");

    std::vector<int32_t> tokens(size_t(bytes) / sizeof(int32_t));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(tokens.data()), bytes))
        throw std::runtime_error("cannot read " + path);

    const size_t imageSpan = config.tokensPerImage + Gr00tModel::imageWrapTokens;
    if (tokens.size() <= Gr00tModel::promptHeadTokens + config.cameras * imageSpan)
        throw std::runtime_error("incomplete prompt in " + path);

    const size_t firstImage = Gr00tModel::promptHeadTokens + 1;
    for (size_t i = 0; i < tokens.size(); ++i)
    {
        const bool image =
            i >= firstImage && (i - firstImage) / imageSpan < config.cameras &&
            (i - firstImage) % imageSpan < config.tokensPerImage;
        if (tokens[i] < 0 || tokens[i] >= Gr00tModel::vocabSize || (tokens[i] == Gr00tModel::imageTokenId) != image)
            throw std::runtime_error("invalid token or image position in " + path);
    }
    return tokens;
}


inline Inputs prepareInputs(const VlaConfig& config)
{
    const auto readFloats = [](const std::filesystem::path& path, size_t count) {
        std::vector<float> values = readReference(path.string(), count);
        if (values.empty() || !allFinite(values.data(), count))
            throw std::runtime_error(
                "expected " + std::to_string(count) + " finite FP32 values in " + path.string() +
                ", run gr00t17/scripts/reference.py");
        return values;
    };

    Inputs inputs;
    inputs.pixels = readFloats(config.imagesPath(), config.pixelCount());
    inputs.tokens = readTokens(config);
    inputs.state = readFloats(config.statePath(), Gr00tModel::stateDim);

    // The reference run draws its noise from torch's RNG, which sampleNoise does not reproduce:
    // only its own noise can match its reference.
    inputs.noise = readReference(config.noisePath().string(), config.actionCount());
    inputs.noiseFromFile = !inputs.noise.empty();
    if (!inputs.noiseFromFile)
        inputs.noise = model::production::gr00t17::sampleNoise(config.actionCount(), vlaNoiseSeed);
    if (!allFinite(inputs.noise.data(), inputs.noise.size()))
        throw std::runtime_error("non-finite noise in " + config.noisePath().string());

    return inputs;
}


inline void printVlaConfig(const VlaConfig& config, const Inputs& inputs)
{
    printf(
        "config: GR00T N1.7 %s, %s embodiment\n"
        "input: %u cameras x %ux%u, %zu prompt tokens, action chunk %ux%u, %u denoise steps\n"
        "images: %s\n",
        config.checkpoint,
        config.embodiment,
        config.cameras,
        config.imageSize,
        config.imageSize,
        inputs.tokens.size(),
        config.actionChunk,
        Gr00tModel::actionDim,
        config.denoiseSteps,
        config.imagesPath().string().c_str());
    if (inputs.noiseFromFile)
        printf("noise: %s\n", config.noisePath().string().c_str());
    else
        printf(
            "noise: sampled, seed %llu (no %s)\n",
            (unsigned long long)vlaNoiseSeed,
            config.noisePath().string().c_str());
    fflush(stdout);
}

}   // namespace bench::gr00t17

#endif   // BENCHMARKS_GR00T17_COMMON_VLA_CONFIG_H
