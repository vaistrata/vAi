#ifndef BENCHMARKS_GR00T17_COMMON_VLA_CONFIG_H
#define BENCHMARKS_GR00T17_COMMON_VLA_CONFIG_H

#include "models/production/gr00t17/processing.h"
#include "bench-inputs.h"
#include "bench-utils.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace bench::gr00t17 {
namespace processing = model::production::gr00t17;

[[noreturn]] inline void fail(const std::string& message)
{
    fprintf(stderr, "error: %s\n", message.c_str());
    exit(1);
}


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


struct VlaConfig
{
    const char* checkpoint;
    const processing::Embodiment& embodiment;
    uint64_t noiseSeed;
    uint32_t frames;
    uint32_t imageWidth;
    uint32_t imageHeight;
    uint32_t tokensPerImage;
    uint32_t actionChunk;
    uint32_t denoiseSteps;
    uint32_t stateWidth;
    uint32_t actionSteps;   // leading actions of the chunk the embodiment uses
    uint32_t actionWidth;   // leading dims of an action the embodiment uses

    constexpr size_t actionCount() const { return size_t(actionChunk) * Gr00tModel::actionDim; }
    constexpr size_t pixelCount() const
    {
        return size_t(frames) * Gr00tModel::imageChannels * imageWidth * imageHeight;
    }
    constexpr uint32_t imageTokens() const { return frames * tokensPerImage; }

    std::filesystem::path dataDir() const
    {
        return std::filesystem::path(VAI_DATA_DIR) / "benchmarks/gr00t17" / checkpoint;
    }

    std::filesystem::path referencePath() const { return dataDir() / ("reference_" + suffix()); }
    std::filesystem::path noisePath() const { return dataDir() / ("noise_" + suffix()); }
    std::filesystem::path tokensPath() const { return dataDir() / ("tokens_" + suffix()); }
    std::filesystem::path statePath() const { return dataDir() / ("state_" + suffix()); }

    std::string suffix() const
    {
        return std::to_string(frames) + "_" + std::to_string(actionChunk) + "_" + std::to_string(denoiseSteps) + ".bin";
    }
};


inline constexpr auto xdofImageSize = processing::xdof.visionInputSize();
inline constexpr VlaConfig xdofConfig = {
    .checkpoint = "3B",
    .embodiment = processing::xdof,
    .noiseSeed = vlaNoiseSeed,
    .frames = processing::xdof.frameCount(),
    .imageWidth = xdofImageSize.width,
    .imageHeight = xdofImageSize.height,
    .tokensPerImage =
        (xdofImageSize.width / processing::visionPixelsPerToken) *
        (xdofImageSize.height / processing::visionPixelsPerToken),
    .actionChunk = 40,
    .denoiseSteps = 4,
    .stateWidth = processing::xdof.stateWidth(),
    .actionSteps = processing::xdof.actionSteps,
    .actionWidth = processing::xdof.actionWidth(),
};


struct Inputs
{
    std::vector<float> pixels;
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
        fail("expected up to " + std::to_string(Gr00tModel::maxPromptTokens) + " INT32 tokens in " + path +
             ", run benchmarks/gr00t17/scripts/reference.py");

    std::vector<int32_t> tokens(size_t(bytes) / sizeof(int32_t));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(tokens.data()), bytes))
        fail("cannot read " + path);
    if (tokens.size() != 561)
        fail("expected 561 XDOF tokens in " + path);

    const size_t imageSpan = config.tokensPerImage + Gr00tModel::imageWrapTokens;
    if (tokens.size() <= Gr00tModel::promptHeadTokens + config.frames * imageSpan)
        fail("incomplete prompt in " + path);

    const size_t firstImage = Gr00tModel::promptHeadTokens + 1;
    for (size_t i = 0; i < tokens.size(); ++i)
    {
        const bool image =
            i >= firstImage && (i - firstImage) / imageSpan < config.frames &&
            (i - firstImage) % imageSpan < config.tokensPerImage;
        if (tokens[i] < 0 || tokens[i] >= Gr00tModel::vocabSize || (tokens[i] == Gr00tModel::imageTokenId) != image)
            fail("invalid token or image position in " + path);
    }
    return tokens;
}


inline void loadImagesAndNoise(const VlaConfig& config, Inputs& inputs)
{
    static_assert(std::size(vlaCameras) == processing::xdof.cameras.size());
    std::vector<std::string> paths;
    for (size_t t = 0; t < config.embodiment.frameDeltas.size(); ++t)
        for (const char* camera : vlaCameras)
            paths.emplace_back(std::string(VAI_DATA_DIR "/") + camera);
    inputs.pixels = processing::loadFrames(paths, config.embodiment).pixels;

    inputs.noise = readReference(config.noisePath().string(), config.actionCount());
    inputs.noiseFromFile = !inputs.noise.empty();
    if (!inputs.noiseFromFile)
        inputs.noise = processing::sampleNoise(config.actionCount(), config.noiseSeed);
    if (!allFinite(inputs.noise.data(), inputs.noise.size()))
        fail("non-finite noise in " + config.noisePath().string());
}


inline Inputs prepareInputs(const VlaConfig& config)
{
    const auto readFloats = [&](const std::filesystem::path& path, size_t count) {
        std::vector<float> values = readReference(path.string(), count);
        if (values.empty() || !allFinite(values.data(), count))
            fail("expected " + std::to_string(count) + " finite FP32 values in " + path.string() +
                 ", run benchmarks/gr00t17/scripts/reference.py");
        return values;
    };

    Inputs inputs;
    inputs.tokens = readTokens(config);
    inputs.state = readFloats(config.statePath(), Gr00tModel::stateDim);
    loadImagesAndNoise(config, inputs);
    return inputs;
}


inline void printVlaConfig(const VlaConfig& config, const Inputs& inputs)
{
    printf(
        "config: GR00T N1.7 %s, %s embodiment\n"
        "input: %u frames x %ux%u, %zu prompt tokens, action chunk %ux%u, %u denoise steps\n"
        "images: demo cameras at both time steps\n",
        config.checkpoint,
        config.embodiment.name,
        config.frames,
        config.imageWidth,
        config.imageHeight,
        inputs.tokens.size(),
        config.actionChunk,
        Gr00tModel::actionDim,
        config.denoiseSteps);
    if (inputs.noiseFromFile)
        printf("noise: %s\n", config.noisePath().string().c_str());
    else
        printf(
            "noise: sampled, seed %llu (no %s)\n",
            (unsigned long long)config.noiseSeed,
            config.noisePath().string().c_str());
    fflush(stdout);
}

}   // namespace bench::gr00t17

#endif   // BENCHMARKS_GR00T17_COMMON_VLA_CONFIG_H
