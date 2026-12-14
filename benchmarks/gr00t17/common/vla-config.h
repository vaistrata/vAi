#ifndef BENCHMARKS_GR00T17_COMMON_VLA_CONFIG_H
#define BENCHMARKS_GR00T17_COMMON_VLA_CONFIG_H

// The GR00T N1.7 configurations the benches run, which comparison runs which, and their inputs.
// The observation itself (cameras, task, state, noise seed) is common/bench-inputs.h.

#include "models/production/gr00t17/processing.h"
#include "vai/utils/tokenizer.h"
#include "bench-inputs.h"
#include "bench-utils.h"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace bench::gr00t17 {

namespace model = ::model::production::gr00t17;


// The same for every GR00T N1.7 configuration: the model's, not the configuration's.
struct Gr00tModel
{
    static constexpr const char* variant = "3B";   // checkpoint folder under data/ckpts/gr00t17/nvidia/
    static constexpr uint32_t imageChannels = 3;
    static constexpr uint32_t stateDim = 132;    // the state's width, padded
    static constexpr uint32_t actionDim = 132;   // one action's width, padded

    // Tokens one camera frame turns into: its vision input in visionPixelsPerToken tiles.
    static constexpr uint32_t tokensPerImage(const model::Embodiment& emb)
    {
        const model::ImageSize size = emb.visionInputSize();
        return (size.width / model::visionPixelsPerToken) * (size.height / model::visionPixelsPerToken);
    }
};


// What one prediction runs. vAi and the framework it is compared with run the same one, and the
// reference, run with the same values, writes the actions both must match.
struct VlaConfig
{
    const char* embodiment;   // config.h's Embodiment::name: the robot, its cameras, frames and widths
    uint32_t actionChunk;     // actions one prediction returns
    uint32_t denoiseSteps;

    const model::Embodiment& emb() const { return model::findEmbodiment(embodiment); }
    size_t actionCount() const { return size_t(actionChunk) * Gr00tModel::actionDim; }
    uint32_t frames() const { return emb().frameCount(); }
    uint32_t imageTokens() const { return frames() * Gr00tModel::tokensPerImage(emb()); }

    // data/benchmarks/gr00t17/<variant>/: the converted models and the reference outputs.
    std::filesystem::path dataDir() const
    {
        return std::filesystem::path(VAI_DATA_DIR) / "benchmarks/gr00t17" / Gr00tModel::variant;
    }

    // What the reference writes for the configuration: the actions to match, the noise they
    // start from, and the pixels the model saw ([frames, C, H, W] in [-1, 1], H and W the
    // embodiment's vision input size, after Isaac-GR00T's preprocessing).
    std::filesystem::path referencePath() const { return dataDir() / ("reference_" + suffix()); }
    std::filesystem::path noisePath() const { return dataDir() / ("noise_" + suffix()); }
    std::filesystem::path imagesPath() const { return dataDir() / ("images_" + suffix()); }

    // <embodiment>_<chunk>_<steps>.bin, as the reference names its files.
    std::string suffix() const
    {
        return std::string(embodiment) + "_" + std::to_string(actionChunk) + "_" + std::to_string(denoiseSteps) +
               ".bin";
    }
};


namespace vlaConfigs {
// clang-format off
// The base checkpoint's xdof embodiment, as the model's demos run it: three cameras at two
// moments, the trained 40-action chunk, 4 steps.
inline constexpr VlaConfig xdof { .embodiment = "xdof_relative_eef_relative_joint", .actionChunk = 40, .denoiseSteps = 4 };
// clang-format on
}   // namespace vlaConfigs


// The configuration each framework compared with runs, by vAi's --comparison name. The first is
// the default.
struct Comparison
{
    const char* name;
    const VlaConfig* config;
};

inline constexpr Comparison comparisons[] = {
    { "openvino", &vlaConfigs::xdof },
};


inline const VlaConfig* findVlaConfig(const char* comparison)
{
    for (const Comparison& c : comparisons)
        if (!strcmp(c.name, comparison))
            return c.config;
    return nullptr;
}


// One prediction's host inputs.
struct Inputs
{
    std::vector<float> pixels;     // [frames, C, height, width], CHW in [-1, 1]
    uint32_t width = 0, height = 0;
    std::vector<float> state;      // normalized, stateDim wide
    std::vector<int> tokens;       // the chat prompt, every image placeholder expanded
    std::vector<float> noise;      // [actionChunk, actionDim]
    bool imagesFromFile = false;   // the reference's pixels; else preprocessed here
    bool noiseFromFile = false;    // the reference's noise; else sampleNoise's
};


// The frame paths, earlier moments first and the cameras of one moment together, as
// Embodiment::frameCount() orders them: camera c of every moment is vlaCameras[c].
inline std::vector<std::string> framePaths(const model::Embodiment& emb)
{
    constexpr size_t cameraCount = sizeof(vlaCameras) / sizeof(vlaCameras[0]);
    if (emb.cameras.size() > cameraCount)
    {
        fprintf(stderr, "error: %s takes %zu cameras, the bench has %zu\n", emb.name, emb.cameras.size(), cameraCount);
        exit(1);
    }

    std::vector<std::string> paths;
    for (size_t moment = 0; moment < emb.frameDeltas.size(); ++moment)
        for (size_t c = 0; c < emb.cameras.size(); ++c)
            paths.push_back(std::string(VAI_DATA_DIR "/") + vlaCameras[c]);
    return paths;
}


inline Inputs prepareInputs(const VlaConfig& config)
{
    const model::Embodiment& emb = config.emb();
    const model::ImageSize input = emb.visionInputSize();

    Inputs inputs;
    inputs.width = input.width;
    inputs.height = input.height;
    const size_t pixelCount = size_t(emb.frameCount()) * Gr00tModel::imageChannels * input.width * input.height;

    // The pixels the reference's model saw. Preprocessed here, as the demos do, only when it
    // has not written them.
    inputs.pixels = readReference(config.imagesPath().string(), pixelCount);
    inputs.imagesFromFile = !inputs.pixels.empty();

    if (!inputs.imagesFromFile)
    {
        model::Frames frames = model::loadFrames(framePaths(emb), emb);
        inputs.pixels = std::move(frames.pixels);
    }

    inputs.state = makeVLAState(Gr00tModel::stateDim);

    vai::utils::Tokenizer tokenizer(VAI_DATA_DIR "/tokenizers/qwen3vl/tokenizer.json");
    const std::string prompt = model::expandImagePlaceholders(
        model::chatPrompt(model::formalizeLanguage(vlaTask), emb.frameCount()), Gr00tModel::tokensPerImage(emb));
    inputs.tokens = tokenizer.encode(prompt);

    // The reference draws its noise from torch's RNG, which sampleNoise does not reproduce:
    // only its own noise can match its reference.
    inputs.noise = readReference(config.noisePath().string(), config.actionCount());
    inputs.noiseFromFile = !inputs.noise.empty();

    if (!inputs.noiseFromFile)
        inputs.noise = model::sampleNoise(config.actionCount(), vlaNoiseSeed);

    return inputs;
}


inline void printVlaConfig(const VlaConfig& config, const Inputs& inputs)
{
    const model::Embodiment& emb = config.emb();
    printf(
        "config: GR00T N1.7 %s, embodiment %s\n"
        "input: %u frames (%zu cameras x %zu moments) x %ux%u, %zu prompt tokens, action chunk %ux%u "
        "(%u used), %u denoise steps\n",
        Gr00tModel::variant,
        emb.name,
        emb.frameCount(),
        emb.cameras.size(),
        emb.frameDeltas.size(),
        inputs.width,
        inputs.height,
        inputs.tokens.size(),
        config.actionChunk,
        Gr00tModel::actionDim,
        emb.actionWidth(),
        config.denoiseSteps);
    if (inputs.imagesFromFile)
        printf("images: %s\n", config.imagesPath().string().c_str());
    else
        printf("images: preprocessed here (no %s)\n", config.imagesPath().string().c_str());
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
