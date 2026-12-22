#ifndef BENCHMARKS_PI05_COMMON_VLA_CONFIG_H
#define BENCHMARKS_PI05_COMMON_VLA_CONFIG_H

#include "bench-utils.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace bench::pi05 {

// The model's, not the configuration's.
struct Pi05Model
{
    static constexpr uint32_t imageChannels = 3;
    static constexpr uint32_t imageSize = 224;
    static constexpr uint32_t actionDim = 32;
    static constexpr uint32_t tokensPerImage = 256;   // SigLIP's (224 / 14)² patches
};


// What one prediction runs. vAi and every framework it is compared with run the same one, and
// scripts/reference.py, run with the same values, writes the actions they must match.
struct VlaConfig
{
    const char* size;   // checkpoint folder under data/ckpts/pi05/lerobot/ and data/benchmarks/pi05/
    uint32_t cameras;
    uint32_t actionChunk;   // actions one prediction returns
    uint32_t denoiseSteps;

    size_t actionCount() const { return size_t(actionChunk) * Pi05Model::actionDim; }
    uint32_t imageTokens() const { return cameras * Pi05Model::tokensPerImage; }

    // data/benchmarks/pi05/<size>/: the converted models and the reference outputs.
    std::filesystem::path dataDir() const { return std::filesystem::path(VAI_DATA_DIR) / "benchmarks/pi05" / size; }

    std::filesystem::path referencePath() const { return dataDir() / ("reference_" + suffix()); }
    std::filesystem::path noisePath() const { return dataDir() / ("noise_" + suffix()); }
    std::filesystem::path imagesPath() const { return dataDir() / ("images_" + suffix()); }

    std::string suffix() const
    {
        return std::to_string(cameras) + "_" + std::to_string(actionChunk) + "_" + std::to_string(denoiseSteps) +
               ".bin";
    }
};


// openpi's pi05_libero: two images, the task alone in the prompt, a 10-action chunk, 10 steps.
inline constexpr VlaConfig openpiLibero{ .size = "3B", .cameras = 2, .actionChunk = 10, .denoiseSteps = 10 };


// How a framework takes its images; each bench names its own.
enum class ImageLayout { CHW, HWC };

struct ImageFormat
{
    ImageLayout layout;
    float min, max;   // the range pixels are normalized to
};

inline constexpr ImageFormat signedCHW{ ImageLayout::CHW, -1.0f, 1.0f };   // SigLIP's input: vAi, MIGraphX, Edge-LLM
inline constexpr ImageFormat unitHWC{ ImageLayout::HWC, 0.0f, 1.0f };      // raw RGB, which vla.cpp normalizes itself


// Pixels in signedCHW, cameras x [C, S, S], in another format.
inline std::vector<float> convertPixels(const std::vector<float>& chw, uint32_t cameras, const ImageFormat& format)
{
    const size_t C = Pi05Model::imageChannels, S = Pi05Model::imageSize;
    const bool sameRange = format.min == signedCHW.min && format.max == signedCHW.max;
    std::vector<float> pixels(chw.size());
    for (size_t b = 0; b < cameras; ++b)
        for (size_t c = 0; c < C; ++c)
            for (size_t y = 0; y < S; ++y)
                for (size_t x = 0; x < S; ++x)
                {
                    const size_t from = ((b * C + c) * S + y) * S + x;
                    const size_t to = format.layout == ImageLayout::CHW ? from : ((b * S + y) * S + x) * C + c;
                    const float value = chw[from];
                    pixels[to] = sameRange ? value : format.min + (value + 1.0f) * 0.5f * (format.max - format.min);
                }
    return pixels;
}


// One prediction's host inputs.
struct Inputs
{
    std::vector<float> pixels;   // cameras x image, in the image format
    std::vector<int> tokens;
    std::vector<float> noise;
};


inline Inputs prepareInputs(const VlaConfig& config, const ImageFormat& format)
{
    const size_t side = Pi05Model::imageSize;
    const size_t pixelCount = config.cameras * Pi05Model::imageChannels * side * side;
    Inputs inputs;
    const auto pixels = readReference(config.imagesPath().string(), pixelCount);
    inputs.noise = readReference(config.noisePath().string(), config.actionCount());
    inputs.tokens.resize(17);
    std::ifstream file(config.dataDir() / "tokens.i32", std::ios::binary);
    if (pixels.empty() || inputs.noise.empty() || !allFinite(pixels.data(), pixelCount) ||
        !allFinite(inputs.noise.data(), config.actionCount()) ||
        !file.read(reinterpret_cast<char*>(inputs.tokens.data()), inputs.tokens.size() * sizeof(int)) ||
        file.peek() != EOF)
    {
        std::fprintf(
            stderr,
            "Invalid LIBERO inputs in %s. Run benchmarks/pi05/scripts/reference.py.\n",
            config.dataDir().string().c_str());
        std::exit(1);
    }
    inputs.pixels = convertPixels(pixels, config.cameras, format);
    return inputs;
}


inline void printVlaConfig(const VlaConfig& config, const Inputs& inputs)
{
    printf(
        "config: pi0.5 %s, openpi pi05_libero policy\n"
        "input: %u cameras x %ux%u, %zu prompt tokens, action chunk %ux%u, %u denoise steps\n",
        config.size,
        config.cameras,
        Pi05Model::imageSize,
        Pi05Model::imageSize,
        inputs.tokens.size(),
        config.actionChunk,
        Pi05Model::actionDim,
        config.denoiseSteps);
    printf("inputs: %s\n", config.dataDir().string().c_str());
    fflush(stdout);
}

}   // namespace bench::pi05

#endif   // BENCHMARKS_PI05_COMMON_VLA_CONFIG_H
