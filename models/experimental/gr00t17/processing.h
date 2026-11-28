#ifndef EXPERIMENTAL_GR00T17_PROCESSING_H
#define EXPERIMENTAL_GR00T17_PROCESSING_H

#include "vai/utils/image-processor.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

namespace model::experimental::gr00t17 {


/////////////////////////////////////////////////////////////////////////////////////////
// Flow-matching noise - splitmix64 through Box-Muller. A sampled chunk is only
// as reproducible as the noise it started from, so the seed is the caller's.
/////////////////////////////////////////////////////////////////////////////////////////
inline std::vector<float> sampleNoise(size_t count, uint64_t seed)
{
    auto next = [state = seed]() mutable {
        state += 0x9E3779B97F4A7C15ull;
        uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z ^= z >> 31;
        return (z >> 11) * 0x1.0p-53;   // [0, 1), 53 significant bits
    };

    std::vector<float> noise(count);
    for (size_t i = 0; i < count; i += 2)
    {
        const double u1 = std::max(next(), 1e-12);   // log(0) is the one input Box-Muller rejects
        const double u2 = next();
        const double r = std::sqrt(-2.0 * std::log(u1));
        const double theta = 2.0 * std::numbers::pi_v<double> * u2;

        noise[i] = float(r * std::cos(theta));
        if (i + 1 < count)
            noise[i + 1] = float(r * std::sin(theta));
    }

    return noise;
}


// The task as the policy was trained on it: lowercase, punctuation dropped
// (re.sub(r"[^\w\s]", "", task.lower())). Bytes past ASCII stay.
inline std::string formalizeLanguage(const std::string& task)
{
    std::string out;
    for (unsigned char c : task)
        if (std::isalnum(c) || c == '_' || std::isspace(c) || c >= 0x80)
            out += char(std::tolower(c));
    return out;
}


// One user turn of the chat template, its images ahead of the text, no reply opened.
inline std::string chatPrompt(const std::string& text, uint32_t imageCount)
{
    std::string prompt = "<|im_start|>user\n";
    for (uint32_t i = 0; i < imageCount; ++i)
        prompt += "<|vision_start|><|image_pad|><|vision_end|>";
    return prompt + text + "<|im_end|>\n";
}


// Each <|image_pad|> becomes tokensPerImage of them, one per token the merger hands an image.
inline std::string expandImagePlaceholders(const std::string& prompt, uint32_t tokensPerImage)
{
    const std::string pad = "<|image_pad|>";

    std::string expanded;
    for (uint32_t i = 0; i < tokensPerImage; ++i)
        expanded += pad;

    std::string out;
    size_t last = 0;
    for (size_t pos; (pos = prompt.find(pad, last)) != std::string::npos; last = pos + pad.size())
        out += prompt.substr(last, pos - last) + expanded;

    return out + prompt.substr(last);
}


/////////////////////////////////////////////////////////////////////////////////////////
// Camera frames - the eval transform, then Qwen3-VL's resize
//
// Each frame's shorter side goes to 256, the centre 95% of each side stays, and the
// shorter side goes to 256 again (albumentations SmallestMaxSize and
// FractionalCenterCrop; bilinear stands in for cv2's INTER_AREA). Qwen3-VL then
// rounds each side to the nearest multiple of 32. Every frame must come out the
// same size, the batch the vision encoder takes.
/////////////////////////////////////////////////////////////////////////////////////////
struct Frames
{
    std::vector<float> pixels;   // [B, 3, height, width], in [-1, 1]
    uint32_t width = 0;
    uint32_t height = 0;
};

inline Frames loadFrames(const std::vector<std::string>& paths)
{
    constexpr uint32_t shortestEdge = 256;
    constexpr double cropFraction = 0.95;
    constexpr uint32_t factor = 32;   // patch 16, merged 2 x 2

    Frames frames;
    for (const std::string& path : paths)
    {
        vai::utils::ImageProcessor image(path);
        image.resizeShorter(shortestEdge);
        image.centerCrop(uint32_t(image.outputWidth() * cropFraction), uint32_t(image.outputHeight() * cropFraction));
        image.resizeShorter(shortestEdge);

        const uint32_t width = factor * uint32_t(std::nearbyint(double(image.outputWidth()) / factor));
        const uint32_t height = factor * uint32_t(std::nearbyint(double(image.outputHeight()) / factor));
        if (frames.width == 0)
        {
            frames.width = width;
            frames.height = height;
        }
        else if (width != frames.width || height != frames.height)
            throw std::invalid_argument("GR00T N1.7 camera frames must share one size");

        // clang-format off
        const std::vector<float>& chw = image
            .resize(width, height, vai::utils::Resize::BicubicAntialiasInt16) // HF Qwen2VLImageProcessorFast: torchvision uint8 bicubic antialias
            .normalize(-1.0f, 1.0f)
            .chw();
        // clang-format on
        frames.pixels.insert(frames.pixels.end(), chw.begin(), chw.end());
    }

    return frames;
}


}   // namespace model::experimental::gr00t17

#endif   // EXPERIMENTAL_GR00T17_PROCESSING_H
