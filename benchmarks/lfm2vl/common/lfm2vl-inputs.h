#ifndef BENCHMARKS_LFM2VL_COMMON_LFM2VL_INPUTS_H
#define BENCHMARKS_LFM2VL_COMMON_LFM2VL_INPUTS_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>


// One 512 x 512 RGB image: a whole tile, so both frameworks run the vision tower once over
// 32 x 32 patches and put 256 image tokens in the prompt, with no tiling. Seeded, so both
// benches see the same pixels on every run.
inline constexpr uint32_t lfm2vlImageSize = 512;
inline constexpr uint32_t lfm2vlImageSeed = 42;

inline std::vector<uint8_t> makeLfm2vlImage()
{
    std::vector<uint8_t> pixels(size_t(lfm2vlImageSize) * lfm2vlImageSize * 3);
    std::mt19937 generator(lfm2vlImageSeed);
    std::normal_distribution<double> distribution(127.5, 42.5);
    for (uint8_t& value : pixels)
        value = uint8_t(std::round(std::clamp(distribution(generator), 0.0, 255.0)));
    return pixels;
}


// The chat template around the image and the text: the user turn opens with the image,
// <|image_start|> ... <|image_end|> (lfm2vl::imagePrompt on the vAi side, mtmd's LFM2 template
// on the llama.cpp side), then the first N tokens of llmParagraph, then the assistant turn.
inline constexpr const char* lfm2vlUserPrefix = "<|startoftext|><|im_start|>user\n";
inline constexpr const char* lfm2vlAssistantSuffix = "<|im_end|>\n<|im_start|>assistant\n";


#endif   // BENCHMARKS_LFM2VL_COMMON_LFM2VL_INPUTS_H
