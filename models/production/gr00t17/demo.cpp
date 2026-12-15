/*=============================================================================
  Written by   oneway@vaistrata.com
  Task         GR00T N1.7 — turns three camera views at two moments, a task and the
               robot's state into one action chunk, profiles the prefill and the
               denoise.
  Assets       data/tokenizers/qwen3vl/tokenizer.json
                 from  huggingface.co/Qwen/Qwen3-VL-2B-Instruct (Cosmos-Reason2-2B keeps it)
               data/images/cam_high.jpg, cam_left_wrist.jpg, cam_right_wrist.jpg
                 from  huggingface.co/datasets/suz22/RoboTwin_clean
=============================================================================*/

#include "net.h"
#include "profile.h"
#include "nvidia-weights.h"
#include "processing.h"
#include "vai/utils/tokenizer.h"
#include "vai/utils/time-checker.h"
#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

using namespace vai;
namespace gr00t = model::production::gr00t17;


// Earlier frames first, then the current ones; within a moment, cameras in Embodiment::cameras order.
// clang-format off
const char* gFramePaths[] = {
    VAI_DATA_DIR "/images/cam_high.jpg",
    VAI_DATA_DIR "/images/cam_left_wrist.jpg",
    VAI_DATA_DIR "/images/cam_right_wrist.jpg",
    VAI_DATA_DIR "/images/cam_high.jpg",
    VAI_DATA_DIR "/images/cam_left_wrist.jpg",
    VAI_DATA_DIR "/images/cam_right_wrist.jpg",
};
// clang-format on


int main()
{
    // Construct model
    constexpr auto modelCfg = gr00t::ModelConfig::get("xdof_relative_eef_relative_joint");
    printf("Loading GR00T-N1.7-%s model...\n", modelCfg.variant);

    constexpr gr00t::Embodiment emb = modelCfg.embodiment;
    static_assert(
        emb.frameCount() == sizeof(gFramePaths) / sizeof(gFramePaths[0]),
        "gFramePaths must hold every frame of the embodiment");

    // clang-format off
    gr00t::Net net({
        .wDefaultDtype = Dtype::Fp16,
    }, modelCfg);
    // clang-format on

    // Configure the per-node GPU execution-time profiler
    net.enableProfile();

    // Load weights
    printf("Loading weights...\n");
    {
        utils::TimeChecker loadTimer("Weights loaded successfully in {}ms");
        loadWeights<"nvidia">(net);
    }

    // Load tokenizer
    utils::Tokenizer tokenizer(VAI_DATA_DIR "/tokenizers/qwen3vl/tokenizer.json");

    const uint32_t B = emb.frameCount();
    const uint32_t C = 3;

    // Preprocess the frames and stack them into [B, C, H, W]
    for (uint32_t k = 0; k < B; ++k)
        printf("Loading image %u: %s\n", k, gFramePaths[k]);
    gr00t::Frames frames = gr00t::loadFrames({ std::begin(gFramePaths), std::end(gFramePaths) }, emb);
    const uint32_t tokensPerImage = modelCfg.tokensPerImage();

    // The state is the robot's normalized state, padded to stateDim.
    std::vector<float> states(modelCfg.stateDim, 0.0f);
    for (uint32_t i = 0; i < 6; ++i)
        states[i] = 0.1f * (i + 1);

    // Prepare prompt and encode it to token ids
    std::string prompt = "Take the shoe with patterned bottom from the table and place it on the mat";
    printf("\nEmbodiment: %s\nTask: \"%s\"\n", emb.name, prompt.c_str());
    prompt = gr00t::expandImagePlaceholders(
        gr00t::chatPrompt(gr00t::formalizeLanguage(prompt), emb.frameCount()), tokensPerImage);
    std::vector<int> ids = tokenizer.encode(prompt);
    const uint32_t promptLength = (uint32_t)ids.size();

    // Initialize the input tensors
    Tensor inImages = Tensor({ B, C, frames.height, frames.width }).setFloats(std::move(frames.pixels));
    Tensor promptTokenIds = Tensor({ promptLength }).setData(ids.data());
    Tensor inState = Tensor({ 1, modelCfg.stateDim }).setFloats(std::move(states));
    Tensor nextAction =
        Tensor({ modelCfg.actionChunk, modelCfg.actionDim })
            .setFloats(std::vector<float>(size_t(modelCfg.actionChunk) * modelCfg.actionDim));

    // Warm-up.
    {
        net.prefill(inImages, promptTokenIds, inState);
        net.decode(&nextAction);
    }

    net.resetProfileRecords();

    // Prefill — every frame and the prompt in one forward pass, leaving the DiT its context.
    {
        utils::TimeChecker totalTimer(
            "\n"
            "────────────────────────────────────────\n"
            "▶ Prefill {} image + {} text tokens in {}ms \n"
            "────────────────────────────────────────",
            B * tokensPerImage,
            promptLength - B * tokensPerImage);

        net.prefill(inImages, promptTokenIds, inState);

        net.sync();   // this sync is not necessary, but it is here to measure the prefill time.
    }

    net.printProfile();

    // Denoise — Euler from noise at t = 0 up to the action chunk at t = 1.
    nextAction.setFloats(gr00t::sampleNoise(size_t(modelCfg.actionChunk) * modelCfg.actionDim, 0));
    {
        const uint32_t steps = net.runtimeCfg.denoiseSteps;

        utils::TimeChecker totalTimer(
            "\n"
            "────────────────────────────────────────\n"
            "▶ Denoise {} steps over a {}-step chunk in {}ms \n"
            "────────────────────────────────────────",
            steps,
            modelCfg.actionChunk);

        net.decode(&nextAction);

        net.sync();   // this sync is not necessary, but it is here to measure the denoise time.
    }

    net.printProfile();

    // Print the chunk — the first few steps and dims, still normalized.
    printf("\n=== Action chunk (%u steps x %u dims) ===\n", modelCfg.actionChunk, modelCfg.actionDim);
    const uint32_t showSteps = std::min(modelCfg.actionChunk, 5u);
    const uint32_t showDims = std::min(modelCfg.actionDim, 8u);
    const float* a = nextAction.getData<float>();
    for (uint32_t s = 0; s < showSteps; ++s)
    {
        printf("  t%-2u ", s);
        for (uint32_t d = 0; d < showDims; ++d)
            printf("% .4f ", a[size_t(s) * modelCfg.actionDim + d]);
        printf("...\n");
    }
    printf("  ...\n");

    printf("\n--- Action chunk complete ---\n");

    return 0;
}
