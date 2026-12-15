/*=============================================================================
  Written by   oneway@vaistrata.com
  Task         pi0 — turns three camera views, a task and the robot's state into
               one action chunk, profiles the prefill and the denoise.
  Assets       data/tokenizers/paligemma/tokenizer.json
                 from  huggingface.co/google/paligemma-3b-mix-224
               data/images/cam_high.jpg, cam_left_wrist.jpg, cam_right_wrist.jpg
                 from  huggingface.co/datasets/suz22/RoboTwin_clean
=============================================================================*/

#include "net.h"
#include "profile.h"
#include "lerobot-weights.h"
#include "processing.h"
#include "vai/utils/image-processor.h"
#include "vai/utils/tokenizer.h"
#include "vai/utils/time-checker.h"
#include <algorithm>
#include <cmath>
#include <iterator>
#include <cstdio>
#include <string>
#include <vector>

using namespace vai;
namespace pi0 = model::production::pi0;


const char* gCameraPaths[] = {
    VAI_DATA_DIR "/images/cam_high.jpg",
    VAI_DATA_DIR "/images/cam_left_wrist.jpg",
    VAI_DATA_DIR "/images/cam_right_wrist.jpg",
};


int main()
{
    // Construct model
    auto modelCfg = pi0::ModelConfig::get();
    printf("Loading pi0-%s model...\n", modelCfg.variant);

    // clang-format off
    pi0::Net net({
        .wDefaultDtype = Dtype::Fp16,
    }, modelCfg, {
        .numCameras = sizeof(gCameraPaths) / sizeof(gCameraPaths[0]),
    });
    // clang-format on

    // Configure the per-node GPU execution-time profiler
    net.enableProfile();

    // Load weights
    printf("Loading weights...\n");
    {
        utils::TimeChecker loadTimer("Weights loaded successfully in {}ms");
        loadWeights<"lerobot">(net);
    }

    // Load tokenizer
    utils::Tokenizer tokenizer(VAI_DATA_DIR "/tokenizers/paligemma/tokenizer.json");

    const uint32_t B = net.runtimeCfg.numCameras;
    const uint32_t C = 3;
    const uint32_t S = modelCfg.imageSize;

    // Preprocess the images and stack them into [B, C, S, S]
    std::vector<float> pixels;
    pixels.reserve(size_t(B) * C * S * S);
    for (uint32_t k = 0; k < B; ++k)
    {
        printf("Loading image %u: %s\n", k, gCameraPaths[k]);
        // clang-format off
        std::vector<float> chw = utils::ImageProcessor(gCameraPaths[k])
            .letterbox(S)  // LeRobot resize_with_pad_torch: no antialias, unlike openpi's JAX
            .normalize(-1.0f, 1.0f)
            .chw();
        // clang-format on
        pixels.insert(pixels.end(), chw.begin(), chw.end());
    }

    // The state is the robot's joint positions, padded to actionDim.
    std::vector<float> states(modelCfg.actionDim, 0.0f);
    for (uint32_t i = 0; i < 6; ++i)
        states[i] = 0.1f * (i + 1);

    // Prepare prompt and encode it to token ids
    std::string prompt = "Take the shoe with patterned bottom from the table and place it on the mat";
    printf("\nTask: \"%s\"\n", prompt.c_str());
    std::vector<int> ids = tokenizer.encode(prompt + "\n", true);
    const uint32_t promptLength = (uint32_t)ids.size();

    // Initialize the input tensors
    Tensor inImages = Tensor({ B, C, S, S }).setFloats(std::move(pixels));
    Tensor promptTokenIds = Tensor({ promptLength }).setData(ids.data());
    Tensor currentStates = Tensor({ 1, modelCfg.actionDim }).setFloats(std::move(states));
    Tensor nextAction = Tensor({ modelCfg.actionChunk, modelCfg.actionDim })
                            .setFloats(std::vector<float>(size_t(modelCfg.actionChunk) * modelCfg.actionDim));

    // Warm-up.
    {
        net.prefill(inImages, promptTokenIds, currentStates);
        net.decode(&nextAction);
    }

    net.resetProfileRecords();

    // Prefill — every image and the prompt in one forward pass, filling the KV cache.
    {
        utils::TimeChecker totalTimer(
            "\n"
            "────────────────────────────────────────\n"
            "▶ Prefill {} image + {} prompt tokens in {}ms \n"
            "────────────────────────────────────────",
            B * modelCfg.numPatches(),
            promptLength);

        net.prefill(inImages, promptTokenIds, currentStates);

        net.sync();   // this sync is not necessary, but it is here to measure the prefill time.
    }

    net.printProfile();

    // Denoise — Euler from noise at t = 1 down to the action chunk at t = 0.
    nextAction.setFloats(pi0::sampleNoise(size_t(modelCfg.actionChunk) * modelCfg.actionDim, 0));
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

    // Print the chunk — the first few steps and dims.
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
