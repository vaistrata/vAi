/*=============================================================================
  Written by   oneway@vaistrata.com
  Task         Gemma 3 4B — completes one prompt over images, profiles prefill and decode.
  Assets       data/tokenizers/gemma3/tokenizer.json
                 from  huggingface.co/google/gemma-3-[1b|4b]-it
                 or  huggingface.co/unsloth/gemma-3-[1b|4b]-it
               data/images/paper_captured0.jpg, paper_captured1.jpg, paper_captured2.jpg, paper_captured3.jpg
=============================================================================*/

#include "net.h"
#include "profile.h"
#include "google-weights.h"
#include "processing.h"
#include "vai/utils/tokenizer.h"
#include "vai/utils/time-checker.h"
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace vai;
namespace gemma3 = model::production::gemma3;


int main()
{
    // Load model
    auto modelCfg = gemma3::ModelConfig::_4B();
    printf("Loading Gemma-%s model...\n", modelCfg.variant);

    // clang-format off
    gemma3::Net net({
        .wDefaultDtype = Dtype::Fp16,
    }, modelCfg, {
        .maxRuntimeContext = 4096,
    });
    // clang-format on

    // Configure the per-node GPU execution-time profiler
    net.enableProfile();

    // Load weights
    printf("Loading weights...\n");
    {
        utils::TimeChecker loadTimer("Weights loaded successfully in {}ms");
        loadWeights<"google">(net);
    }

    // Load tokenizer
    utils::Tokenizer tokenizer(VAI_DATA_DIR "/tokenizers/gemma3/tokenizer.json");

    const char* imagePaths[] = {
        VAI_DATA_DIR "/images/paper_captured0.jpg",
        // VAI_DATA_DIR "/images/paper_captured1.jpg",
        // VAI_DATA_DIR "/images/paper_captured2.jpg",
        // VAI_DATA_DIR "/images/paper_captured3.jpg",
    };
    const uint32_t B = (uint32_t)std::size(imagePaths);
    const uint32_t C = 3;
    const uint32_t S = net.modelCfg.imageSize;

    // Preprocess the images and stack them into [B, C, S, S]
    for (uint32_t b = 0; b < B; ++b)
        printf("Loading image %u: %s\n", b, imagePaths[b]);
    std::vector<float> pixels = gemma3::loadImages({ std::begin(imagePaths), std::end(imagePaths) }, S);

    // Prepare prompt and encode it to token ids
    std::string prompt = "Summarize the image(s).";
    for (uint32_t b = 0; b < B; ++b)
        prompt = "<start_of_image>" + prompt;
    printf("\nPrompt: \"%s\"\n", prompt.c_str());
    prompt = gemma3::expandImagePlaceholders(prompt, net.visionEncoder->tokensPerImage);
    std::vector<int> ids = tokenizer.encode(prompt, true);
    const uint32_t promptLength = (uint32_t)ids.size();

    // Initialize the input tensors
    Tensor inImages = Tensor({ B, C, S, S }).setFloats(std::move(pixels));
    Tensor promptTokenIds = Tensor({ promptLength }).setData(ids.data());
    Tensor nextTokenId;

    // Warm-up
    {
        net.prefill(inImages, promptTokenIds, &nextTokenId);
        net.decode(&nextTokenId);
    }

    net.resetCache();
    net.resetProfileRecords();

    // Prefill
    {
        utils::TimeChecker totalTimer(
            "\n"
            "────────────────────────────────────────\n"
            "▶ Prefill {} tokens in {}ms \n"
            "────────────────────────────────────────",
            promptLength);

        net.prefill(inImages, promptTokenIds, &nextTokenId);
        ids.push_back(nextTokenId.getData<uint32_t>()[0]);
    }

    net.printProfile();

    // Decode
    {
        const int maxNewTokens = 128;

        utils::TimeChecker totalTimer(
            "\n"
            "────────────────────────────────────────\n"
            "▶ Decode {} tokens in {}ms \n"
            "────────────────────────────────────────",
            maxNewTokens);

        for (int gen = 0; gen < maxNewTokens; gen++)
        {
            net.decode(&nextTokenId);
            ids.push_back(nextTokenId.getData<uint32_t>()[0]);
        }
    }

    net.printProfile();

    // Print final generated text
    printf("\n=== Final Generated Text ===\n");
    std::string generatedText = tokenizer.decode(ids);
    printf("%s\n", generatedText.c_str());
    printf("\n--- Generation complete ---\n");

    return 0;
}
