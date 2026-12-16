/*=============================================================================
  Written by   oneway@vaistrata.com
  Task         Qwen3-VL — answers one prompt about one image, profiles the
               image prefill and the decode.
  Assets       data/tokenizers/qwen3vl/tokenizer.json
                 from  huggingface.co/Qwen/Qwen3-VL-2B-Instruct
               data/images/dog.jpg
                 ships with the repo
=============================================================================*/

#include "net.h"
#include "profile.h"
#include "qwen-weights.h"
#include "processing.h"
#include "vai/utils/tokenizer.h"
#include "vai/utils/time-checker.h"
#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

using namespace vai;
namespace qwen3vl = model::experimental::qwen3vl;


int main()
{
    // Load model
    auto modelCfg = qwen3vl::ModelConfig::_2B();
    printf("Loading Qwen3-VL-%s model...\n", modelCfg.variant);

    // clang-format off
    qwen3vl::Net net({
        .wDefaultDtype = Dtype::Fp16,
    }, modelCfg, {
        .maxRuntimeContext = 2048,
    });
    // clang-format on

    // Configure the per-node GPU execution-time profiler
    net.enableProfile();

    // Load weights
    printf("Loading weights...\n");
    {
        utils::TimeChecker loadTimer("Weights loaded successfully in {}ms");
        loadWeights<"qwen">(net);
    }

    // Load tokenizer
    utils::Tokenizer tokenizer(VAI_DATA_DIR "/tokenizers/qwen3vl/tokenizer.json");

    const char* imagePaths[] = {
        VAI_DATA_DIR "/images/dog.jpg",
    };
    const uint32_t B = (uint32_t)std::size(imagePaths);
    const uint32_t C = 3;
    const uint32_t S = net.runtimeCfg.imageSize;

    // Preprocess the images and stack them into [B, C, S, S]
    for (uint32_t b = 0; b < B; ++b)
        printf("Loading image %u: %s\n", b, imagePaths[b]);
    std::vector<float> pixels = qwen3vl::loadImages({ std::begin(imagePaths), std::end(imagePaths) }, S);

    // Prepare prompt and encode it to token ids
    std::string text = "Describe this image.";
    printf("\nPrompt: \"%s\"\n", text.c_str());
    std::string prompt =
        qwen3vl::expandImagePlaceholders(qwen3vl::chatPrompt(text, B), net.visionEncoder.tokensPerImage);
    std::vector<int> ids = tokenizer.encode(prompt);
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

    // Print the answer — what the model wrote after the prompt, up to <|im_end|>.
    printf("\n=== Answer ===\n");
    const int eosId = tokenizer.pieceToId("<|im_end|>");
    auto first = ids.begin() + promptLength;
    auto last = std::find(first, ids.end(), eosId);
    printf("%s\n", tokenizer.decode(std::vector<int>(first, last)).c_str());
    printf("\n--- Generation complete ---\n");

    return 0;
}
