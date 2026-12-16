/*=============================================================================
  Written by   oneway@vaistrata.com
  Task         PaliGemma — answers one prompt about one image, profiles the
               image prefill and the decode.
  Assets       data/tokenizers/paligemma/tokenizer.json
                 from  huggingface.co/google/paligemma-3b-mix-224
               data/images/dog.jpg
                 ships with the repo
=============================================================================*/

#include "net.h"
#include "profile.h"
#include "google-weights.h"
#include "vai/utils/image-processor.h"
#include "vai/utils/tokenizer.h"
#include "vai/utils/time-checker.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace vai;
namespace paligemma = model::production::paligemma;


int main()
{
    // Load model
    auto modelCfg = paligemma::ModelConfig::_3B_224();
    printf("Loading PaliGemma-%s model...\n", modelCfg.variant);

    // clang-format off
    paligemma::Net net({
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
        loadWeights<"google">(net);
    }

    // Load tokenizer
    utils::Tokenizer tokenizer(VAI_DATA_DIR "/tokenizers/paligemma/tokenizer.json");

    std::string imagePath = VAI_DATA_DIR "/images/dog.jpg";
    const uint32_t C = 3;
    const uint32_t S = modelCfg.imageSize;

    // Preprocess the image
    printf("Loading image: %s\n", imagePath.c_str());
    // clang-format off
    std::vector<float> pixels = utils::ImageProcessor(imagePath)
        .resize(S, utils::Resize::BilinearAlignCorners)    // SigLIP squashes the whole image to its trained square and scales it to [-1, 1].
        .normalize(-1.0f, 1.0f)
        .chw();
    // clang-format on

    // Prepare prompt and encode it to token ids
    std::string prompt = "caption en";
    printf("\nPrompt: \"%s\"\n", prompt.c_str());
    std::vector<int> ids = tokenizer.encode(prompt + "\n", true);
    const uint32_t promptLength = (uint32_t)ids.size();

    // Initialize the input tensors
    Tensor inImage = Tensor({ C, S, S }).setFloats(std::move(pixels));
    Tensor promptTokenIds = Tensor({ promptLength }).setData(ids.data());
    Tensor nextTokenId;

    // Warm-up
    {
        net.prefill(inImage, promptTokenIds, &nextTokenId);
        net.decode(&nextTokenId);
    }

    net.resetCache();
    net.resetProfileRecords();

    // Prefill
    {
        utils::TimeChecker totalTimer(
            "\n"
            "────────────────────────────────────────\n"
            "▶ Prefill {} image + {} prompt tokens in {}ms \n"
            "────────────────────────────────────────",
            modelCfg.numPatches(),
            promptLength);

        net.prefill(inImage, promptTokenIds, &nextTokenId);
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

    // Print the answer — what the model wrote after the prompt, up to <eos>.
    printf("\n=== Answer ===\n");
    const int eosId = tokenizer.pieceToId("<eos>");
    auto first = ids.begin() + promptLength;
    auto last = std::find(first, ids.end(), eosId);
    printf("%s\n", tokenizer.decode(std::vector<int>(first, last)).c_str());
    printf("\n--- Generation complete ---\n");

    return 0;
}
