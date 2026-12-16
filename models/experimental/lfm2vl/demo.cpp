/*=============================================================================
  Written by   zzennllee@gmail.com
  Task         LFM2.5-VL 450M — answers one prompt about one image, profiles the
               image prefill and the decode.
  Assets       data/ckpts/lfm2vl/liquid/450M/model.safetensors
               data/tokenizers/lfm2vl/450M/tokenizer.json
                 from  huggingface.co/LiquidAI/LFM2.5-VL-450M
               data/images/dog.jpg
=============================================================================*/

#include "net.h"
#include "profile.h"
#include "liquid-weights.h"
#include "processing.h"
#include "vai/utils/tokenizer.h"
#include "vai/utils/time-checker.h"
#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

using namespace vai;
namespace lfm2vl = model::experimental::lfm2vl;


int main()
{
    // Load model
    auto modelCfg = lfm2vl::ModelConfig::_450M();
    printf("Loading LFM2.5-VL-%s model...\n", modelCfg.variant);

    // clang-format off
    lfm2vl::Net net({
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
        loadWeights<"liquid">(net);
    }

    // Load tokenizer. Each size ships its own (the 3B's vocabulary differs).
    utils::Tokenizer tokenizer(std::string(VAI_DATA_DIR "/tokenizers/lfm2vl/") + modelCfg.variant + "/tokenizer.json");

    // Load the image and cut it into the views the vision tower takes: the
    // whole image, or its tiles and a thumbnail.
    const std::string imagePath = VAI_DATA_DIR "/images/dog.jpg";
    printf("Loading image: %s\n", imagePath.c_str());
    uint32_t imgW, imgH;
    std::vector<uint8_t> imgData;
    {
        utils::TimeChecker decodeTimer("Image decoded in {}ms");
        imgData = lfm2vl::decodeImage(imagePath, imgW, imgH);
    }
    printf("Image loaded: %ux%u\n", imgW, imgH);

    const uint32_t downsample = modelCfg.mergeSize;
    std::vector<lfm2vl::ImageView> views;
    {
        utils::TimeChecker preprocessTimer("Image preprocessed in {}ms");
        views = lfm2vl::processImage(imgData, imgW, imgH, modelCfg.processorCfg);
    }

    std::vector<Tensor> inViews;
    uint32_t imageTokens = 0;
    for (const auto& view : views)
    {
        const uint32_t rowSize = uint32_t(view.patches.size()) / (view.gridH * view.gridW);
        inViews.push_back(Tensor({ view.gridH, view.gridW, rowSize }).setFloats(view.patches));
        imageTokens += view.numTokens(downsample);
        printf(
            "  view %zu: %ux%u patches -> %u tokens %s\n",
            inViews.size() - 1,
            view.gridH,
            view.gridW,
            view.numTokens(downsample),
            view.marker.c_str());
    }

    // Prepare prompt and encode it to token ids. The chat template puts the
    // image mid-prompt, one <image> per image token.
    const std::string question = "Describe this image.";
    printf("\nPrompt: \"%s\"\n", question.c_str());
    std::vector<int> ids = tokenizer.encode(
        "<|startoftext|><|im_start|>user\n" + lfm2vl::imagePrompt(views, downsample) + question +
        "<|im_end|>\n<|im_start|>assistant\n");
    const uint32_t promptLength = (uint32_t)ids.size();

    // Initialize the input tensors
    Tensor promptTokenIds = Tensor({ promptLength }).setData(ids.data());
    Tensor nextTokenId;

    // Warm-up
    {
        net.prefill(inViews, promptTokenIds, &nextTokenId);
        net.decode(&nextTokenId);
    }

    net.resetCache();
    net.resetProfileRecords();

    // Prefill
    {
        utils::TimeChecker totalTimer(
            "\n"
            "────────────────────────────────────────\n"
            "▶ Prefill {} image tokens in {} views + {} prompt tokens in {}ms \n"
            "────────────────────────────────────────",
            imageTokens,
            views.size(),
            promptLength - imageTokens);

        net.prefill(inViews, promptTokenIds, &nextTokenId);
        ids.push_back(nextTokenId.getData<uint32_t>()[0]);
    }

    net.printProfile();

    // Decode. The loop runs past <|im_end|> so the timing always covers
    // maxNewTokens; the answer is cut at the first one below.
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
