/*=============================================================================
  Written by   oneway@vaistrata.com
  Task         Gemma 3 4B — completes one prompt over images, profiles prefill and decode.
  Assets       data/tokenizers/gemma3/tokenizer.json
                 from  huggingface.co/google/gemma-3-[1b|4b]-it
                 or  huggingface.co/unsloth/gemma-3-[1b|4b]-it
               data/images/paper_captured0.jpg, paper_captured1.jpg, paper_captured2.jpg, paper_captured3.jpg
=============================================================================*/

#include "net.h"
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


/////////////////////////////////////////////////////////////////////////////////////////
// Tag nodes for profiling — group by kernel shape, so identical-shape ops across
// a tower collapse to one row per distinct kernel.
/////////////////////////////////////////////////////////////////////////////////////////
void setProfileTags(gemma3::Net& net)
{
    auto towerLin = [](const char* tower, uint32_t in, uint32_t out) {
        return std::string(tower) + ".Linear.[" + std::to_string(in) + "x" + std::to_string(out) + "]";
    };
    const auto& trf = net.modelCfg.trf;
    const uint32_t D = trf.embedDim;
    const uint32_t H = trf.numQHeads;
    const uint32_t Hkv = trf.numKVHeads;
    const uint32_t Dh = trf.headDim;
    const uint32_t Dq = H * Dh;
    const uint32_t Dkv = Hkv * Dh;
    const uint32_t Dff = trf.ffnHiddenDim;
    const uint32_t V = net.modelCfg.vocabSize;

    // Vision encoder
    if (net.visionEncoder)
    {
        const auto& v = gemma3::VisionConfig::trf;
        auto& vision = net.visionEncoder.value();

        for (auto& b : vision.encoder.blocks)
        {
            b.norm1.setProfileTag("Vision.LayerNorm");
            b.mhAttn.projQ.setProfileTag(towerLin("Vision", v.embedDim, v.embedDim));
            b.mhAttn.projK.setProfileTag(towerLin("Vision", v.embedDim, v.embedDim));
            b.mhAttn.projV.setProfileTag(towerLin("Vision", v.embedDim, v.embedDim));
            b.mhAttn.attn.setProfileTag("Vision.Attn");
            b.mhAttn.projOut.setProfileTag(towerLin("Vision", v.embedDim, v.embedDim));
            b.norm2.setProfileTag("Vision.LayerNorm");
            b.ffn.fc1.setProfileTag(towerLin("Vision", v.embedDim, v.ffnHiddenDim));
            b.ffn.fc2.setProfileTag(towerLin("Vision", v.ffnHiddenDim, v.embedDim));
        }

        vision.patchEmbed.perPatches.setProfileTag("Vision.Permute");

        vision.patchEmbed.project.setProfileTag(
            towerLin("Vision", v.imageChannels * v.patchSize * v.patchSize, v.embedDim));

        vision.encoder.finalNorm.setProfileTag("Vision.LayerNorm");

        vision.connector.pool.setProfileTag("Vision.Pool");
        vision.connector.tokenNorm.setProfileTag("Vision.RmsNorm");
        vision.connector.projector.setProfileTag(towerLin("Vision", v.embedDim, trf.embedDim));

        net.imageCopy.setProfileTag("Vision.IndexCopy");
    }

    // Text decoder
    const std::string textPrefix = net.visionEncoder ? "Text." : "";

    auto textTag = [&textPrefix](const char* tag) { return textPrefix + tag; };

    auto textLin = [&textPrefix](uint32_t in, uint32_t out) {
        return textPrefix + "Linear.[" + std::to_string(in) + "x" + std::to_string(out) + "]";
    };

    for (uint32_t i = 0; i < trf.nBlocks; ++i)
    {
        auto& b = net.decoder.blocks[i];
        b.norm1.setProfileTag(textTag("RmsNorm"));
        b.mhAttn.projQ.setProfileTag(textLin(D, Dq));
        b.mhAttn.projK.setProfileTag(textLin(D, Dkv));
        b.mhAttn.projV.setProfileTag(textLin(D, Dkv));
        b.mhAttn.normQ->setProfileTag(textTag("RmsNorm.QK"));
        b.mhAttn.normK->setProfileTag(textTag("RmsNorm.QK"));
        b.mhAttn.ropeQ->setProfileTag(textTag("Rope"));
        if (b.mhAttn.cacheMgr)
            b.mhAttn.cacheMgr->setProfileTag(textTag("CacheManager"));

        b.mhAttn.attn.setProfileTag(textTag(gemma3::group::isGlobalBlock(i) ? "Attn.global" : "Attn.local"));

        b.mhAttn.projOut.setProfileTag(textLin(Dq, D));
        b.norm2.setProfileTag(textTag("RmsNorm"));
        b.norm3.setProfileTag(textTag("RmsNorm"));
        b.ffn.gateValue.setProfileTag(textLin(D, 2 * Dff));
        b.ffn.gatedMul.setProfileTag(textTag("GatedMul"));
        b.ffn.out.setProfileTag(textLin(Dff, D));
        b.norm4.setProfileTag(textTag("RmsNorm"));
    }

    if (net.visionEncoder)
        net.embedding.setProfileTag("Text.Embedding");
    net.decoder.finalNorm.setProfileTag(textTag("RmsNorm"));
    net.lmHead.setProfileTag(textLin(D, V));
    net.topkSampling.setProfileTag(textTag("Sampling"));
}


int main()
{
    // Load model
    auto modelCfg = gemma3::ModelConfig::get("4B");
    printf("Loading Gemma-%s model...\n", modelCfg.variant);
    // clang-format off
    gemma3::Net net({
        .wDefaultDtype = Dtype::Fp16,
    }, modelCfg, {
        .maxRuntimeContext = 4096,
    });
    // clang-format on

    // Configure the per-node GPU execution-time profiler
    setProfileTags(net);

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
    const uint32_t C = gemma3::VisionConfig::trf.imageChannels;
    const uint32_t S = gemma3::VisionConfig::trf.imageSize;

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
