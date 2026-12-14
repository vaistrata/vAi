#include "net.h"
#include "liquid-weights.h"
#include "processing.h"
#include "vai/utils/tokenizer.h"
#include "eva-runtime.h"
#include "bench-inputs.h"
#include "bench-utils.h"
#include "lfm2vl-inputs.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace vai;
namespace lfm2vl = model::experimental::lfm2vl;


// --size names a folder under data/ckpts/lfm2vl/liquid/ and picks its config with it.
constexpr lfm2vl::ModelConfig modelSizes[] = {
    lfm2vl::ModelConfig::_450M(),
    lfm2vl::ModelConfig::_1_6B(),
    lfm2vl::ModelConfig::_3B(),
};


void usage(const char* argv0)
{
    fprintf(stderr, "usage: %s [N ...] [--size NAME] [--image PATH] [--showText]\n", argv0);
    fprintf(stderr, "  N           text tokens after the image, one table row each (default: 128 256 512 1024 2048)\n");
    fprintf(
        stderr,
        "  --size      checkpoint folder under data/ckpts/lfm2vl/liquid/ (default: %s), one of:",
        modelSizes[0].variant);
    for (const lfm2vl::ModelConfig& s : modelSizes)
        fprintf(stderr, " %s", s.variant);
    fprintf(stderr, "\n");
    fprintf(
        stderr,
        "  --image     input image (default: a seeded random %ux%u RGB image)\n",
        lfm2vlImageSize,
        lfm2vlImageSize);
    fprintf(stderr, "  --showText  print rep 0's generated text for the last length after the table\n");
}


int main(int argc, char** argv)
{
    constexpr int nGen = 128;     // decode tokens per timed run
    constexpr int nReps = 5;      // timed decode runs per length
    constexpr int nPPReps = 5;    // timed prefill runs per length
    constexpr int nWarmPre = 1;   // untimed prefills per length after the decode warm-up
    constexpr int nWarmGen = 8;   // untimed decode steps per length
    constexpr int nCtx = 4096;    // = the llama.cpp bench's n_ctx
    constexpr uint32_t seed = 42;

    // N takes the first N tokens of llmParagraph in bench-inputs.h, after the image.
    bool showText = false;
    const char* sizeName = modelSizes[0].variant;
    std::string imagePath;

    std::vector<int> lengths;
    for (int i = 1; i < argc; ++i)
    {
        if (!strcmp(argv[i], "--showText"))
        {
            showText = true;
            continue;
        }
        if (!strcmp(argv[i], "--size") || !strcmp(argv[i], "--image"))
        {
            const bool size = !strcmp(argv[i], "--size");
            if (++i == argc)
            {
                fprintf(stderr, "error: %s needs a value\n", size ? "--size" : "--image");
                usage(argv[0]);
                return 1;
            }
            if (size)
                sizeName = argv[i];
            else
                imagePath = argv[i];
            continue;
        }
        int n = 0;
        if (!parseInt(argv[i], n) || n <= 0)
        {
            usage(argv[0]);
            return 1;
        }
        lengths.push_back(n);
    }
    if (lengths.empty())
        lengths = { 128, 256, 512, 1024, 2048 };

    const lfm2vl::ModelConfig* size = nullptr;
    for (const lfm2vl::ModelConfig& s : modelSizes)
        if (!strcmp(s.variant, sizeName))
        {
            size = &s;
            break;
        }
    if (!size)
    {
        fprintf(stderr, "error: unknown --size '%s'\n", sizeName);
        usage(argv[0]);
        return 1;
    }

    eva::Device device = getVaiDevice();
    printf("device: vendorID 0x%04x, deviceID 0x%04x\n", device.vendorID(), device.deviceID());

    // TopKSampling draws via std::rand() each forward
    srand(seed);

    // Load model
    const auto modelCfg = *size;
    printf("model: lfm2vl %s\n", modelCfg.variant);

    // clang-format off
    lfm2vl::Net net({
        .device = device,
        .wDefaultDtype = Dtype::Fp16,
    }, modelCfg, {
        .maxRuntimeContext = nCtx,
    });
    // clang-format on

    // Load weights
    loadWeights<"liquid">(net);

    // Load tokenizer. Each size ships its own (the 3B's vocabulary differs).
    utils::Tokenizer tokenizer(std::string(VAI_DATA_DIR "/tokenizers/lfm2vl/") + modelCfg.variant + "/tokenizer.json");

    // The image through the processor, as the demo does: one 512 x 512 view for the
    // synthetic image, any number for a file.
    uint32_t width = lfm2vlImageSize, height = lfm2vlImageSize;
    const std::vector<uint8_t> rgb =
        imagePath.empty() ? makeLfm2vlImage() : lfm2vl::decodeImage(imagePath, width, height);
    const std::vector<lfm2vl::ImageView> views = lfm2vl::processImage(rgb, width, height, modelCfg.processorCfg);

    std::vector<Tensor> inViews;
    uint32_t imageTokens = 0;
    for (const lfm2vl::ImageView& view : views)
    {
        const uint32_t rowSize = uint32_t(view.patches.size()) / (view.gridH * view.gridW);
        inViews.push_back(Tensor({ view.gridH, view.gridW, rowSize }).setFloats(view.patches));
        imageTokens += view.numTokens(modelCfg.mergeSize);
    }
    printf("image: %ux%u, %zu view(s), %u image tokens\n", width, height, views.size(), imageTokens);

    // The prompt: the template around the image, then the first N text tokens.
    const std::vector<int> head =
        tokenizer.encode(std::string(lfm2vlUserPrefix) + lfm2vl::imagePrompt(views, modelCfg.mergeSize));
    const std::vector<int> tail = tokenizer.encode(lfm2vlAssistantSuffix);
    const std::vector<int> paragraphTokens = tokenizer.encode(llmParagraph);
    auto makePrompt = [&](int nText) {
        std::vector<int> tokens = head;
        tokens.insert(tokens.end(), paragraphTokens.begin(), paragraphTokens.begin() + nText);
        tokens.insert(tokens.end(), tail.begin(), tail.end());
        return tokens;
    };

    for (int n : lengths)
    {
        if (n > (int)paragraphTokens.size())
        {
            fprintf(stderr, "error: the paragraph has %zu tokens, %d requested\n", paragraphTokens.size(), n);
            return 1;
        }
        if ((int)makePrompt(n).size() + nGen > (int)net.runtimeCfg.maxRuntimeContext)
        {
            fprintf(
                stderr,
                "error: prompt for %d + generation exceeds the %u-token context\n",
                n,
                net.runtimeCfg.maxRuntimeContext);
            return 1;
        }
    }

    Tensor outToken;
    std::vector<int> sanity;   // --showText: rep 0 of the last length, printed at the end
    int sanityLen = 0;

    // Warm-up at the longest length: pipeline creation, buffer allocation and the GPU
    // clock ramp are paid here instead of in the first row.
    {
        const int nMax = *std::max_element(lengths.begin(), lengths.end());
        const std::vector<int> maxPrompt = makePrompt(nMax);

        net.resetCache();
        net.prefill(inViews, Tensor({ (uint32_t)maxPrompt.size() }).setData(maxPrompt.data()), &outToken);

        for (int i = 0; i < nWarmGen; ++i)
            net.decode(&outToken);
    }

    // The prompt column counts every prefilled token: the template, the image tokens and N.
    printLLMHeader(nGen, nReps, nPPReps);

    for (const int nText : lengths)
    {
        const std::vector<int> promptTokens = makePrompt(nText);
        const int nPrompt = (int)promptTokens.size();

        // Reused across prefills, as the demos do: a new Tensor would land on a different
        // device buffer.
        Tensor inTokenIds({ (uint32_t)nPrompt });

        // setData marks the tokens for upload again, so each prefill still copies its
        // prompt to the device, as llama.cpp's does. A prefill runs the vision tower too.
        auto prefill = [&]() -> int {
            net.resetCache();
            inTokenIds.setData(promptTokens.data());
            net.prefill(inViews, inTokenIds, &outToken);
            return (int)outToken.getData<uint32_t>()[0];
        };

        // Warm-up for this length. The last prefill seeds the decode that opens the timed
        // prefills.
        prefill();   // seeds the cache the decode warm-up reads
        for (int i = 0; i < nWarmGen; ++i)
            net.decode(&outToken);

        for (int i = 0; i < nWarmPre; ++i)
            prefill();

        std::vector<double> ppTps, tgTps;
        std::vector<int> generated;

        // Each prefill follows a decode, as in generation, so it re-records its commands.
        // The readback keeps the decode out of the timed span.
        for (int rep = 0; rep < nPPReps; ++rep)
        {
            net.decode(&outToken);
            outToken.getData<uint32_t>();

            double t0 = nowSec();
            prefill();
            ppTps.push_back(nPrompt / (nowSec() - t0));
        }

        for (int rep = 0; rep < nReps; ++rep)
        {
            int tok = prefill();

            bool keep = showText && rep == 0;
            if (keep)
                generated = { tok };

            double t1 = nowSec();
            for (int gen = 0; gen < nGen; ++gen)
            {
                net.decode(&outToken);
                tok = (int)outToken.getData<uint32_t>()[0];
                if (keep)
                    generated.push_back(tok);
            }
            tgTps.push_back(nGen / (nowSec() - t1));
        }

        printLLMRow("vAi", nPrompt, ppTps, tgTps);
        sanity = generated;
        sanityLen = nPrompt;
    }

    if (showText)
    {
        printf("\n=== Generated Text (prompt=%d, rep 0) ===\n", sanityLen);
        printf("%s\n", tokenizer.decode(sanity).c_str());
    }

    return 0;
}
