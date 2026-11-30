/*=============================================================================
  Written by   oneway@vaistrata.com
  Task         GR00T N1.7 — turns two camera views at two moments, a task and the
               robot's state into one action chunk, profiles the prefill and the
               denoise.
  Assets       data/tokenizers/qwen3vl/tokenizer.json
                 from  huggingface.co/Qwen/Qwen3-VL-2B-Instruct (Cosmos-Reason2-2B keeps it)
               data/images/cam_high.jpg, cam_left_wrist.jpg
                 from  huggingface.co/datasets/suz22/RoboTwin_clean
=============================================================================*/

#include "net.h"
#include "nvidia-weights.h"
#include "processing.h"
#include "vai/utils/tokenizer.h"
#include "vai/utils/time-checker.h"
#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

using namespace vai;
namespace gr00t = model::experimental::gr00t17;


/////////////////////////////////////////////////////////////////////////////////////////
// Tag nodes for profiling — group by kernel shape, so identical-shape ops across
// a tower collapse to one row per distinct kernel.
/////////////////////////////////////////////////////////////////////////////////////////
void setProfileTags(gr00t::Net& net)
{
    auto lin = [](const char* tower, uint32_t in, uint32_t out) {
        return std::string(tower) + ".Linear.[" + std::to_string(in) + "x" + std::to_string(out) + "]";
    };

    // Vision tower
    const auto& modelCfg = net.modelCfg;
    const auto& vitCfg = modelCfg.vision.trf;
    const uint32_t Dv = vitCfg.embedDim;
    const uint32_t Dvff = vitCfg.ffnHiddenDim;
    const uint32_t D = modelCfg.languageTrf.embedDim;

    auto& vision = net.visionEncoder;
    for (auto& b : vision.encoder.blocks)
    {
        b.norm1.setProfileTag("Vision.LayerNorm");
        b.mhAttn.projQKV.setProfileTag(lin("Vision", Dv, 3 * Dv));
        if (b.mhAttn.ropeQ)
            b.mhAttn.ropeQ->setProfileTag("Vision.Rope");
        if (b.mhAttn.ropeK)
            b.mhAttn.ropeK->setProfileTag("Vision.Rope");
        b.mhAttn.attn.setProfileTag("Vision.Attn");
        b.mhAttn.projOut.setProfileTag(lin("Vision", Dv, Dv));
        b.norm2.setProfileTag("Vision.LayerNorm");
        b.ffn.fc1.setProfileTag(lin("Vision", Dv, Dvff));
        b.ffn.fc2.setProfileTag(lin("Vision", Dvff, Dv));
    }
    vision.patchEmbed.perPatches.setProfileTag("Vision.Permute");
    vision.patchEmbed.project.setProfileTag(
        lin("Vision", vitCfg.imageChannels * vitCfg.patchSize * vitCfg.patchSize, Dv));
    vision.posEmbed.setProfileTag("Vision.PosEmbed");

    vision.encoder.finalNorm.setProfileTag("Vision.LayerNorm");
    vision.connector.projector.fc1.setProfileTag(lin("Vision", 4 * Dv, 4 * Dv));
    vision.connector.projector.fc2.setProfileTag(lin("Vision", 4 * Dv, D));
    for (auto& c : vision.deepConnectors)
    {
        if (c.tokenNorm)
            c.tokenNorm->setProfileTag("Vision.LayerNorm");
        c.projector.fc1.setProfileTag(lin("Vision", 4 * Dv, 4 * Dv));
        c.projector.fc2.setProfileTag(lin("Vision", 4 * Dv, D));
    }
    net.imageCopy.setProfileTag("Vision.IndexCopy");

    // Language tower
    const auto& langCfg = modelCfg.languageTrf;
    const uint32_t Dq = langCfg.numQHeads * langCfg.headDim;     // Q projection
    const uint32_t Dkv = langCfg.numKVHeads * langCfg.headDim;   // K/V projection
    const uint32_t Dff = langCfg.ffnHiddenDim;

    for (auto& b : net.languageEncoder.blocks)
    {
        b.norm1.setProfileTag("Language.RmsNorm");
        b.mhAttn.projQ.setProfileTag(lin("Language", D, Dq));
        b.mhAttn.projK.setProfileTag(lin("Language", D, Dkv));
        b.mhAttn.projV.setProfileTag(lin("Language", D, Dkv));
        if (b.mhAttn.normQ)
            b.mhAttn.normQ->setProfileTag("Language.RmsNorm.QK");
        if (b.mhAttn.normK)
            b.mhAttn.normK->setProfileTag("Language.RmsNorm.QK");
        if (b.mhAttn.ropeQ)
            b.mhAttn.ropeQ->setProfileTag("Language.Rope");
        if (b.mhAttn.ropeK)
            b.mhAttn.ropeK->setProfileTag("Language.Rope");
        b.mhAttn.attn.setProfileTag("Language.Attn");
        b.mhAttn.projOut.setProfileTag(lin("Language", Dq, D));
        b.norm2.setProfileTag("Language.RmsNorm");
        b.ffn.gateValue.setProfileTag(lin("Language", D, 2 * Dff));
        b.ffn.gatedMul.setProfileTag("Language.GatedMul");
        b.ffn.out.setProfileTag(lin("Language", Dff, D));
    }
    for (auto& add : net.languageEncoder.deepAdds)
        add.setProfileTag("Language.IndexAdd");
    net.embedding.setProfileTag("Language.Embedding");
    net.languageEncoder.finalNorm.setProfileTag("Language.RmsNorm");

    // The action head's pass over the backbone tokens, and what the prefill leaves the steps
    const uint32_t Dvl = modelCfg.vlTrf.embedDim;
    const uint32_t Dvlff = modelCfg.vlTrf.ffnHiddenDim;
    net.vlSelfAttention.norm.setProfileTag("VL.LayerNorm");
    for (auto& b : net.vlSelfAttention.blocks)
    {
        b.norm1.setProfileTag("VL.LayerNorm");
        b.mhAttn.projQ.setProfileTag(lin("VL", Dvl, Dvl));
        b.mhAttn.projK.setProfileTag(lin("VL", Dvl, Dvl));
        b.mhAttn.projV.setProfileTag(lin("VL", Dvl, Dvl));
        b.mhAttn.attn.setProfileTag("VL.Attn");
        b.mhAttn.projOut.setProfileTag(lin("VL", Dvl, Dvl));
        b.norm2.setProfileTag("VL.LayerNorm");
        b.ffn.fc1.setProfileTag(lin("VL", Dvl, Dvlff));
        b.ffn.fc2.setProfileTag(lin("VL", Dvlff, Dvl));
    }
    net.imageTokens.setProfileTag("VL.IndexSelect");
    net.textTokens.setProfileTag("VL.IndexSelect");

    const uint32_t Da = modelCfg.actionTrf.embedDim;
    const uint32_t Daff = modelCfg.actionTrf.ffnHiddenDim;
    for (auto& kv : net.crossKv)
    {
        kv.projK.setProfileTag(lin("VL", Dvl, Da));
        kv.projV.setProfileTag(lin("VL", Dvl, Da));
        kv.perK.setProfileTag("VL.Permute");
        kv.perV.setProfileTag("VL.Permute");
    }
    net.stateEncoder.fc1.setProfileTag(lin("State", modelCfg.stateDim, modelCfg.hiddenDim));
    net.stateEncoder.fc2.setProfileTag(lin("State", modelCfg.hiddenDim, Da));

    // DiT
    for (auto& b : net.actionDiT.blocks)
    {
        b.norm1.setProfileTag("Action.LayerNorm");
        if (b.selfAttn)
        {
            b.selfAttn->projQ.setProfileTag(lin("Action", Da, Da));
            b.selfAttn->projK.setProfileTag(lin("Action", Da, Da));
            b.selfAttn->projV.setProfileTag(lin("Action", Da, Da));
            b.selfAttn->attn.setProfileTag("Action.Attn");
            b.selfAttn->projOut.setProfileTag(lin("Action", Da, Da));
        }
        else if (b.crossAttn)
        {
            auto& cross = *b.crossAttn;
            cross.projQ.setProfileTag(lin("Action", Da, Da));
            cross.attn.setProfileTag("Action.CrossAttn");
            cross.projOut.setProfileTag(lin("Action", Da, Da));
        }
        b.norm3.setProfileTag("Action.LayerNorm");
        b.ffn.fc1.setProfileTag(lin("Action", Da, Daff));
        b.ffn.fc2.setProfileTag(lin("Action", Daff, Da));
    }
    net.actionDiT.finalNorm.setProfileTag("Action.LayerNorm");
    net.actionDiT.projOut.setProfileTag(lin("Action", Da, modelCfg.hiddenDim));

    net.stepTable.setProfileTag("Action.CyclicTableReader");
    net.actionEncoder.w1.setProfileTag(lin("Action", modelCfg.actionDim, Da));
    net.actionEncoder.w2.setProfileTag(lin("Action", Da, Da));
    net.actionEncoder.w3.setProfileTag(lin("Action", Da, Da));
    net.catStateActions.setProfileTag("Action.Concat");
    net.actionDecoder.setProfileTag(lin("Action", modelCfg.hiddenDim, modelCfg.hiddenDim));
    net.velocityHead.setProfileTag("Action.VelocityHead");
}


int main()
{
    // Construct model
    auto modelCfg = gr00t::ModelConfig::_3B();
    printf("Loading GR00T-N1.7-%s model...\n", modelCfg.variant);
    // clang-format off
    gr00t::Net net({
        .wDefaultDtype = Dtype::Fp16,
    }, modelCfg);
    // clang-format on

    // Configure the per-node GPU execution-time profiler
    setProfileTags(net);

    // Load weights
    printf("Loading weights...\n");
    {
        utils::TimeChecker loadTimer("Weights loaded successfully in {}ms");
        loadWeights<"nvidia">(net);
    }

    // Load tokenizer
    utils::Tokenizer tokenizer(VAI_DATA_DIR "/tokenizers/qwen3vl/tokenizer.json");

    // Frames in time order, the views of one moment together. The embodiment
    // (oxe_droid_relative_eef_relative_joint) reads its two views 15 steps back and
    // now; this demo has one moment, so both moments show it.
    const std::vector<std::string> imagePaths = {
        VAI_DATA_DIR "/images/cam_high.jpg",
        VAI_DATA_DIR "/images/cam_left_wrist.jpg",
        VAI_DATA_DIR "/images/cam_high.jpg",
        VAI_DATA_DIR "/images/cam_left_wrist.jpg",
    };
    const uint32_t B = (uint32_t)imagePaths.size();
    const uint32_t C = modelCfg.vision.trf.imageChannels;

    // Preprocess the frames and stack them into [B, C, H, W]
    for (uint32_t k = 0; k < B; ++k)
        printf("Loading image %u: %s\n", k, imagePaths[k].c_str());
    gr00t::Frames frames = gr00t::loadFrames(imagePaths);
    const uint32_t tokensPerImage = (frames.width / 32) * (frames.height / 32);

    // The state is the robot's normalized state, padded to stateDim.
    std::vector<float> states(modelCfg.stateDim, 0.0f);
    for (uint32_t i = 0; i < 6; ++i)
        states[i] = 0.1f * (i + 1);

    // Prepare prompt and encode it to token ids
    std::string task = "Take the shoe with patterned bottom from the table and place it on the mat";
    printf("\nTask: \"%s\"\n", task.c_str());
    std::string prompt =
        gr00t::expandImagePlaceholders(gr00t::chatPrompt(gr00t::formalizeLanguage(task), B), tokensPerImage);
    std::vector<int> ids = tokenizer.encode(prompt);
    const uint32_t promptLength = (uint32_t)ids.size();

    // Initialize the input tensors
    Tensor inImages = Tensor({ B, C, frames.height, frames.width }).setFloats(std::move(frames.pixels));
    Tensor promptTokenIds = Tensor({ promptLength }).setData(ids.data());
    Tensor inState = Tensor({ 1, modelCfg.stateDim }).setFloats(std::move(states));
    Tensor nextAction =
        Tensor({ modelCfg.actionHorizon, modelCfg.actionDim })
            .setFloats(std::vector<float>(size_t(modelCfg.actionHorizon) * modelCfg.actionDim));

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
    nextAction.setFloats(gr00t::sampleNoise(size_t(modelCfg.actionHorizon) * modelCfg.actionDim, 0));
    {
        const uint32_t steps = net.runtimeCfg.denoiseSteps;

        utils::TimeChecker totalTimer(
            "\n"
            "────────────────────────────────────────\n"
            "▶ Denoise {} steps over a {}-step chunk in {}ms \n"
            "────────────────────────────────────────",
            steps,
            modelCfg.actionHorizon);

        net.decode(&nextAction);

        net.sync();   // this sync is not necessary, but it is here to measure the denoise time.
    }

    net.printProfile();

    // Print the chunk — the first few steps and dims, still normalized.
    printf("\n=== Action chunk (%u steps x %u dims) ===\n", modelCfg.actionHorizon, modelCfg.actionDim);
    const uint32_t showSteps = std::min(modelCfg.actionHorizon, 5u);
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
