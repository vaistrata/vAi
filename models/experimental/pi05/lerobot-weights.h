/*=============================================================================
  Written by   oneway@vaistrata.com
  Checkpoint   Each policy reads every *.safetensors file in
               data/ckpts/pi05/lerobot/<ModelConfig::variant>/, taken from the matching
               LeRobot port on HuggingFace:
                 3B  lerobot/pi05_base, lerobot/pi05_libero_base
=============================================================================*/

#ifndef EXPERIMENTAL_PI05_LEROBOT_WEIGHTS_H
#define EXPERIMENTAL_PI05_LEROBOT_WEIGHTS_H

#include "net.h"
#include "vai/engine/weights.h"
#include <cmath>
#include <string>
#include <vector>


namespace model::experimental::pi05::lerobot {

/////////////////////////////////////////////////////////////////////////////////////////
// Timestep embedding - the flow-matching time t as sinusoids, sin half then cos half
//
// emb[i] = sin(2*pi * t / p_i),  emb[D/2 + i] = cos(2*pi * t / p_i),
// p_i = minPeriod * (maxPeriod / minPeriod)^(i / (D/2 - 1))
//
// The periods are the ones the checkpoint was trained with (openpi: 4e-3 and 4.0).
// The time MLP only fits those, so they are constants here, not settings.
/////////////////////////////////////////////////////////////////////////////////////////
inline std::vector<float> timeEmbedding(double t, uint32_t embedDim)
{
    constexpr double minPeriod = 4e-3;
    constexpr double maxPeriod = 4.0;

    const uint32_t half = embedDim / 2;
    std::vector<float> out(embedDim);
    for (uint32_t i = 0; i < half; ++i)
    {
        const double period = minPeriod * std::pow(maxPeriod / minPeriod, double(i) / (half - 1));
        const double angle = 2.0 * 3.14159265358979323846 * t / period;
        out[i] = float(std::sin(angle));
        out[half + i] = float(std::cos(angle));
    }
    return out;
}


/////////////////////////////////////////////////////////////////////////////////////////
// Expert condition - every denoise step's adaRMS rows, computed once on the host
//
// The condition depends on the step alone: t = 1 - k / denoiseSteps, its sinusoid,
// the time MLP, then one dense per norm. So the time MLP and the 37 dense
// projections never reach the GPU; their outputs do, one table row per step.
// Each dense gives scale, shift and gate; the row stores 1 + scale, so the norm
// multiplies by it as it is.
/////////////////////////////////////////////////////////////////////////////////////////
inline std::vector<float> condTable(const Net& net, const vai::Checkpoint& ckpt)
{
    const auto& modelCfg = net.modelCfg;
    const uint32_t S = net.runtimeCfg.denoiseSteps;
    const uint32_t D = modelCfg.actionTrf.embedDim;
    const uint32_t L = modelCfg.actionTrf.nBlocks;
    const uint32_t R = modelCfg.condRows();

    // out[s] = W x[s] + b for every step, W [outDim, inDim] as the checkpoint stores it.
    auto linear = [&](const std::string& prefix, const std::vector<std::vector<float>>& x) {
        vai::Tensor wTen(ckpt[prefix + ".weight"], vai::Dtype::Fp32);
        vai::Tensor bTen(ckpt[prefix + ".bias"], vai::Dtype::Fp32);
        const float* w = static_cast<const float*>(wTen.hostData());
        const float* b = static_cast<const float*>(bTen.hostData());
        const uint32_t outDim = wTen.shape()[0];
        const uint32_t inDim = wTen.shape()[1];

        std::vector<std::vector<float>> out(x.size(), std::vector<float>(outDim));
        for (uint32_t j = 0; j < outDim; ++j)
        {
            const float* row = w + size_t(j) * inDim;
            for (size_t s = 0; s < x.size(); ++s)
            {
                float acc = 0.0f;
                for (uint32_t i = 0; i < inDim; ++i)
                    acc += row[i] * x[s][i];
                out[s][j] = acc + b[j];
            }
        }
        return out;
    };
    auto silu = [](std::vector<std::vector<float>>& x) {
        for (auto& v : x)
            for (float& e : v)
                e = e / (1.0f + std::exp(-e));
    };

    std::vector<std::vector<float>> cond(S);
    for (uint32_t s = 0; s < S; ++s)
        cond[s] = timeEmbedding(1.0 - double(s) / S, D);

    cond = linear("time_mlp_in", cond);
    silu(cond);
    cond = linear("time_mlp_out", cond);
    silu(cond);

    // Rows in the order ActionDecoder cuts them: per block scale1 shift1 g1 scale2 shift2 g2,
    // then the final norm's scale shift. Its gate has no residual to scale.
    std::vector<float> table(size_t(S) * R * D);
    uint32_t r = 0;
    auto putNorm = [&](const std::string& prefix, uint32_t rows) {
        const auto mod = linear(prefix + ".dense", cond);
        for (uint32_t s = 0; s < S; ++s)
            for (uint32_t k = 0; k < rows; ++k)
                for (uint32_t j = 0; j < D; ++j)
                    table[(size_t(s) * R + r + k) * D + j] = mod[s][size_t(k) * D + j] + (k == 0 ? 1.0f : 0.0f);
        r += rows;
    };

    const std::string root = "paligemma_with_expert.gemma_expert.model.";
    for (uint32_t i = 0; i < L; ++i)
    {
        const std::string prefix = root + "layers." + std::to_string(i) + ".";
        putNorm(prefix + "input_layernorm", 3);
        putNorm(prefix + "post_attention_layernorm", 3);
    }
    putNorm(root + "norm", 2);
    VAI_ASSERT(r == R);

    return table;
}


/////////////////////////////////////////////////////////////////////////////////////////
// Weight loading - maps HuggingFace safetensors key names to model members
/////////////////////////////////////////////////////////////////////////////////////////
inline void loadWeights(Net& net, const vai::Checkpoint& ckpt)
{
    // Weights load at the net's wDefaultDtype, norm coefficients and the condition table at Fp32.
    const vai::Dtype wDt = net.config().wDefaultDtype;
    const vai::Dtype normDt = vai::Dtype::Fp32;

    auto loadLin = [&](auto& lin, const std::string& prefix) {
        lin["weight"] = vai::Tensor(ckpt[prefix + ".weight"], wDt);
        lin["bias"] = vai::Tensor(ckpt[prefix + ".bias"], wDt);
    };
    // Gemma's projections carry no bias: the "bias" slot stays empty.
    auto loadLinNoBias = [&](auto& lin, const std::string& prefix) {
        lin["weight"] = vai::Tensor(ckpt[prefix + ".weight"], wDt);
    };
    auto loadLayerNorm = [&](auto& ln, const std::string& prefix) {
        ln["scale"] = vai::Tensor(ckpt[prefix + ".weight"], normDt);
        ln["shift"] = vai::Tensor(ckpt[prefix + ".bias"], normDt);
    };
    // Gemma stores the RMS scale centered on zero. The kernel scales by scale as
    // it is, so the +1 is folded in here — once, at load.
    auto loadRMSNorm = [&](auto& rn, const std::string& wKey) {
        vai::Tensor centered(ckpt[wKey], vai::Dtype::Fp32);
        const float* src = static_cast<const float*>(centered.hostData());
        std::vector<float> scale(src, src + centered.numElements());
        for (float& value : scale)
            value += 1.0f;

        rn["scale"] = vai::Tensor(centered.shape(), normDt).setFloats(std::move(scale));
    };

    // The PaliGemma half of the policy. Its lm_head sits one level above this
    // root, outside the wrapped model.
    const std::string vlm = "paligemma_with_expert.paligemma.model.";

    // Vision tower (SigLIP)
    {
        const auto& modelCfg = net.modelCfg;
        const std::string root = vlm + "vision_tower.vision_model.";

        // The patch projection is stored as a [D, C, P, P] kernel, whose trailing axes
        // are the (c, kh, kw) order a patch row carries — so it loads as a matrix.
        auto& patch = net.patchEmbed;
        patch.project["weight"] =
            vai::Tensor(ckpt[root + "embeddings.patch_embedding.weight"], wDt)
                .reshape({
                    modelCfg.visionTrf.embedDim,
                    modelCfg.visionTrf.imageChannels * modelCfg.visionTrf.patchSize * modelCfg.visionTrf.patchSize,
                });
        patch.project["bias"] = vai::sum(
            ckpt[root + "embeddings.position_embedding.weight"], ckpt[root + "embeddings.patch_embedding.bias"], wDt);

        for (uint32_t i = 0; i < modelCfg.visionTrf.nBlocks; ++i)
        {
            std::string prefix = root + "encoder.layers." + std::to_string(i) + ".";
            auto& block = net.visionEncoder.blocks[i];

            loadLayerNorm(block.norm1, prefix + "layer_norm1");
            loadLayerNorm(block.norm2, prefix + "layer_norm2");

            loadLin(block.mhAttn.projQ, prefix + "self_attn.q_proj");
            loadLin(block.mhAttn.projK, prefix + "self_attn.k_proj");
            loadLin(block.mhAttn.projV, prefix + "self_attn.v_proj");
            loadLin(block.mhAttn.projOut, prefix + "self_attn.out_proj");

            loadLin(block.ffn.fc1, prefix + "mlp.fc1");
            loadLin(block.ffn.fc2, prefix + "mlp.fc2");
        }

        loadLayerNorm(net.visionEncoder.finalNorm, root + "post_layernorm");
    }

    // Multimodal projector
    loadLin(net.projector, vlm + "multi_modal_projector.linear");

    // Token embedding. Gemma ties the table to the LM head, and the export
    // wrote only the head — so that tensor is the table, read from the tied end.
    net.promptEmbed["weight"] = vai::Tensor(ckpt["paligemma_with_expert.paligemma.lm_head.weight"], wDt);

    // Both Gemma stacks share the attention and FFN key names. Only the
    // language stack has norm weights; the expert's norms are the condition.
    auto loadGemmaBlock = [&](auto& block, const std::string& prefix) {
        // Self attention projections. The action expert's are one projection, Q, K and V
        // stacked in that order (QkvLayout::Fused).
        if constexpr (requires { block.mhAttn.projQKV; })
            block.mhAttn.projQKV["weight"] = vai::concat({ ckpt[prefix + "self_attn.q_proj.weight"],
                                                           ckpt[prefix + "self_attn.k_proj.weight"],
                                                           ckpt[prefix + "self_attn.v_proj.weight"] },
                                                         wDt);
        else
        {
            loadLinNoBias(block.mhAttn.projQ, prefix + "self_attn.q_proj");
            loadLinNoBias(block.mhAttn.projK, prefix + "self_attn.k_proj");
            loadLinNoBias(block.mhAttn.projV, prefix + "self_attn.v_proj");
        }
        loadLinNoBias(block.mhAttn.projOut, prefix + "self_attn.o_proj");

        // FFN projections (GeGLU). gate and value are one projection here, so
        // their rows are stacked — gate first, the half GatedMul activates.
        block.ffn.gateValue["weight"] =
            vai::concat({ ckpt[prefix + "mlp.gate_proj.weight"], ckpt[prefix + "mlp.up_proj.weight"] }, wDt);
        loadLinNoBias(block.ffn.out, prefix + "mlp.down_proj");
    };

    for (uint32_t i = 0; i < net.modelCfg.languageTrf.nBlocks; ++i)
    {
        std::string prefix = vlm + "language_model.layers." + std::to_string(i) + ".";
        auto& block = net.languageEncoder.blocks[i];

        loadRMSNorm(block.norm1, prefix + "input_layernorm.weight");
        loadRMSNorm(block.norm2, prefix + "post_attention_layernorm.weight");
        loadGemmaBlock(block, prefix);
    }
    loadRMSNorm(net.languageEncoder.finalNorm, vlm + "language_model.norm.weight");

    for (uint32_t i = 0; i < net.modelCfg.actionTrf.nBlocks; ++i)
    {
        std::string prefix = "paligemma_with_expert.gemma_expert.model.layers." + std::to_string(i) + ".";
        loadGemmaBlock(net.actionDecoder.blocks[i], prefix);
    }

    // Flow-matching head — the projections that open and close the suffix, and
    // the condition table that stands in for the time MLP and the expert's norms.
    loadLin(net.actionProj, "action_in_proj");
    loadLin(net.velocityHead, "action_out_proj");

    const auto& modelCfg = net.modelCfg;
    net.condTable["table"] =
        vai::Tensor({ net.runtimeCfg.denoiseSteps, modelCfg.condRows(), modelCfg.actionTrf.embedDim }, vai::Dtype::Fp32)
            .setFloats(condTable(net, ckpt));
}

}   // namespace model::experimental::pi05::lerobot


// loadWeights<"lerobot">(net) — composes the path in Checkpoint and loads it.
template <>
inline void loadWeights<"lerobot", model::experimental::pi05::Net>(model::experimental::pi05::Net& net)
{
    std::string dir = std::string(VAI_DATA_DIR "/ckpts/pi05/lerobot/") + net.modelCfg.variant;
    model::experimental::pi05::lerobot::loadWeights(net, vai::Checkpoint(dir));
}

#endif   // EXPERIMENTAL_PI05_LEROBOT_WEIGHTS_H
