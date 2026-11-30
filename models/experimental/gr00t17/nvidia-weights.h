/*=============================================================================
  Written by   oneway@vaistrata.com
  Checkpoint   Each policy reads every *.safetensors file in
               data/ckpts/gr00t17/nvidia/<ModelConfig::variant>/, taken from the
               matching NVIDIA repo on HuggingFace:
                 3B  nvidia/GR00T-N1.7-3B
=============================================================================*/

#ifndef EXPERIMENTAL_GR00T17_NVIDIA_WEIGHTS_H
#define EXPERIMENTAL_GR00T17_NVIDIA_WEIGHTS_H

#include "net.h"
#include "vai/engine/weights.h"
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>


namespace model::experimental::gr00t17::nvidia {

/////////////////////////////////////////////////////////////////////////////////////////
// Timestep embeddings - the discretized time t as sinusoids
//
// timestepEmbedding, the DiT's (diffusers Timesteps, flip_sin_to_cos, shift 1):
//   emb[i] = cos(t * f_i),  emb[D/2 + i] = sin(t * f_i),  f_i = 10000^(-i / (D/2 - 1))
// actionTimeEmbedding, the action encoder's:
//   emb[i] = sin(t * f_i),  emb[D/2 + i] = cos(t * f_i),  f_i = 10000^(-i / (D/2))
/////////////////////////////////////////////////////////////////////////////////////////
inline std::vector<float> timestepEmbedding(double t, uint32_t embedDim)
{
    const uint32_t half = embedDim / 2;
    std::vector<float> out(embedDim);
    for (uint32_t i = 0; i < half; ++i)
    {
        const double angle = t * std::exp(-std::log(10000.0) * i / (half - 1));
        out[i] = float(std::cos(angle));
        out[half + i] = float(std::sin(angle));
    }
    return out;
}

inline std::vector<float> actionTimeEmbedding(double t, uint32_t embedDim)
{
    const uint32_t half = embedDim / 2;
    std::vector<float> out(embedDim);
    for (uint32_t i = 0; i < half; ++i)
    {
        const double angle = t * std::exp(-std::log(10000.0) * i / half);
        out[i] = float(std::sin(angle));
        out[half + i] = float(std::cos(angle));
    }
    return out;
}


/////////////////////////////////////////////////////////////////////////////////////////
// Embodiment linear - one embodiment's weights of a CategorySpecificLinear
//
// The checkpoint keeps W [numEmbodiments, inDim, outDim] and b [numEmbodiments, outDim].
// The run serves one embodiment, so its slice loads as a plain Linear, transposed to
// the [outDim, inDim] a Linear reads.
/////////////////////////////////////////////////////////////////////////////////////////
struct EmbodimentLinear
{
    uint32_t inDim, outDim;
    std::vector<float> weight;   // [outDim, inDim]
    std::vector<float> bias;     // [outDim]
};

inline EmbodimentLinear embodimentLinear(const vai::Checkpoint& ckpt, const std::string& prefix, uint32_t embodiment)
{
    vai::Tensor wTen(ckpt[prefix + ".W"], vai::Dtype::Fp32);
    vai::Tensor bTen(ckpt[prefix + ".b"], vai::Dtype::Fp32);
    const auto& shape = wTen.shape();
    VAI_ASSERT(shape.size() == 3 && embodiment < shape[0]);

    EmbodimentLinear lin{ .inDim = shape[1], .outDim = shape[2] };
    const float* w = static_cast<const float*>(wTen.hostData()) + size_t(embodiment) * lin.inDim * lin.outDim;
    const float* b = static_cast<const float*>(bTen.hostData()) + size_t(embodiment) * lin.outDim;

    lin.weight.resize(size_t(lin.outDim) * lin.inDim);
    for (uint32_t i = 0; i < lin.inDim; ++i)
        for (uint32_t o = 0; o < lin.outDim; ++o)
            lin.weight[size_t(o) * lin.inDim + i] = w[size_t(i) * lin.outDim + o];
    lin.bias.assign(b, b + lin.outDim);
    return lin;
}


/////////////////////////////////////////////////////////////////////////////////////////
// Step table - every denoise step's DiT condition and action encoder rows, computed
// once on the host
//
// Step k runs at t = floor(k / denoiseSteps * timestepBuckets), so all that hangs on t
// alone is a table row per step: the timestep MLP and the modulation projections never
// reach the GPU. Each step's rows, in the order Net cuts them:
//   per block 1 + scale and shift of its first norm, then 1 + scale and shift of the
//   final norm (the norm multiplies by the row as it is); W2's timestep half applied
//   to the action sinusoid plus W2's bias; the first actionHorizon position rows.
/////////////////////////////////////////////////////////////////////////////////////////
inline std::vector<float> stepTable(const Net& net, const vai::Checkpoint& ckpt, const EmbodimentLinear& w2)
{
    const auto& modelCfg = net.modelCfg;
    const uint32_t S = net.runtimeCfg.denoiseSteps;
    const uint32_t D = modelCfg.actionTrf.embedDim;
    const uint32_t L = modelCfg.actionTrf.nBlocks;
    const uint32_t C = modelCfg.condRows();
    const uint32_t R = modelCfg.stepRows();
    VAI_ASSERT(w2.inDim == 2 * D && w2.outDim == D);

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

    std::vector<double> t(S);
    for (uint32_t s = 0; s < S; ++s)
        t[s] = double(uint32_t(double(s) / S * modelCfg.timestepBuckets));

    const std::string root = "action_head.model.";
    std::vector<std::vector<float>> cond(S);
    for (uint32_t s = 0; s < S; ++s)
        cond[s] = timestepEmbedding(t[s], 256);
    cond = linear(root + "timestep_encoder.timestep_embedder.linear_1", cond);
    silu(cond);
    cond = linear(root + "timestep_encoder.timestep_embedder.linear_2", cond);
    silu(cond);   // every modulation reads silu(temb)

    std::vector<float> table(size_t(S) * R * D);
    auto row = [&](uint32_t s, uint32_t r) { return table.data() + (size_t(s) * R + r) * D; };

    // A modulation projection gives [first; second]; scaleFirst says which half scales.
    auto putNorm = [&](const std::string& prefix, uint32_t r, bool scaleFirst) {
        const auto mod = linear(prefix, cond);
        for (uint32_t s = 0; s < S; ++s)
        {
            const float* scale = mod[s].data() + (scaleFirst ? 0 : D);
            const float* shift = mod[s].data() + (scaleFirst ? D : 0);
            for (uint32_t j = 0; j < D; ++j)
            {
                row(s, r)[j] = 1.0f + scale[j];
                row(s, r + 1)[j] = shift[j];
            }
        }
    };

    for (uint32_t i = 0; i < L; ++i)
        putNorm(root + "transformer_blocks." + std::to_string(i) + ".norm1.linear", 2 * i, true);
    putNorm(root + "proj_out_1", 2 * L, false);

    for (uint32_t s = 0; s < S; ++s)
    {
        const std::vector<float> tau = actionTimeEmbedding(t[s], D);
        for (uint32_t o = 0; o < D; ++o)
        {
            const float* w = w2.weight.data() + size_t(o) * w2.inDim + D;
            float acc = w2.bias[o];
            for (uint32_t i = 0; i < D; ++i)
                acc += w[i] * tau[i];
            row(s, C)[o] = acc;
        }
    }

    vai::Tensor posTen(ckpt["action_head.position_embedding.weight"], vai::Dtype::Fp32);
    const float* pos = static_cast<const float*>(posTen.hostData());
    VAI_ASSERT(posTen.shape()[0] >= modelCfg.actionHorizon && posTen.shape()[1] == D);
    for (uint32_t s = 0; s < S; ++s)
        std::copy(pos, pos + size_t(modelCfg.actionHorizon) * D, row(s, C + 1));

    return table;
}


/////////////////////////////////////////////////////////////////////////////////////////
// Weight loading - maps HuggingFace safetensors key names to model members
/////////////////////////////////////////////////////////////////////////////////////////
inline void loadWeights(Net& net, const vai::Checkpoint& ckpt)
{
    // Weights load at the net's wDefaultDtype, norm coefficients and the step table at Fp32.
    const vai::Dtype wDt = net.config().wDefaultDtype;
    const vai::Dtype normDt = vai::Dtype::Fp32;
    const auto& modelCfg = net.modelCfg;
    const uint32_t embodiment = net.runtimeCfg.embodiment;
    VAI_ASSERT(embodiment < modelCfg.numEmbodiments);

    auto loadLin = [&](auto& lin, const std::string& prefix) {
        lin["weight"] = vai::Tensor(ckpt[prefix + ".weight"], wDt);
        lin["bias"] = vai::Tensor(ckpt[prefix + ".bias"], wDt);
    };
    // Qwen3's projections carry no bias: the "bias" slot stays empty.
    auto loadLinNoBias = [&](auto& lin, const std::string& prefix) {
        lin["weight"] = vai::Tensor(ckpt[prefix + ".weight"], wDt);
    };
    auto loadLayerNorm = [&](auto& ln, const std::string& prefix) {
        ln["scale"] = vai::Tensor(ckpt[prefix + ".weight"], normDt);
        ln["shift"] = vai::Tensor(ckpt[prefix + ".bias"], normDt);
    };
    auto loadRMSNorm = [&](auto& rn, const std::string& wKey) { rn["scale"] = vai::Tensor(ckpt[wKey], normDt); };
    auto loadEmbodimentLin = [&](auto& lin, const EmbodimentLinear& src) {
        lin["weight"] = vai::Tensor({ src.outDim, src.inDim }, wDt).setFloats(std::vector<float>(src.weight));
        lin["bias"] = vai::Tensor({ src.outDim }, wDt).setFloats(std::vector<float>(src.bias));
    };

    // Vision tower
    {
        const VisionConfig& cfg = modelCfg.vision;
        auto& vision = net.visionEncoder;
        const std::string root = "backbone.model.model.visual.";

        const uint32_t D = cfg.trf.embedDim;
        const uint32_t C = cfg.trf.imageChannels;
        const uint32_t PP = cfg.trf.patchSize * cfg.trf.patchSize;

        // The patch projection is a Conv3d over two frames, [D, C, 2, P, P]. An image
        // is its own frame twice, so the two temporal taps sum to one [D, C * P * P]
        // kernel, whose rows carry the (c, kh, kw) order a patch row does.
        {
            const vai::Tensor proj(ckpt[root + "patch_embed.proj.weight"], vai::Dtype::Fp32);
            const float* w = static_cast<const float*>(proj.hostData());

            std::vector<float> kernel(size_t(D) * C * PP);
            for (uint32_t o = 0; o < D; ++o)
                for (uint32_t c = 0; c < C; ++c)
                    for (uint32_t k = 0; k < PP; ++k)
                    {
                        const size_t frame0 = ((size_t(o) * C + c) * 2) * PP + k;
                        kernel[(size_t(o) * C + c) * PP + k] = w[frame0] + w[frame0 + PP];
                    }
            vision.patchEmbed.project["weight"] = vai::Tensor({ D, C * PP }, wDt).setFloats(std::move(kernel));
        }

        // The learned position table stays a side x side grid; posEmbed resamples it
        // to each image's patch grid.
        vision.patchEmbed.project["bias"] = vai::Tensor(ckpt[root + "patch_embed.proj.bias"], wDt);
        vision.posEmbed["table"] = vai::Tensor(ckpt[root + "pos_embed.weight"], wDt);

        for (uint32_t i = 0; i < cfg.trf.nBlocks; ++i)
        {
            const std::string prefix = root + "blocks." + std::to_string(i) + ".";
            auto& block = vision.encoder.blocks[i];

            loadLayerNorm(block.norm1, prefix + "norm1");
            loadLayerNorm(block.norm2, prefix + "norm2");

            loadLin(block.mhAttn.projQKV, prefix + "attn.qkv");
            loadLin(block.mhAttn.projOut, prefix + "attn.proj");

            loadLin(block.ffn.fc1, prefix + "mlp.linear_fc1");
            loadLin(block.ffn.fc2, prefix + "mlp.linear_fc2");
        }

        // The checkpoint keeps the ViT's closing norm in its merger (our connector): each
        // patch normalized before the regroup. A DeepStack connector normalizes the regrouped row.
        loadLayerNorm(vision.encoder.finalNorm, root + "merger.norm");
        loadLin(vision.connector.projector.fc1, root + "merger.linear_fc1");
        loadLin(vision.connector.projector.fc2, root + "merger.linear_fc2");

        for (size_t j = 0; j < vision.deepConnectors.size(); ++j)
        {
            const std::string prefix = root + "deepstack_merger_list." + std::to_string(j) + ".";
            auto& connector = vision.deepConnectors[j];

            if (connector.tokenNorm)
                loadLayerNorm(*connector.tokenNorm, prefix + "norm");
            loadLin(connector.projector.fc1, prefix + "linear_fc1");
            loadLin(connector.projector.fc2, prefix + "linear_fc2");
        }
    }

    // Language tower, cut to its first languageTrf.nBlocks blocks. The checkpoint keeps
    // lm_head, which the policy never reads.
    {
        const std::string root = "backbone.model.model.language_model.";
        net.embedding["weight"] = vai::Tensor(ckpt[root + "embed_tokens.weight"], wDt);

        for (uint32_t i = 0; i < modelCfg.languageTrf.nBlocks; ++i)
        {
            const std::string prefix = root + "layers." + std::to_string(i) + ".";
            auto& block = net.languageEncoder.blocks[i];

            loadRMSNorm(block.norm1, prefix + "input_layernorm.weight");
            loadRMSNorm(block.norm2, prefix + "post_attention_layernorm.weight");

            loadLinNoBias(block.mhAttn.projQ, prefix + "self_attn.q_proj");
            loadLinNoBias(block.mhAttn.projK, prefix + "self_attn.k_proj");
            loadLinNoBias(block.mhAttn.projV, prefix + "self_attn.v_proj");
            loadLinNoBias(block.mhAttn.projOut, prefix + "self_attn.o_proj");

            if (block.mhAttn.normQ)
                loadRMSNorm(*block.mhAttn.normQ, prefix + "self_attn.q_norm.weight");
            if (block.mhAttn.normK)
                loadRMSNorm(*block.mhAttn.normK, prefix + "self_attn.k_norm.weight");

            // FFN projections (SwiGLU). gate and value are one projection here, so
            // their rows are stacked — gate first, the half GatedMul activates.
            block.ffn.gateValue["weight"] =
                vai::concat({ ckpt[prefix + "mlp.gate_proj.weight"], ckpt[prefix + "mlp.up_proj.weight"] }, wDt);
            loadLinNoBias(block.ffn.out, prefix + "mlp.down_proj");
        }

        loadRMSNorm(net.languageEncoder.finalNorm, root + "norm.weight");
    }

    // The action head's pass over the backbone tokens
    {
        const std::string root = "action_head.vl_self_attention.transformer_blocks.";
        loadLayerNorm(net.vlSelfAttention.norm, "action_head.vlln");

        for (uint32_t i = 0; i < modelCfg.vlTrf.nBlocks; ++i)
        {
            const std::string prefix = root + std::to_string(i) + ".";
            auto& block = net.vlSelfAttention.blocks[i];

            loadLayerNorm(block.norm1, prefix + "norm1");
            loadLayerNorm(block.norm2, prefix + "norm3");

            loadLin(block.mhAttn.projQ, prefix + "attn1.to_q");
            loadLin(block.mhAttn.projK, prefix + "attn1.to_k");
            loadLin(block.mhAttn.projV, prefix + "attn1.to_v");
            loadLin(block.mhAttn.projOut, prefix + "attn1.to_out.0");

            loadLin(block.ffn.fc1, prefix + "ff.net.0.proj");
            loadLin(block.ffn.fc2, prefix + "ff.net.2");
        }
    }

    // DiT. A cross-attention block's keys and values project in the prefill (crossKv);
    // its norm3 has no affine, so the scale is ones and the shift stays empty.
    {
        const std::string root = "action_head.model.transformer_blocks.";
        const uint32_t D = modelCfg.actionTrf.embedDim;

        for (uint32_t i = 0; i < modelCfg.actionTrf.nBlocks; ++i)
        {
            const std::string prefix = root + std::to_string(i) + ".";
            auto& block = net.actionDiT.blocks[i];

            if (block.crossAttn)
            {
                auto& kv = net.crossKv[i / 2];
                loadLin(kv.projK, prefix + "attn1.to_k");
                loadLin(kv.projV, prefix + "attn1.to_v");
                loadLin(block.crossAttn->projQ, prefix + "attn1.to_q");
                loadLin(block.crossAttn->projOut, prefix + "attn1.to_out.0");
            }
            else if (block.selfAttn)
            {
                auto& self = *block.selfAttn;
                loadLin(self.projQ, prefix + "attn1.to_q");
                loadLin(self.projK, prefix + "attn1.to_k");
                loadLin(self.projV, prefix + "attn1.to_v");
                loadLin(self.projOut, prefix + "attn1.to_out.0");
            }

            block.norm3["scale"] = vai::Tensor({ D }, normDt).setFloats(std::vector<float>(D, 1.0f));

            loadLin(block.ffn.fc1, prefix + "ff.net.0.proj");
            loadLin(block.ffn.fc2, prefix + "ff.net.2");
        }

        loadLin(net.actionDiT.projOut, "action_head.model.proj_out_2");
    }

    // The embodiment's encoders and decoder. W2 reads [W1 out ; tau]: its action half
    // loads, its timestep half goes into the step table with its bias.
    loadEmbodimentLin(net.stateEncoder.fc1, embodimentLinear(ckpt, "action_head.state_encoder.layer1", embodiment));
    loadEmbodimentLin(net.stateEncoder.fc2, embodimentLinear(ckpt, "action_head.state_encoder.layer2", embodiment));

    loadEmbodimentLin(net.actionEncoder.w1, embodimentLinear(ckpt, "action_head.action_encoder.W1", embodiment));
    const EmbodimentLinear w2 = embodimentLinear(ckpt, "action_head.action_encoder.W2", embodiment);
    {
        const uint32_t D = w2.outDim;
        std::vector<float> actionHalf(size_t(D) * D);
        for (uint32_t o = 0; o < D; ++o)
            std::copy_n(w2.weight.data() + size_t(o) * w2.inDim, D, actionHalf.data() + size_t(o) * D);
        net.actionEncoder.w2["weight"] = vai::Tensor({ D, D }, wDt).setFloats(std::move(actionHalf));
    }
    loadEmbodimentLin(net.actionEncoder.w3, embodimentLinear(ckpt, "action_head.action_encoder.W3", embodiment));

    loadEmbodimentLin(net.actionDecoder, embodimentLinear(ckpt, "action_head.action_decoder.layer1", embodiment));
    loadEmbodimentLin(net.velocityHead, embodimentLinear(ckpt, "action_head.action_decoder.layer2", embodiment));

    net.stepTable["table"] =
        vai::Tensor({ net.runtimeCfg.denoiseSteps, modelCfg.stepRows(), modelCfg.actionTrf.embedDim }, vai::Dtype::Fp32)
            .setFloats(stepTable(net, ckpt, w2));
}

}   // namespace model::experimental::gr00t17::nvidia


// loadWeights<"nvidia">(net) — composes the path in Checkpoint and loads it.
template <>
inline void loadWeights<"nvidia", model::experimental::gr00t17::Net>(model::experimental::gr00t17::Net& net)
{
    std::string dir = std::string(VAI_DATA_DIR "/ckpts/gr00t17/nvidia/") + net.modelCfg.variant;
    model::experimental::gr00t17::nvidia::loadWeights(net, vai::Checkpoint(dir));
}

#endif   // EXPERIMENTAL_GR00T17_NVIDIA_WEIGHTS_H
