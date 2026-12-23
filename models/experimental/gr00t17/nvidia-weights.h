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
#include <variant>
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
    // Only this embodiment's slice leaves the file.
    VAI_ASSERT(ckpt[prefix + ".W"].getShape()[0] == numEmbodiments);
    const vai::Tensor wTen = vai::slice(ckpt[prefix + ".W"], embodiment, embodiment + 1, vai::Dtype::Fp32);
    const vai::Tensor bTen = vai::slice(ckpt[prefix + ".b"], embodiment, embodiment + 1, vai::Dtype::Fp32);
    const auto& shape = wTen.shape();
    VAI_ASSERT(shape.size() == 3);

    EmbodimentLinear lin{ .inDim = shape[1], .outDim = shape[2] };
    const float* w = static_cast<const float*>(wTen.hostData());
    const float* b = static_cast<const float*>(bTen.hostData());

    lin.weight.resize(size_t(lin.outDim) * lin.inDim);
    for (uint32_t i = 0; i < lin.inDim; ++i)
        for (uint32_t o = 0; o < lin.outDim; ++o)
            lin.weight[size_t(o) * lin.inDim + i] = w[size_t(i) * lin.outDim + o];
    lin.bias.assign(b, b + lin.outDim);
    return lin;
}


/////////////////////////////////////////////////////////////////////////////////////////
// Step table - every denoise step's DiT condition and action encoder time bias,
// computed once on the host
//
// Step k runs at t = floor(k / denoiseSteps * timestepBuckets), so all that hangs on t
// alone is a table row per step: the timestep MLP and the modulation projections never
// reach the GPU. Each step's rows, in the order Net cuts them:
//   per block 1 + scale and shift of its first norm, then 1 + scale and shift of the
//   final norm (the norm multiplies by the row as it is); W2's timestep half applied
//   to the action sinusoid plus w12Bias (W2a b1 + b2), the action encoder fc1's whole bias.
/////////////////////////////////////////////////////////////////////////////////////////
inline std::vector<float> stepTable(
    const Net& net, const vai::Checkpoint& ckpt, const EmbodimentLinear& w2, const std::vector<float>& w12Bias)
{
    constexpr uint32_t timestepBuckets = 1000;   // config.json num_timestep_buckets

    const auto& modelCfg = net.modelCfg;
    const uint32_t S = net.runtimeCfg.denoiseSteps;
    const uint32_t D = modelCfg.action.embedDim;
    const uint32_t L = modelCfg.action.nBlocks;
    const uint32_t C = modelCfg.condRows();
    const uint32_t R = net.stepRows();
    VAI_ASSERT(w2.inDim == 2 * D && w2.outDim == D);

    // out[s] = W x[s] + b for every step, W [outDim, inDim] as the checkpoint stores it.
    auto linear = [&](const std::string& prefix, const std::vector<std::vector<float>>& x) {
        vai::Tensor wTen(ckpt[prefix + ".weight"], vai::Dtype::Fp32);
        vai::Tensor bTen(ckpt[prefix + ".bias"], vai::Dtype::Fp32);
        const float* w = static_cast<const float*>(wTen.hostData());
        const float* b = static_cast<const float*>(bTen.hostData());
        const uint32_t outDim = wTen.shape()[0];
        const uint32_t inDim = wTen.shape()[1];

        // The steps run innermost, one lane each, so the loop vectorizes while every
        // output still sums over i in order: x is laid out [inDim][steps] for it.
        const size_t steps = x.size();
        std::vector<float> xT(size_t(inDim) * steps);
        for (size_t s = 0; s < steps; ++s)
            for (uint32_t i = 0; i < inDim; ++i)
                xT[i * steps + s] = x[s][i];

        std::vector<std::vector<float>> out(steps, std::vector<float>(outDim));
        std::vector<float> acc(steps);
        for (uint32_t j = 0; j < outDim; ++j)
        {
            const float* row = w + size_t(j) * inDim;
            acc.assign(steps, 0.0f);
            for (uint32_t i = 0; i < inDim; ++i)
            {
                const float wi = row[i];
                const float* xi = xT.data() + i * steps;
                for (size_t s = 0; s < steps; ++s)
                    acc[s] += wi * xi[s];
            }
            for (size_t s = 0; s < steps; ++s)
                out[s][j] = acc[s] + b[j];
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
        t[s] = double(uint32_t(double(s) / S * timestepBuckets));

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
            float acc = w12Bias[o];
            for (uint32_t i = 0; i < D; ++i)
                acc += w[i] * tau[i];
            row(s, C)[o] = acc;
        }
    }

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
    const uint32_t embodiment = modelCfg.embodiment.id;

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
    // The action head's to_q, to_k and to_v as one projection, their rows stacked in that order.
    auto loadQkv = [&](auto& lin, const std::string& prefix) {
        lin["weight"] = vai::concat(
            { ckpt[prefix + "to_q.weight"], ckpt[prefix + "to_k.weight"], ckpt[prefix + "to_v.weight"] }, wDt);
        lin["bias"] =
            vai::concat({ ckpt[prefix + "to_q.bias"], ckpt[prefix + "to_k.bias"], ckpt[prefix + "to_v.bias"] }, wDt);
    };
    auto loadEmbodimentLin = [&](auto& lin, const EmbodimentLinear& src) {
        lin["weight"] = vai::Tensor({ src.outDim, src.inDim }, wDt).setFloats(src.weight);
        lin["bias"] = vai::Tensor({ src.outDim }, wDt).setFloats(src.bias);
    };

    // Vision tower
    {
        const vai::TransformerConfig& cfg = modelCfg.vision;
        auto& vision = net.visionEncoder;
        const std::string root = "backbone.model.model.visual.";

        const uint32_t D = cfg.embedDim;
        const uint32_t PP = modelCfg.patchSize * modelCfg.patchSize;
        const uint32_t C = vision.patchEmbed.K / PP;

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

        for (uint32_t i = 0; i < cfg.nBlocks; ++i)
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
        if (auto& norm = vision.encoder.finalNorm)
            loadLayerNorm(*norm, root + "merger.norm");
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

    // Language tower, cut to its first language.nBlocks blocks. The checkpoint keeps
    // lm_head, which the policy never reads.
    {
        const std::string root = "backbone.model.model.language_model.";
        net.embedding["weight"] = vai::Tensor(ckpt[root + "embed_tokens.weight"], wDt);

        for (uint32_t i = 0; i < modelCfg.language.nBlocks; ++i)
        {
            const std::string prefix = root + "layers." + std::to_string(i) + ".";
            auto& block = net.languageEncoder.blocks[i];

            loadRMSNorm(block.norm1, prefix + "input_layernorm.weight");
            loadRMSNorm(block.norm2, prefix + "post_attention_layernorm.weight");

            // Q, K and V are one projection here, their rows stacked in that order.
            block.mhAttn.projQKV["weight"] = vai::concat(
                { ckpt[prefix + "self_attn.q_proj.weight"],
                  ckpt[prefix + "self_attn.k_proj.weight"],
                  ckpt[prefix + "self_attn.v_proj.weight"] },
                wDt);
            loadLinNoBias(block.mhAttn.projOut, prefix + "self_attn.o_proj");

            // One QK norm over Q's heads then K's, a scale row for each head: q_norm's
            // Hq times, then k_norm's Hkv times.
            if (block.mhAttn.normQK)
            {
                std::vector<vai::SafetensorRef> scales(block.mhAttn.Hq, ckpt[prefix + "self_attn.q_norm.weight"]);
                scales.insert(scales.end(), block.mhAttn.Hkv, ckpt[prefix + "self_attn.k_norm.weight"]);
                (*block.mhAttn.normQK)["scale"] =
                    vai::concat(scales, normDt).reshape({ block.mhAttn.Hq + block.mhAttn.Hkv, block.mhAttn.Dh });
            }

            // FFN projections (SwiGLU). gate and value are one projection here, so
            // their rows are stacked — gate first, the half GatedMul activates.
            block.ffn.gateValue["weight"] =
                vai::concat({ ckpt[prefix + "mlp.gate_proj.weight"], ckpt[prefix + "mlp.up_proj.weight"] }, wDt);
            loadLinNoBias(block.ffn.out, prefix + "mlp.down_proj");
        }
    }

    // The action head's pass over the backbone tokens
    {
        const std::string root = "action_head.vl_self_attention.transformer_blocks.";
        loadLayerNorm(net.vlln, "action_head.vlln");

        for (uint32_t i = 0; i < modelCfg.context.nBlocks; ++i)
        {
            const std::string prefix = root + std::to_string(i) + ".";
            auto& block = net.vlSelfAttention.blocks[i];

            loadLayerNorm(block.norm1, prefix + "norm1");
            loadLayerNorm(block.norm2, prefix + "norm3");

            loadQkv(block.mhAttn.projQKV, prefix + "attn1.");
            loadLin(block.mhAttn.projOut, prefix + "attn1.to_out.0");

            loadLin(block.ffn.fc1, prefix + "ff.net.0.proj");
            loadLin(block.ffn.fc2, prefix + "ff.net.2");
        }
    }

    // DiT. The cross-attention blocks' keys and values project in the prefill, one
    // KvProjection per context, its weight [K0 V0 K1 V1 ...] over the blocks reading it
    // in block order. norm3 has no affine, so the scale is ones and the shift stays empty.
    {
        const std::string root = "action_head.model.transformer_blocks.";
        const uint32_t D = modelCfg.action.embedDim;
        struct KvRefs
        {
            std::vector<vai::SafetensorRef> weight, bias;
        } text, images;

        for (uint32_t i = 0; i < modelCfg.action.nBlocks; ++i)
        {
            const std::string prefix = root + std::to_string(i) + ".";
            auto& block = net.actionDiT.blocks[i];

            if (auto* cross = std::get_if<group::CrossAttention>(&block.attn))
            {
                KvRefs& refs = i % 4 == 2 ? images : text;   // DiT block 4k reads the text, 4k + 2 the images
                for (const char* proj : { "attn1.to_k", "attn1.to_v" })
                {
                    refs.weight.push_back(ckpt[prefix + proj + ".weight"]);
                    refs.bias.push_back(ckpt[prefix + proj + ".bias"]);
                }
                loadLin(cross->projQ, prefix + "attn1.to_q");
                loadLin(cross->projOut, prefix + "attn1.to_out.0");
            }
            else if (auto* self = std::get_if<group::ActionDiTBlock::SelfAttention>(&block.attn))
            {
                loadQkv(self->projQKV, prefix + "attn1.");
                loadLin(self->projOut, prefix + "attn1.to_out.0");
            }

            block.norm3["scale"] = vai::Tensor({ D }, normDt).setFloats(std::vector<float>(D, 1.0f));

            loadLin(block.ffn.fc1, prefix + "ff.net.0.proj");
            loadLin(block.ffn.fc2, prefix + "ff.net.2");
        }

        net.textKv.proj["weight"] = vai::concat(text.weight, wDt);
        net.textKv.proj["bias"] = vai::concat(text.bias, wDt);
        net.imageKv.proj["weight"] = vai::concat(images.weight, wDt);
        net.imageKv.proj["bias"] = vai::concat(images.bias, wDt);
    }

    // The embodiment's encoders and decoder. W2 reads [W1 out ; tau]: its action half
    // folds into W1, its timestep half and the biases go into the step table.
    loadEmbodimentLin(net.stateEncoder.fc1, embodimentLinear(ckpt, "action_head.state_encoder.layer1", embodiment));
    loadEmbodimentLin(net.stateEncoder.fc2, embodimentLinear(ckpt, "action_head.state_encoder.layer2", embodiment));

    const EmbodimentLinear w2 = embodimentLinear(ckpt, "action_head.action_encoder.W2", embodiment);
    std::vector<float> w12Bias(w2.outDim);
    {
        // No activation between them: W2a (W1 x + b1) + b2 = (W2a W1) x + (W2a b1 + b2),
        // W2a W2's action half. Each output sums over W1's rows in order; the inner loop
        // runs along a W1 row, so it vectorizes. The constant W2a b1 + b2 waits for the
        // step table, whose row is fc1's bias.
        const EmbodimentLinear w1 = embodimentLinear(ckpt, "action_head.action_encoder.W1", embodiment);
        const uint32_t D = w2.outDim;
        const uint32_t A = w1.inDim;
        VAI_ASSERT(w1.outDim == D && w2.inDim == 2 * D);
        std::vector<float> weight(size_t(D) * A);
        for (uint32_t o = 0; o < D; ++o)
        {
            const float* w2Row = w2.weight.data() + size_t(o) * w2.inDim;
            float* out = weight.data() + size_t(o) * A;
            float b = w2.bias[o];
            for (uint32_t m = 0; m < D; ++m)
            {
                const float wm = w2Row[m];
                const float* w1Row = w1.weight.data() + size_t(m) * A;
                for (uint32_t j = 0; j < A; ++j)
                    out[j] += wm * w1Row[j];
                b += wm * w1.bias[m];
            }
            w12Bias[o] = b;
        }
        net.actionEncoder.fc1["weight"] = vai::Tensor({ D, A }, wDt).setFloats(std::move(weight));
    }
    {
        // The position rows don't change with the step: W3's bias joins each row a chunk
        // reads, so fc2 adds both as one [actionChunk, D] bias.
        const EmbodimentLinear w3 = embodimentLinear(ckpt, "action_head.action_encoder.W3", embodiment);
        const uint32_t D = w3.outDim;
        const vai::Tensor posTen =
            vai::slice(ckpt["action_head.position_embedding.weight"], 0, net.actionChunk, vai::Dtype::Fp32);
        VAI_ASSERT(posTen.shape()[1] == D);
        const float* pos = static_cast<const float*>(posTen.hostData());
        std::vector<float> bias(size_t(net.actionChunk) * D);
        for (size_t i = 0; i < bias.size(); ++i)
            bias[i] = pos[i] + w3.bias[i % D];
        net.actionEncoder.fc2["weight"] = vai::Tensor({ D, w3.inDim }, wDt).setFloats(w3.weight);
        net.actionEncoder.fc2["bias"] = vai::Tensor({ net.actionChunk, D }, wDt).setFloats(std::move(bias));
    }

    {
        // The DiT's proj_out_2 meets no activation before the decoder's first layer:
        // L1 (P y + p) + l1 = (L1 P) y + (L1 p + l1). Each output sums over P's rows in
        // order; the inner loop runs along a P row, so it vectorizes.
        const EmbodimentLinear layer1 = embodimentLinear(ckpt, "action_head.action_decoder.layer1", embodiment);
        const vai::Tensor projW(ckpt["action_head.model.proj_out_2.weight"], vai::Dtype::Fp32);
        const vai::Tensor projB(ckpt["action_head.model.proj_out_2.bias"], vai::Dtype::Fp32);
        const float* P = static_cast<const float*>(projW.hostData());
        const float* p = static_cast<const float*>(projB.hostData());
        const uint32_t H = layer1.outDim;
        const uint32_t K = projW.shape()[1];
        VAI_ASSERT(projW.shape()[0] == layer1.inDim);
        std::vector<float> weight(size_t(H) * K);
        std::vector<float> bias(H);
        for (uint32_t o = 0; o < H; ++o)
        {
            const float* l1Row = layer1.weight.data() + size_t(o) * layer1.inDim;
            float* out = weight.data() + size_t(o) * K;
            float b = layer1.bias[o];
            for (uint32_t m = 0; m < layer1.inDim; ++m)
            {
                const float lm = l1Row[m];
                const float* pRow = P + size_t(m) * K;
                for (uint32_t j = 0; j < K; ++j)
                    out[j] += lm * pRow[j];
                b += lm * p[m];
            }
            bias[o] = b;
        }
        net.actionDecoder.fc1["weight"] = vai::Tensor({ H, K }, wDt).setFloats(std::move(weight));
        net.actionDecoder.fc1["bias"] = vai::Tensor({ H }, wDt).setFloats(std::move(bias));
    }
    loadEmbodimentLin(net.actionDecoder.fc2, embodimentLinear(ckpt, "action_head.action_decoder.layer2", embodiment));
    const uint32_t A = modelCfg.actionDim;
    net.actionDecoder.fc2["scale"] =
        vai::Tensor({ A }, vai::Dtype::Fp32).setFloats(std::vector<float>(A, 1.0f / net.runtimeCfg.denoiseSteps));

    net.stepTable["table"] =
        vai::Tensor({ net.runtimeCfg.denoiseSteps, net.stepRows(), modelCfg.action.embedDim }, vai::Dtype::Fp32)
            .setFloats(stepTable(net, ckpt, w2, w12Bias));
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
