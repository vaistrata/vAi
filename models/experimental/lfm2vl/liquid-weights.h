/*=============================================================================
  Written by   zzennllee@gmail.com
  Checkpoint   Each size reads every *.safetensors file in
               data/ckpts/lfm2vl/liquid/<ModelConfig::variant>/ (the vision
               tower, the projector and the text backbone alike), taken from the
               matching repository on HuggingFace:
                 450M   LiquidAI/LFM2.5-VL-450M
                 1.6B   LiquidAI/LFM2.5-VL-1.6B
                 3B     LiquidAI/LFM2.5-VL-3B
               The repository's tokenizer.json goes to
               data/tokenizers/lfm2vl/<variant>/: it differs between sizes (the
               3B has its own 128k vocabulary).
               bf16 in the file; no conversion.
=============================================================================*/

#ifndef EXPERIMENTAL_LFM2VL_LIQUID_WEIGHTS_H
#define EXPERIMENTAL_LFM2VL_LIQUID_WEIGHTS_H

#include "net.h"
#include "vai/engine/weights.h"
#include <stdexcept>
#include <string>


namespace model::experimental::lfm2vl::liquid {

/////////////////////////////////////////////////////////////////////////////////////////
// Weight loading - maps HuggingFace safetensors keys to the net's slots
/////////////////////////////////////////////////////////////////////////////////////////
inline void loadWeights(Net& net, const vai::Checkpoint& ckpt)
{
    // Weights load at the net's wDefaultDtype, norm coefficients at Fp32.
    const vai::Dtype wDt = net.config().wDefaultDtype;
    const vai::Dtype normDt = vai::Dtype::Fp32;

    auto loadLin = [&](vai::node::Linear& lin, const std::string& prefix) {
        lin["weight"] = vai::Tensor(ckpt[prefix + ".weight"], wDt);
    };
    auto loadBiasedLin = [&](vai::node::Linear& lin, const std::string& prefix) {
        lin["weight"] = vai::Tensor(ckpt[prefix + ".weight"], wDt);
        lin["bias"] = vai::Tensor(ckpt[prefix + ".bias"], wDt);
    };
    auto loadLayerNorm = [&](auto& ln, const std::string& prefix) {
        ln["scale"] = vai::Tensor(ckpt[prefix + ".weight"], normDt);
        ln["shift"] = vai::Tensor(ckpt[prefix + ".bias"], normDt);
    };
    auto loadRmsNorm = [&](auto& rn, const std::string& key) { rn["scale"] = vai::Tensor(ckpt[key], normDt); };

    // SwiGLU: gate (w1, the half GatedMul activates) stacked over up (w3); down is w2.
    auto loadFfn = [&](vai::group::GatedFeedForward& ffn, const std::string& prefix) {
        ffn.gateValue["weight"] =
            vai::concat({ ckpt[prefix + "feed_forward.w1.weight"], ckpt[prefix + "feed_forward.w3.weight"] }, wDt);
        loadLin(ffn.out, prefix + "feed_forward.w2");
    };

    // Vision encoder: the tower (SigLIP2) and the connector
    {
        const vai::TransformerConfig& cfg = net.modelCfg.vision;
        const uint32_t side = net.modelCfg.posTableSide;
        const uint32_t embedDim = cfg.embedDim;
        const std::string root = "model.vision_tower.vision_model.";
        group::VisionEncoder& vision = net.visionEncoder;

        // [D, P*P*C], its columns in the (ph, pw, c) order the patch rows carry.
        loadBiasedLin(vision.patchEmbed, root + "embeddings.patch_embedding");

        // Kept on the host, where the net resizes it to each grid.
        vai::Tensor pos(ckpt[root + "embeddings.position_embedding.weight"], vai::Dtype::Fp32);   // [side^2, D]
        const float* table = static_cast<const float*>(pos.hostData());
        net.posTable.assign(table, table + size_t(side) * side * embedDim);

        for (uint32_t i = 0; i < cfg.nBlocks; ++i)
        {
            const std::string prefix = root + "encoder.layers." + std::to_string(i) + ".";
            auto& block = vision.encoder.blocks[i];

            loadLayerNorm(block.norm1, prefix + "layer_norm1");
            loadLayerNorm(block.norm2, prefix + "layer_norm2");

            for (const char* param : { "weight", "bias" })
                block.mhAttn.projQKV[param] = vai::concat(
                    { ckpt[prefix + "self_attn.q_proj." + param],
                      ckpt[prefix + "self_attn.k_proj." + param],
                      ckpt[prefix + "self_attn.v_proj." + param] },
                    wDt);
            loadBiasedLin(block.mhAttn.projOut, prefix + "self_attn.out_proj");

            loadBiasedLin(block.ffn.fc1, prefix + "mlp.fc1");
            loadBiasedLin(block.ffn.fc2, prefix + "mlp.fc2");
        }

        if (auto& norm = vision.encoder.finalNorm)
            loadLayerNorm(*norm, root + "post_layernorm");

        loadBiasedLin(vision.connector.linear1, "model.multi_modal_projector.linear_1");
        loadBiasedLin(vision.connector.linear2, "model.multi_modal_projector.linear_2");
    }

    // Text backbone (LFM2)
    const ModelConfig& modelCfg = net.modelCfg;
    const uint32_t embedDim = modelCfg.language.embedDim;
    const std::string root = "model.language_model.";

    net.embedding["weight"] = vai::Tensor(ckpt[root + "embed_tokens.weight"], wDt);

    uint32_t ai = 0, ci = 0;   // per-kind block cursors, in block order
    for (uint32_t i = 0; i < modelCfg.language.nBlocks; ++i)
    {
        const std::string prefix = root + "layers." + std::to_string(i) + ".";

        if (group::isGlobalBlock(modelCfg.attentionBlocks, i))
        {
            group::AttentionBlock& block = net.decoder.attnBlocks[ai++];
            loadRmsNorm(block.norm1, prefix + "operator_norm.weight");
            loadRmsNorm(block.norm2, prefix + "ffn_norm.weight");
            block.mhAttn.projQKV["weight"] = vai::concat(
                { ckpt[prefix + "self_attn.q_proj.weight"],
                  ckpt[prefix + "self_attn.k_proj.weight"],
                  ckpt[prefix + "self_attn.v_proj.weight"] },
                wDt);
            loadLin(block.mhAttn.projOut, prefix + "self_attn.out_proj");
            if (!block.mhAttn.normQK)
                throw std::runtime_error("LFM2 attention block " + std::to_string(i) + " has no Q / K norm");
            // One QK norm over Q's heads then K's, a scale row for each head.
            std::vector<vai::SafetensorRef> scales(block.mhAttn.Hq, ckpt[prefix + "self_attn.q_layernorm.weight"]);
            scales.insert(scales.end(), block.mhAttn.Hkv, ckpt[prefix + "self_attn.k_layernorm.weight"]);
            (*block.mhAttn.normQK)["scale"] =
                vai::concat(scales, normDt).reshape({ block.mhAttn.Hq + block.mhAttn.Hkv, block.mhAttn.Dh });
            loadFfn(block.ffn, prefix);
        }
        else
        {
            group::ShortConvBlock& block = net.decoder.convBlocks[ci++];
            loadRmsNorm(block.norm1, prefix + "operator_norm.weight");
            loadRmsNorm(block.norm2, prefix + "ffn_norm.weight");

            // in_proj [3D, D] stacks the B, C and x projections, in the column
            // order the conv kernel reads them.
            loadLin(block.mixer.inProj, prefix + "conv.in_proj");

            // conv weight [D, 1, L] -> [D, L]
            block.mixer.shortConv["weight"] =
                vai::Tensor(ckpt[prefix + "conv.conv.weight"], wDt).reshape({ embedDim, modelCfg.convLen });

            loadLin(block.mixer.outProj, prefix + "conv.out_proj");
            loadFfn(block.ffn, prefix);
        }
    }

    loadRmsNorm(net.decoder.finalNorm, root + "embedding_norm.weight");

    // LM head. LFM2 ties it to the token embedding, so the checkpoint carries no
    // lm_head tensor of its own.
    net.lmHead["weight"] = net.embedding["weight"];
}

}   // namespace model::experimental::lfm2vl::liquid


// loadWeights<"liquid">(net): data/ckpts/lfm2vl/liquid/<variant>/*.safetensors
template <>
inline void loadWeights<"liquid", model::experimental::lfm2vl::Net>(model::experimental::lfm2vl::Net& net)
{
    const std::string dir = std::string(VAI_DATA_DIR "/ckpts/lfm2vl/liquid/") + net.modelCfg.variant;
    model::experimental::lfm2vl::liquid::loadWeights(net, vai::Checkpoint(dir));
}

#endif   // EXPERIMENTAL_LFM2VL_LIQUID_WEIGHTS_H
