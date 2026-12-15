#include "python/bindings/models/models.h"
#include "python/bindings/models/lm.h"
#include "python/bindings/models/config-base.h"
#include "models/production/paligemma/net.h"
#include "models/production/paligemma/profile.h"
#include "models/production/paligemma/google-weights.h"
#include <cstdint>
#include <string>
#include <utility>
#include <vector>


namespace pyvai {

namespace paligemma = ::model::production::paligemma;   // the bindings' short name for it

namespace {

const Presets<paligemma::ModelConfig>& paligemmaPresets()
{
    static const Presets<paligemma::ModelConfig> presets = {
        { "3B-224", &paligemma::ModelConfig::_3B_224 },
        { "3B-448", &paligemma::ModelConfig::_3B_448 },
    };
    return presets;
}

}   // namespace


void bindPaliGemma(nb::module_& m)
{
    auto cfgCls = nb::class_<paligemma::ModelConfig>(
        m,
        "PaliGemmaConfig",
        "A PaliGemma checkpoint (models/production/paligemma/net.h): SigLIP So400m/14 at the "
        "variant's resolution and the Gemma 2B decoder, built by preset(variant).");
    bindPresets(cfgCls, "PaliGemmaConfig", paligemmaPresets());
    cfgCls
        .def_rw("image_size",
                &paligemma::ModelConfig::imageSize,
                "The square image's side, the variant's: the position table holds one row per patch.")
        .def_rw("patch_size", &paligemma::ModelConfig::patchSize, "The SigLIP patch side.")
        .def_rw("vision_trf", &paligemma::ModelConfig::vision, "The SigLIP tower (TransformerConfig).")
        .def_rw("language_trf", &paligemma::ModelConfig::language, "The Gemma decoder (TransformerConfig).")
        .def_rw(
            "vocab_size", &paligemma::ModelConfig::vocabSize, "257152 rows: 256000 text, 1024 <loc*> and 128 <seg*>.")
        .def_rw("max_trained_context",
                &paligemma::ModelConfig::maxTrainedContext,
                "The trained context, which caps the KV cache.");

    auto cls =
        nb::class_<paligemma::Net, vai::NeuralNet>(m, "PaliGemmaModel")
            .def(
                "__init__",
                [](paligemma::Net* self,
                   const paligemma::ModelConfig& config,
                   vai::Dtype w_default_dtype,
                   vai::Dtype o_default_dtype,
                   std::optional<eva::Device>
                       device,
                   std::optional<uint32_t>
                       max_runtime_context,
                   vai::Dtype kv_cache_dtype) {
                    requireFloatDtype(kv_cache_dtype, "PaliGemmaModel: kv_cache_dtype");
                    if (config.patchSize == 0 || config.imageSize < config.patchSize)
                        configError("PaliGemmaModel", "config.image_size must hold at least one patch_size patch");
                    checkTransformerConfig(config.vision, "PaliGemmaModel", "config.vision_trf");
                    checkLanguageConfig(config, "PaliGemmaModel");
                    const uint32_t context =
                        runtimeContext<paligemma::RuntimeConfig>(max_runtime_context, "PaliGemmaModel");
                    const vai::NeuralNetConfig cfg = netConfig(w_default_dtype, o_default_dtype, device);
                    new (self) paligemma::Net(
                        cfg,
                        config,
                        {
                            .kvCacheDtype = kv_cache_dtype,
                            .maxRuntimeContext = context,
                        });
                },
                nb::arg("config") = paligemma::ModelConfig::_3B_224(),
                nb::arg("w_default_dtype") = vai::Dtype::Fp16,
                nb::arg("o_default_dtype") = vai::Dtype::Fp32,
                nb::arg("device") = nb::none(),
                nb::arg("max_runtime_context") = nb::none(),
                nb::arg("kv_cache_dtype") = vai::Dtype::Fp16,
                "Build a PaliGemma model (default config: PaliGemmaConfig.preset('3B-224')). "
                "`max_runtime_context` bounds the KV cache, clamped to the checkpoint's "
                "max_trained_context (None: all 8K of it); an image costs num_patches of it.");
    bindWeightsAndProfile<paligemma::Net>(
        cls,
        "PaliGemmaModel",
        paligemma::google::loadWeights,
        "Load the upstream HuggingFace PaliGemma checkpoint (google/paligemma-3b-mix-224 "
        "or -448) from its folder (data/paligemma/ckpts/<variant>): every *.safetensors "
        "shard in it is read.");

    cls.def(
        "prefill",
        [](nb::handle_t<paligemma::Net> self,
           nb::handle_t<vai::Tensor>
               image,
           nb::handle_t<vai::Tensor>
               prompt_token_ids) -> nb::object {
            auto& model = nb::cast<paligemma::Net&>(self);
            const char* who = "PaliGemmaModel.prefill";
            PrefillArgs a = prefillArgs(self, prompt_token_ids, who);
            vai::Tensor img = stageInput(self, "inImage", image, who);
            const uint32_t S = model.modelCfg.imageSize;
            // clang-format off
            if (!img.isShapeOf(3u, S, S))
                throw nb::value_error(("PaliGemmaModel.prefill: image must be [3, "
                    + std::to_string(S) + ", " + std::to_string(S) + "]").c_str());
            // clang-format on
            {
                nb::gil_scoped_release rel;   // waits the previous forward
                model.prefill(img, a.tokens, a.token);
            }
            return a.out;
        },
        nb::arg("image"),
        nb::arg("prompt_token_ids"),
        "Open a sequence with a picture: `image` ([3, S, S] floats in [-1, 1]) goes "
        "into the KV cache as num_patches soft tokens ahead of the prompt ([T] uint32 "
        "ids, Tensor.from_u32). Returns the next token: a [1] Tensor to read with "
        "to_u32() and hand to decode(), the same one every time. Appends num_patches "
        "+ T tokens; nothing checks the budget.");
    bindDecodeLoop<paligemma::Net>(cls, "PaliGemmaModel");
    cls.def_prop_ro(
           "num_patches",
           [](paligemma::Net& self) { return self.modelCfg.numPatches(); },
           "Soft tokens one image adds to the context.")
        .def_prop_ro(
            "image_size",
            [](paligemma::Net& self) { return self.modelCfg.imageSize; },
            "Side of the square image prefill() takes.");

    // The graph is built in C++, out of sight of the Python input()/output().
    declareBoundaries(cls, {"inImage", "inTokenIds"}, {"nextTokenId"});
}

}   // namespace pyvai
