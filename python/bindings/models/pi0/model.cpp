#include "python/bindings/models/lm.h"
#include "python/bindings/models/models.h"
#include "python/bindings/convert.h"
#include "python/bindings/models/config-base.h"
#include "python/bindings/models/pi0/processing.h"
#include "python/bindings/models/pi0/profile-tags.h"
#include "models/production/pi0/net.h"
#include "models/production/pi0/lerobot-weights.h"
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>


namespace pyvai {

namespace {

const Presets<pi0::ModelConfig>& pi0Presets()
{
    static const Presets<pi0::ModelConfig> presets = {
        { "3B", &pi0::ModelConfig::get },
    };
    return presets;
}


// The chunk decode() denoises: the runtime's, or the model's when it is 0.
uint32_t actionChunk(const pi0::Net& model)
{
    return model.runtimeCfg.actionChunk ? model.runtimeCfg.actionChunk : model.modelCfg.actionChunk;
}


// What prefill() and the cache take on trust: the three shapes, the camera
// count, and room left in the cache for the state token and the chunk.
void checkPrefill(const pi0::Net& model, const vai::Tensor& images, const vai::Tensor& promptTokens,
                  const vai::Tensor& state)
{
    const auto& cfg = model.modelCfg;
    const auto& shape = images.shape();
    const uint32_t S = cfg.imageSize;
    const uint32_t numCameras = model.runtimeCfg.numCameras;
    // clang-format off
    if (shape.size() != 4 || shape[1] != 3 || shape[2] != S || shape[3] != S)
        throw nb::value_error(("Pi0Model.prefill: images must be [cameras, 3, "
            + std::to_string(S) + ", " + std::to_string(S) + "]").c_str());
    const uint32_t cameras = shape[0];
    if (cameras < 1 || cameras > numCameras)
        throw nb::value_error(("Pi0Model.prefill: images carries " + std::to_string(cameras)
            + " cameras; the KV cache holds 1 to " + std::to_string(numCameras) + " (num_cameras)").c_str());
    requireTokenIds(promptTokens, "Pi0Model.prefill");
    if (!state.isShapeOf(1u, cfg.actionDim))
        throw nb::value_error(("Pi0Model.prefill: state must be [1, "
            + std::to_string(cfg.actionDim) + "], zero-padded to action_dim").c_str());

    const uint32_t tokens = promptTokens.shape()[0];
    const uint64_t context = uint64_t(cameras) * cfg.numPatches() + tokens + 1 + actionChunk(model);
    if (context > model.maxRuntimeContext)
        throw nb::value_error(("Pi0Model.prefill: " + std::to_string(cameras) + " cameras and "
            + std::to_string(tokens) + " prompt tokens, with the state token and the chunk, are "
            + std::to_string(context) + " tokens; the KV cache holds "
            + std::to_string(model.maxRuntimeContext)).c_str());
    // clang-format on
}

}   // namespace


void bindPi0(nb::module_& m)
{
    auto cfgCls =
        nb::class_<pi0::ModelConfig>(m,
                                     "Pi0Config",
                                     "A pi0 checkpoint (models/production/pi0/net.h): the SigLIP tower, the Gemma 2B "
                                     "language stack and the Gemma 300M action stack, and the flow-matching "
                                     "head's shape. Built by preset(variant).");
    bindPresets(cfgCls, "Pi0Config", pi0Presets());
    cfgCls
        .def_rw("max_cameras",
                &pi0::ModelConfig::maxCameras,
                "Image slots the policy was trained with; a prefill may bring fewer.")
        .def_rw("max_prompt_tokens",
                &pi0::ModelConfig::maxPromptTokens,
                "Task-string tokens the KV cache is sized for (the trained length).")
        .def_rw("action_dim", &pi0::ModelConfig::actionDim, "Width of one action; the state is zero-padded to it too.")
        .def_rw("action_chunk", &pi0::ModelConfig::actionChunk, "Actions one chunk carries.")
        .def_rw("image_size",
                &pi0::ModelConfig::imageSize,
                "The square image's side: the position table holds one row per patch.")
        .def_rw("patch_size", &pi0::ModelConfig::patchSize, "The SigLIP patch side.")
        .def_rw("vision_trf", &pi0::ModelConfig::vision, "The SigLIP tower (TransformerConfig).")
        .def_rw("language_trf",
                &pi0::ModelConfig::language,
                "The Gemma 2B stack that reads the cameras and the prompt (TransformerConfig).")
        .def_rw("vocab_size", &pi0::ModelConfig::vocabSize)
        .def_rw(
            "action_trf",
            &pi0::ModelConfig::action,
            "The Gemma 300M action stack (TransformerConfig); n_blocks, head_dim "
            "and num_kv_heads must match language_trf's, whose KV cache it shares.");

    auto cls =
        nb::class_<pi0::Net, vai::NeuralNet>(m, "Pi0Model")
            .def(
                "__init__",
                [](pi0::Net* self,
                   const pi0::ModelConfig& config,
                   vai::Dtype w_default_dtype,
                   vai::Dtype o_default_dtype,
                   std::optional<eva::Device>
                       device,
                   std::optional<uint32_t>
                       num_cameras,
                   uint32_t action_chunk,
                   uint32_t denoise_steps,
                   vai::Dtype kv_cache_dtype) {
                    requireFloatDtype(kv_cache_dtype, "Pi0Model: kv_cache_dtype");
                    if (config.patchSize == 0 || config.imageSize < config.patchSize)
                        configError("Pi0Model", "config.image_size must hold at least one patch_size patch");
                    checkTransformerConfig(config.vision, "Pi0Model", "config.vision_trf");
                    checkLanguageConfig(config, "Pi0Model");
                    checkTransformerConfig(config.action, "Pi0Model", "config.action_trf");
                    // Paired blocks share one K/V cache, block for block.
                    const vai::TransformerConfig& lang = config.language;
                    const vai::TransformerConfig& act = config.action;
                    if (act.nBlocks != lang.nBlocks || act.headDim != lang.headDim || act.numKVHeads != lang.numKVHeads)
                        throw nb::value_error(
                            "Pi0Model: config.action_trf must pair with config.language_trf "
                            "block for block (n_blocks, head_dim, num_kv_heads): "
                            "the two stacks write one KV cache");
                    if (config.maxCameras == 0 || config.maxPromptTokens == 0 || config.actionDim == 0 ||
                        config.actionChunk == 0)
                        throw nb::value_error("Pi0Model: max_cameras, max_prompt_tokens, action_dim and action_chunk "
                                              "must be >= 1");
                    // The weight loader's timeEmbedding() does not check it.
                    if (act.embedDim < 4 || act.embedDim % 2 != 0)
                        throw nb::value_error(
                            "Pi0Model: config.action_trf.embed_dim must be even and >= 4 "
                            "(the timestep embedding is sin and cos halves)");
                    const uint32_t cameras = num_cameras.value_or(config.maxCameras);
                    if (cameras == 0 || cameras > config.maxCameras)
                        throw nb::value_error("Pi0Model: num_cameras must be 1 to config.max_cameras");
                    if (denoise_steps == 0)
                        throw nb::value_error("Pi0Model: denoise_steps must be >= 1");
                    const vai::NeuralNetConfig cfg = netConfig(w_default_dtype, o_default_dtype, device);
                    new (self) pi0::Net(
                        cfg,
                        config,
                        {
                            .numCameras = cameras,
                            .actionChunk = action_chunk,
                            .denoiseSteps = denoise_steps,
                            .kvCacheDtype = kv_cache_dtype,
                        });
                },
                nb::arg("config") = pi0::ModelConfig::get(),
                nb::arg("w_default_dtype") = vai::Dtype::Fp16,
                nb::arg("o_default_dtype") = vai::Dtype::Fp32,
                nb::arg("device") = nb::none(),
                nb::arg("num_cameras") = nb::none(),
                nb::arg("action_chunk") = 0u,
                nb::arg("denoise_steps") = 10u,
                nb::arg("kv_cache_dtype") = vai::Dtype::Fp16,
                "Build a pi0 model (default config: Pi0Config.preset('3B')). The KV cache "
                "is max_context deep: num_cameras cameras (None: config.max_cameras), the "
                "prompt, the state token and action_chunk actions (0: config.action_chunk, "
                "the trained chunk, which is advised).");
    bindWeightsAndTags<pi0::Net>(cls,
                                 "Pi0Model",
                                 pi0::lerobot::loadWeights,
                                 "Load the LeRobot pi0 checkpoint (lerobot/pi0_base) from its folder "
                                 "(data/pi0/ckpts/<variant>): every *.safetensors shard in it is read.",
                                 examples::setProfileTags);

    cls.def(
           "prefill",
           [](nb::handle_t<pi0::Net> self,
              nb::handle_t<vai::Tensor>
                  images,
              nb::handle_t<vai::Tensor>
                  prompt_token_ids,
              nb::handle_t<vai::Tensor>
                  state) {
               auto& model = nb::cast<pi0::Net&>(self);
               const char* who = "Pi0Model.prefill";
               vai::Tensor img = stageInput(self, "inImages", images, who);
               vai::Tensor ids = stageInput(self, "inPromptTokenIds", prompt_token_ids, who);
               vai::Tensor st = stageInput(self, "inState", state, who);
               checkPrefill(model, img, ids, st);
               nb::gil_scoped_release rel;   // waits the previous forward
               model.prefill(img, ids, st);
           },
           nb::arg("images"),
           nb::arg("prompt_token_ids"),
           nb::arg("state"),
           "Leave one observation in the KV cache: `images` [cameras, 3, S, S] floats "
           "(1 to num_cameras, letterboxed, in [-1, 1]), the task string's [T] uint32 "
           "ids with the trailing newline (Tensor.from_u32) and `state` "
           "[1, action_dim], the zero-padded proprioception. Restarts the timestep.")
        .def(
            "decode",
            [](nb::handle_t<pi0::Net> self, nb::handle_t<vai::Tensor> action) -> nb::object {
                auto& model = nb::cast<pi0::Net&>(self);
                auto& x = nb::cast<vai::Tensor&>(action);
                const auto& cfg = model.modelCfg;
                const uint32_t chunk = actionChunk(model);
                if (!model.stateToken_.validShape())
                    throw std::runtime_error("Pi0Model.decode: call prefill() first");
                // clang-format off
                if (!x.isShapeOf(chunk, cfg.actionDim))
                    throw nb::value_error(("Pi0Model.decode: action must be [" + std::to_string(chunk) +
                                           ", " + std::to_string(cfg.actionDim) + "], the noise the chunk starts from")
                                              .c_str());
                // clang-format on
                {
                    nb::gil_scoped_release rel;   // waits the previous forward
                    model.decode(&x);
                }
                action.attr("_pyvai_net") = self;   // it views the net's buffer now
                return nb::borrow(action);
            },
            nb::arg("action"),
            "Denoise one action chunk over the last prefill: `action` [action_chunk, "
            "action_dim] comes in as noise (pi0_sample_noise) and goes out as the chunk, "
            "in the same Tensor, which is returned. Runs all denoise_steps Euler steps.")
        .def(
            "__call__",
            [](nb::handle, nb::args, nb::kwargs) -> nb::object { refuseCall("Pi0Model"); },
            "Not available: the model is driven by prefill() and decode().")

        .def_prop_ro(
            "max_cameras",
            [](pi0::Net& self) { return self.modelCfg.maxCameras; },
            "Image slots the policy was trained with (config.max_cameras).")
        .def_prop_ro(
            "num_cameras",
            [](pi0::Net& self) { return self.runtimeCfg.numCameras; },
            "Most cameras one prefill takes, as the KV cache was sized.")
        .def_prop_ro(
            "num_patches",
            [](pi0::Net& self) { return self.modelCfg.numPatches(); },
            "Tokens one camera adds to the prefix.")
        .def_prop_ro(
            "image_size",
            [](pi0::Net& self) { return self.modelCfg.imageSize; },
            "Side of the square each camera is letterboxed into.")
        .def_prop_ro("max_prompt_tokens", [](pi0::Net& self) { return self.modelCfg.maxPromptTokens; })
        .def_prop_ro("action_dim", [](pi0::Net& self) { return self.modelCfg.actionDim; })
        .def_prop_ro(
            "action_chunk", [](pi0::Net& self) { return actionChunk(self); }, "Actions one decode() denoises.")
        .def_prop_ro(
            "max_context",
            [](pi0::Net& self) { return self.maxRuntimeContext; },
            "The KV cache's depth: num_cameras cameras, the prompt, the state token and the chunk.")
        .def_prop_ro(
            "prefix_length",
            [](pi0::Net& self) { return self.prefixLength_; },
            "Tokens the last prefill left in the cache: the cameras and the prompt.")
        .def_prop_ro(
            "denoise_steps",
            [](pi0::Net& self) { return self.runtimeCfg.denoiseSteps; },
            "Euler steps decode() takes from noise to the action chunk.")
        .def_prop_ro(
            "kv_cache_dtype",
            [](pi0::Net& self) { return self.runtimeCfg.kvCacheDtype; },
            "The K/V width: the cache and what feeds it.");

    // The graph is built in C++, out of sight of the Python input()/output().
    declareBoundaries(
        cls,
        { "inImages", "inPromptTokenIds", "inState", "inStateToken", "inActions" },
        { "outStateToken", "outActions" });

    m.def("pi0_sample_noise",
          [](size_t count, uint64_t seed)
          {
              std::vector<float> noise;
              {
                  nb::gil_scoped_release rel;
                  noise = examples::sampleNoise(count, seed);
              }
              return ownedNdarray(std::move(noise), {count});
          },
          nb::arg("count"), nb::arg("seed") = 0,
          "`count` standard-normal floats for decode() to start from, seeded "
          "(splitmix64 through Box-Muller): the same seed gives the same chunk.");
}

}   // namespace pyvai
