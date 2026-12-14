#ifndef INTEL_GEMM_SHAPES_H
#define INTEL_GEMM_SHAPES_H

/*=============================================================================
  GEMM shapes per model: shapes::<model> (N, K). main.cpp picks the model,
  the M values and the dtypes.

    C[M, N] = A[M, K] * B[K, N]    ->    Linear { .inDim = K, .outDim = N }

  N, K are every Linear of the models under models/production, read from their
  configs (net.h, models/common.h, vai/groups):

    Separate QKV    Q [D -> Hq*Dh], K and V [D -> Hkv*Dh], O [Hq*Dh -> D]
    Fused QKV       QKV [D -> (Hq + 2*Hkv)*Dh] (GPT-2)
    Gated FFN       gateValue [D -> 2*Dff] (gate and value in one GEMM), down [Dff -> D]
    Classic FFN     fc1 [D -> Dff], fc2 [Dff -> D]
    Patch embed     [C*P*P -> D], the 14 x 14 RGB patch unrolled: K = 588

  M is the token count, which the model does not fix: main.cpp sets it.
=============================================================================*/

#include <cstdint>
#include <initializer_list>
#include <set>
#include <utility>
#include <vector>


struct NK
{
    uint32_t N;
    uint32_t K;
};


namespace shapes {

// Building pieces; pick from the models below.
namespace part {

/////////////////////////////////////////////////////////////////////////////////////////
// Building blocks shared across models
/////////////////////////////////////////////////////////////////////////////////////////

// SigLIP So400m/14 (D 1152, 16 heads x 72, Dff 4304): PaliGemma, pi0, pi0.5, Gemma 3 4B.
// Resolution (224 / 448 / 896) changes M only.
inline const std::vector<NK> siglipSo400m14 = {
    { 1152, 588 },    // patch embed
    { 1152, 1152 },   // Q, K, V, O
    { 4304, 1152 },   // fc1
    { 1152, 4304 },   // fc2
};

// Gemma 2B (D 2048, 8 Q heads / 1 KV head x 256, Dff 16384): PaliGemma, pi0, pi0.5 language.
inline const std::vector<NK> gemma2B = {
    { 2048, 2048 },    // Q, O
    { 256, 2048 },     // K, V
    { 32768, 2048 },   // gateValue
    { 2048, 16384 },   // down
};

// Gemma 300M (D 1024, 8 Q heads / 1 KV head x 256, Dff 4096): pi0, pi0.5 action expert.
inline const std::vector<NK> gemma300M = {
    { 2048, 1024 },   // Q
    { 256, 1024 },    // K, V
    { 1024, 2048 },   // O
    { 8192, 1024 },   // gateValue
    { 1024, 4096 },   // down
};

/////////////////////////////////////////////////////////////////////////////////////////
// Per-model layers (beyond the shared blocks above)
/////////////////////////////////////////////////////////////////////////////////////////

// GPT-2 (headDim 64, fused QKV, Dff 4D, vocab 50257)
inline const std::vector<NK> gpt2 = {
    // 124M (D 768)
    { 2304, 768 },     // QKV
    { 768, 768 },      // O
    { 3072, 768 },     // fc1
    { 768, 3072 },     // fc2
    { 50257, 768 },    // lm head
    // 355M (D 1024)
    { 3072, 1024 },    // QKV
    { 1024, 1024 },    // O
    { 4096, 1024 },    // fc1
    { 1024, 4096 },    // fc2
    { 50257, 1024 },   // lm head
    // 774M (D 1280)
    { 3840, 1280 },    // QKV
    { 1280, 1280 },    // O
    { 5120, 1280 },    // fc1
    { 1280, 5120 },    // fc2
    { 50257, 1280 },   // lm head
    // 1.5B (D 1600)
    { 4800, 1600 },    // QKV
    { 1600, 1600 },    // O
    { 6400, 1600 },    // fc1
    { 1600, 6400 },    // fc2
    { 50257, 1600 },   // lm head
};

// Llama 3.2 (8 KV heads, Dff 8192, vocab 128256)
inline const std::vector<NK> llama3 = {
    // 3.2-1B (D 2048, 32 heads x 64)
    { 2048, 2048 },     // Q, O
    { 512, 2048 },      // K, V
    { 16384, 2048 },    // gateValue
    { 2048, 8192 },     // down
    { 128256, 2048 },   // lm head
    // 3.2-3B (D 3072, 24 heads x 128)
    { 3072, 3072 },     // Q, O
    { 1024, 3072 },     // K, V
    { 16384, 3072 },    // gateValue
    { 3072, 8192 },     // down
    { 128256, 3072 },   // lm head
};

// Gemma 3 1B (D 1152, 4 Q heads / 1 KV head x 256, Dff 6912, vocab 262144), text only
inline const std::vector<NK> gemma3_1B = {
    { 1024, 1152 },     // Q
    { 256, 1152 },      // K, V
    { 1152, 1024 },     // O
    { 13824, 1152 },    // gateValue
    { 1152, 6912 },     // down
    { 262144, 1152 },   // lm head
};

// Gemma 3 4B (D 2560, 8 Q heads / 4 KV heads x 256, Dff 10240, vocab 262208): beyond SigLIP at 896
inline const std::vector<NK> gemma3_4B = {
    { 2048, 2560 },     // Q
    { 1024, 2560 },     // K, V
    { 2560, 2048 },     // O
    { 20480, 2560 },    // gateValue
    { 2560, 10240 },    // down
    { 262208, 2560 },   // lm head
    { 2560, 1152 },     // image projector
};

// PaliGemma 3B: beyond SigLIP + Gemma 2B (vocab 257152)
inline const std::vector<NK> paligemma = {
    { 2048, 1152 },     // image projector
    { 257152, 2048 },   // lm head
};

// pi0: beyond SigLIP + Gemma 2B + Gemma 300M action expert (actionDim 32)
inline const std::vector<NK> pi0 = {
    { 2048, 1152 },   // image projector
    { 1024, 32 },     // stateProj, actionProj
    { 1024, 1024 },   // actionTimeIn, actionTimeOut
    { 32, 1024 },     // velocityHead
};

// pi0.5: beyond SigLIP + Gemma 2B + Gemma 300M action expert (adaRMS from a table, no time MLP)
inline const std::vector<NK> pi05 = {
    { 2048, 1152 },   // image projector
    { 1024, 32 },     // actionProj
    { 32, 1024 },     // velocityHead
};


// Several lists in order, a shape already listed dropped: a shared one runs once.
inline std::vector<NK> join(std::initializer_list<const std::vector<NK>*> lists)
{
    std::vector<NK> out;
    std::set<std::pair<uint32_t, uint32_t>> seen;
    for (const auto* list : lists)
        for (const NK& nk : *list)
            if (seen.insert({ nk.N, nk.K }).second)
                out.push_back(nk);
    return out;
}

}   // namespace part


/////////////////////////////////////////////////////////////////////////////////////////
// Models: every GEMM one model runs. main.cpp picks one (or all).
/////////////////////////////////////////////////////////////////////////////////////////

inline const std::vector<NK> gpt2 = part::gpt2;
inline const std::vector<NK> llama3 = part::llama3;
inline const std::vector<NK> gemma3_1B = part::gemma3_1B;
inline const std::vector<NK> gemma3_4B = part::join({ &part::gemma3_4B, &part::siglipSo400m14 });
inline const std::vector<NK> paligemma = part::join({ &part::siglipSo400m14, &part::paligemma, &part::gemma2B });
inline const std::vector<NK> pi0 = part::join({ &part::siglipSo400m14, &part::gemma2B, &part::gemma300M, &part::pi0 });
inline const std::vector<NK> pi05 = part::join({ &part::siglipSo400m14, &part::gemma2B, &part::gemma300M, &part::pi05 });

inline const std::vector<NK> all = part::join({ &gpt2, &llama3, &gemma3_1B, &gemma3_4B, &paligemma, &pi0, &pi05 });

}   // namespace shapes


#endif   // INTEL_GEMM_SHAPES_H
