#ifndef VAI_NODES_CACHE_MANAGER_H
#define VAI_NODES_CACHE_MANAGER_H

#include "attention.h"
#include "rope.h"
#include <optional>

namespace vai::node {

/*=============================================================================
  CacheManager - a KV cache: K rotated and K / V written at the key count, which
  the node then advances, in one dispatch
  Input:  Q [..., Hq, Tq, Dh]      passed through to outQ, so the RoPE that
                                   produces it runs ahead of this node
          K / V [Hkv, Tkv, Dh]     this forward's keys and values, K unrotated;
                                   may stay out, and then nothing is written
  Params: K_cache / V_cache [Hkv, rows, Dh] at Config::kvCacheDtype
  Output: outQ = Q;  Kc / Vc = K_cache / V_cache, for Attention's K / V

  Row t of K turns by RoPE at base + t (Sequential), by the positions
  setPositions() binds (MRoPE), or not at all, and lands with row t of V at
  cache row base + t (ringed: % rows). base is the uint setBaseCounter() binds,
  read at dispatch time; by default the node's own counter. The workgroup that
  finishes last writes counter = base + Tkv: with base == counter the advance,
  with another base (pi0.5's action expert over the prefix) the base stays and
  counter holds the keys the attention reads.

  Hand counter() to the attention (setKeyCount) and baseCounter() to whatever
  reads this forward's first position before the node runs (RoPE on Q, a
  position table). Rewrite it on the host only after sync().
=============================================================================*/
class CacheManager : public vai::Node
{
    eva::ComputePipeline pipe_;
    eva::DescriptorSet descSet_;

    eva::Buffer count_;       // keys the cache holds after this node, the attention's
    eva::Buffer base_;        // where this forward writes; count_ unless setBaseCounter()
    eva::Buffer done_;        // workgroups finished, reset by the last one
    eva::Buffer positions_;   // MRoPE (t, h, w) per K row
    bool borrowedBase_ = false;
    uint32_t Tkv_ = 0;

public:
    struct PipeParams
    {
        vai::Dtype iDtype = vai::Dtype::None;

        bool operator==(const PipeParams&) const = default;
    };

    struct Config
    {
        uint32_t headDim;
        uint32_t numKVHeads;
        uint32_t kvCacheSize;   // rows; a ring rounds them up to Attention::kvRingAlign
        vai::Dtype kvCacheDtype;
        bool kvCacheRing = false;            // the rows keep the last positions, p at row p % rows
        std::optional<RopeConfig> ropeCfg;   // K's rotation; absent: K is written as it is
    } config_;

    CacheManager(Config config);
    void prepare() override;
    void run(eva::CommandBuffer cmdBuff) override;

    void setBaseCounter(eva::Buffer buffer)
    {
        base_ = buffer;
        borrowedBase_ = true;
    }
    void setPositions(eva::Buffer buffer) { positions_ = buffer; }
    eva::Buffer counter() const { return count_; }
    eva::Buffer baseCounter() const { return base_; }

private:
    PipeParams pipeParams_;

    // One uint the kernel writes and attention, RoPE and a position table read; the host reads and resets it
    // after sync().
    static eva::Buffer createCounter(eva::Device device)
    {
        eva::Buffer buffer = device.createBuffer({
            .size = sizeof(uint32_t),
            .usage = eva::BUFFER_USAGE::UNIFORM_BUFFER | eva::BUFFER_USAGE::STORAGE_BUFFER,
            .reqMemProps = eva::MEMORY_PROPERTY::HOST_VISIBLE | eva::MEMORY_PROPERTY::HOST_COHERENT,
        });
        *(uint32_t*)buffer.map() = 0;
        return buffer;
    }
};


inline CacheManager::CacheManager(Config config)
: config_(config)
{
    VAI_ASSERT(config_.kvCacheSize > 0 && config_.kvCacheDtype != Dtype::None);
    VAI_ASSERT(!config_.ropeCfg || config_.ropeCfg->posType != RopePosType::Grid2D);
    if (config_.kvCacheRing)
        config_.kvCacheSize = ROUNDUP(config_.kvCacheSize, Attention::kvRingAlign);

    addSlot("outQ", NodeSlot::output);
    addSlot("Kc", NodeSlot::output);
    addSlot("Vc", NodeSlot::output);
    addSlot("Q", NodeSlot::input);
    addSlot("K", NodeSlot::input);
    addSlot("V", NodeSlot::input);
    addSlot("K_cache", NodeSlot::persistent);
    addSlot("V_cache", NodeSlot::persistent);
    // Q carries the node; K / V may stay out of a recording.
    flags_ |= partialInputs;

    const uint32_t Hkv = config_.numKVHeads;
    (*this)["K_cache"] = Tensor({ Hkv, config_.kvCacheSize, config_.headDim }, config_.kvCacheDtype);
    (*this)["V_cache"] = Tensor({ Hkv, config_.kvCacheSize, config_.headDim }, config_.kvCacheDtype);
    if (config_.ropeCfg)
    {
        addSlot("freqs", NodeSlot::persistent);
        (*this)["freqs"] =
            Tensor({ config_.headDim / 2 }, Dtype::Fp32).setFloats(ropeFrequencies(*config_.ropeCfg, config_.headDim));
    }

    count_ = createCounter(device());
    base_ = count_;
    done_ = createCounter(device());
}

inline void CacheManager::prepare()
{
    const Tensor& Q = (*this)["Q"];
    const Tensor& K = (*this)["K"];
    const Tensor& V = (*this)["V"];
    VAI_ASSERT(Q.validShape());
    VAI_ASSERT(K.validShape() == V.validShape());

    (*this)["outQ"] = Q;
    (*this)["Kc"] = (*this)["K_cache"];
    (*this)["Vc"] = (*this)["V_cache"];

    Tkv_ = 0u;
    if (K.validShape())
    {
        const auto& shape = K.shape();
        VAI_ASSERT(shape.size() >= 3 && outerSize(shape, 3) == 1u);   // one sequence: one count
        VAI_ASSERT(shape[shape.size() - 3] == config_.numKVHeads && shape.back() == config_.headDim);
        VAI_ASSERT(V.shape() == shape && V.dtype() == K.dtype());
        Tkv_ = shape[shape.size() - 2];
    }
    VAI_ASSERT(
        !(config_.ropeCfg && config_.ropeCfg->posType == RopePosType::MRoPE) || Tkv_ == 0u ||
        (positions_ && positions_.size() >= uint64_t(Tkv_) * 3 * sizeof(uint32_t)));

    // A borrowed base is mirrored into the count while the recording is made (the GPU idles then): the
    // attention, prepared next, reads the count on the host to tune for the keys, as over its own.
    if (borrowedBase_)
        *(uint32_t*)count_.map() = *(uint32_t*)base_.map();

    const PipeParams p = { .iDtype = Tkv_ > 0 ? K.dtype() : config_.kvCacheDtype };
    if (!pipe_ || p != pipeParams_)
    {
        pipeParams_ = p;
        const uint32_t posType = config_.ropeCfg ? uint32_t(config_.ropeCfg->posType) : 3u;   // 3: no rotation
        const auto section = config_.ropeCfg ? config_.ropeCfg->mropeSection : std::array<uint32_t, 3>{};
        // clang-format off
        pipe_ = pipelinePool().request("cache-manager", {
            eva::constant_id<SPEC_ID_TYPE_I>(p.iDtype),                  // typeI (K / V)
            eva::constant_id<SPEC_ID_TYPE_O>(config_.kvCacheDtype),      // typeO (cache)
            eva::constant_id<0>(posType),                                // posType
            eva::constant_id<1>(section[1]),                             // sectionH
            eva::constant_id<2>(section[2]),                             // sectionW
            eva::constant_id<3>(uint32_t(config_.kvCacheRing))           // ring
        });
        // clang-format on
        if (!descSet_)
            descSet_ = gVaiDestSetPool(pipe_.descSetLayout(0));
    }
}

inline void CacheManager::run(eva::CommandBuffer cmdBuff)
{
    auto K = Tkv_ > 0 ? (*this)["K"].buffer() : eva::Buffer();
    auto V = Tkv_ > 0 ? (*this)["V"].buffer() : eva::Buffer();
    auto Kc = (*this)["K_cache"].buffer();
    auto Vc = (*this)["V_cache"].buffer();
    auto freqs = config_.ropeCfg ? (*this)["freqs"].buffer() : eva::Buffer();
    const bool mrope = config_.ropeCfg && config_.ropeCfg->posType == RopePosType::MRoPE;

    // Rows past the K / V ones zero V (no ring); with no K / V one row still carries the count.
    const uint32_t zeroRows = config_.kvCacheRing ? 0u : Attention::kvZeroTail;
    const uint32_t rowsY = std::max(Tkv_ + zeroRows, 1u);
    struct
    {
        uint32_t Dh, Tkv, rows, zeroRows;
    } constants = { config_.headDim, Tkv_, config_.kvCacheSize, zeroRows };

    descSet_.write({ K, V, Kc, Vc, freqs, base_, count_, done_, mrope ? positions_ : eva::Buffer() });
    cmdBuff
        // The previous forward's readers of the count, and of the cache rows this one writes, are done.
        .barrier(eva::PIPELINE_STAGE::COMPUTE_SHADER / eva::PIPELINE_STAGE::COMPUTE_SHADER)
        .bindPipeline(pipe_)
        .bindDescSets({ descSet_ })
        .setPushConstants(0, sizeof(constants), &constants)
        .dispatch(CEIL_DIV(config_.headDim / 2, 64u), rowsY, config_.numKVHeads)
        .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / Kc / eva::SYNC_SCOPE::COMPUTE_READ)
        .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / Vc / eva::SYNC_SCOPE::COMPUTE_READ)
        .barrier(
            eva::SYNC_SCOPE::COMPUTE_WRITE / count_ / (eva::PIPELINE_STAGE::COMPUTE_SHADER, eva::ACCESS::UNIFORM_READ))
        .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / count_ / (eva::PIPELINE_STAGE::HOST, eva::ACCESS::HOST_READ));
}

}   // namespace vai::node

#endif   // VAI_NODES_CACHE_MANAGER_H
