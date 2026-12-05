#ifndef VAI_NODES_CACHE_MANAGER_H
#define VAI_NODES_CACHE_MANAGER_H

#include "attention.h"
#include "rope.h"
#include <optional>

namespace vai::node {

/*=============================================================================
  CacheManager - K turned by RoPE and K / V written into a KV cache from the
  start position to the end position, which the node then writes, in one
  dispatch; without a cache, K turned alone
  Input:  K / V [..., Hkv, Tkv, Dh]   this forward's keys and values, K unrotated
  Params: K_cache / V_cache [Hkv, rows, Dh] at Config::kvCacheDtype (a cache only)
  Output: outK / outV, for Attention's K / V: K_cache / V_cache with a cache;
          without one K turned and V itself

  Row t of K turns by RoPE at startPos + t (Sequential), by its grid row and
  column (Grid2D, setGridWidth()), by the positions setPositions() binds
  (MRoPE), or not at all. With a cache (kvCacheSize > 0, one sequence) it lands
  with row t of V at cache row startPos + t (ringed: % rows). startPos is the
  uint setStartPos() binds, read at dispatch time; by default the node's own
  endPos, where the last forward ended. The workgroup that finishes last writes
  endPos = startPos + Tkv: with the two the same buffer the advance, with
  another start (pi0.5's action expert over the prefix) the start stays and
  endPos holds the keys the attention reads. Without a cache startPos stays 0,
  and any leading axes are more sequences.

  Hand endPos() to the attention (setKeyCount) and startPos() to whatever
  reads this forward's first position before the node runs (a position table).
  Rewrite it on the host only after sync().
=============================================================================*/
class CacheManager : public vai::Node
{
    eva::ComputePipeline pipe_;
    eva::DescriptorSet descSet_;

    eva::Buffer endPos_;       // keys the cache holds after this node, the attention's
    eva::Buffer startPos_;     // where this forward writes; endPos_ unless setStartPos()
    eva::Buffer done_;         // workgroups finished, reset by the last one
    eva::Buffer positions_;    // MRoPE (t, h, w) per K row
    uint32_t gridWidth_ = 0;   // Grid2D tokens per row
    uint32_t gridHeight_ = 0;   // Grid2D rows per grid; 0: one grid
    bool borrowedStart_ = false;
    uint32_t Tkv_ = 0;
    uint32_t heads_ = 0;   // KV heads, times the sequences without a cache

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
        uint32_t kvCacheSize = 0;   // rows, 0 = no cache; a ring rounds them up to Attention::kvRingAlign
        vai::Dtype kvCacheDtype = vai::Dtype::None;   // required with a cache
        bool kvCacheRing = false;                     // the rows keep the last positions, p at row p % rows
        std::optional<RopeConfig> ropeCfg;            // K's rotation; absent: K is written as it is
    } config_;

    CacheManager(Config config);
    void prepare() override;
    void run(eva::CommandBuffer cmdBuff) override;

    void setStartPos(eva::Buffer buffer)
    {
        startPos_ = buffer;
        borrowedStart_ = true;
    }
    void setPositions(eva::Buffer buffer) { positions_ = buffer; }
    // A push constant, as Rope's: a new width re-records, as the new image size behind it does anyway.
    void setGridWidth(uint32_t width);
    void setGridHeight(uint32_t height);
    eva::Buffer endPos() const { return endPos_; }
    eva::Buffer startPos() const { return startPos_; }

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
    const bool caching = config_.kvCacheSize > 0;
    VAI_ASSERT(caching ? config_.kvCacheDtype != Dtype::None : config_.ropeCfg.has_value());   // else no work
    VAI_ASSERT(caching || !config_.kvCacheRing);
    if (config_.kvCacheRing)
        config_.kvCacheSize = ROUNDUP(config_.kvCacheSize, Attention::kvRingAlign);

    addSlot("outK", NodeSlot::output);
    addSlot("outV", NodeSlot::output);
    addSlot("K", NodeSlot::input);
    addSlot("V", NodeSlot::input);

    if (caching)
    {
        const uint32_t Hkv = config_.numKVHeads;
        addSlot("K_cache", NodeSlot::persistent);
        addSlot("V_cache", NodeSlot::persistent);
        (*this)["K_cache"] = Tensor({ Hkv, config_.kvCacheSize, config_.headDim }, config_.kvCacheDtype);
        (*this)["V_cache"] = Tensor({ Hkv, config_.kvCacheSize, config_.headDim }, config_.kvCacheDtype);
    }
    if (config_.ropeCfg)
    {
        addSlot("freqs", NodeSlot::persistent);
        (*this)["freqs"] =
            Tensor({ config_.headDim / 2 }, Dtype::Fp32).setFloats(ropeFrequencies(*config_.ropeCfg, config_.headDim));
    }

    endPos_ = createCounter(device());
    startPos_ = endPos_;
    done_ = createCounter(device());
}

inline void CacheManager::setGridWidth(uint32_t width)
{
    if (width == gridWidth_)
        return;
    gridWidth_ = width;
    ownedNet_->invalidateCommandBuffer();
}

inline void CacheManager::setGridHeight(uint32_t height)
{
    if (height == gridHeight_)
        return;
    gridHeight_ = height;
    ownedNet_->invalidateCommandBuffer();
}

inline void CacheManager::prepare()
{
    const Tensor& K = (*this)["K"];
    const Tensor& V = (*this)["V"];
    const bool caching = config_.kvCacheSize > 0;
    const auto& shape = K.shape();
    VAI_ASSERT(K.validShape() && V.validShape() && shape.size() >= 3);
    VAI_ASSERT(shape[shape.size() - 3] == config_.numKVHeads && shape.back() == config_.headDim);
    VAI_ASSERT(V.shape() == shape && V.dtype() == K.dtype());
    VAI_ASSERT(!caching || outerSize(shape, 3) == 1u);   // one sequence: one count
    Tkv_ = shape[shape.size() - 2];
    heads_ = uint32_t(outerSize(shape, 2));

    if (config_.ropeCfg && config_.ropeCfg->posType == RopePosType::MRoPE)
        VAI_ASSERT(positions_ && positions_.size() >= uint64_t(Tkv_) * 3 * sizeof(uint32_t));
    if (config_.ropeCfg && config_.ropeCfg->posType == RopePosType::Grid2D)
    {
        VAI_ASSERT(gridWidth_ > 0 && "CacheManager: setGridWidth() was never called");
        VAI_ASSERT(gridWidth_ % config_.ropeCfg->tileSize == 0 && gridHeight_ % config_.ropeCfg->tileSize == 0);
        VAI_ASSERT(
            gridHeight_
                ? Tkv_ % (config_.ropeCfg->prefixTokens + gridWidth_ * gridHeight_) == 0
                : Tkv_ >= config_.ropeCfg->prefixTokens &&
                      (Tkv_ - config_.ropeCfg->prefixTokens) % (gridWidth_ * config_.ropeCfg->tileSize) == 0);
    }

    if (caching)
    {
        (*this)["outK"] = (*this)["K_cache"];
        (*this)["outV"] = (*this)["V_cache"];
    }
    else
    {
        (*this)["outK"] = Tensor(shape, K.dtype());
        (*this)["outV"] = V;
    }

    // A borrowed start is mirrored into the end while the recording is made (the GPU idles then): the
    // attention, prepared next, reads the end on the host to tune for the keys, as over its own.
    if (borrowedStart_)
        *(uint32_t*)endPos_.map() = *(uint32_t*)startPos_.map();

    const PipeParams p = { .iDtype = K.dtype() };
    if (!pipe_ || p != pipeParams_)
    {
        pipeParams_ = p;
        const uint32_t posType = config_.ropeCfg ? uint32_t(config_.ropeCfg->posType) : 3u;   // 3: no rotation
        const auto section = config_.ropeCfg ? config_.ropeCfg->mropeSection : std::array<uint32_t, 3>{};
        const uint32_t tileSize = config_.ropeCfg ? config_.ropeCfg->tileSize : 1u;
        const uint32_t prefixTokens = config_.ropeCfg ? config_.ropeCfg->prefixTokens : 0u;
        const uint32_t sharedGridPos = config_.ropeCfg ? uint32_t(config_.ropeCfg->sharedGridPos) : 0u;
        // clang-format off
        pipe_ = pipelinePool().request("cache-manager", {
            eva::constant_id<SPEC_ID_TYPE_I>(p.iDtype),                                  // typeI (K / V)
            eva::constant_id<SPEC_ID_TYPE_O>(caching ? config_.kvCacheDtype : p.iDtype), // typeO (outK / outV)
            eva::constant_id<SPEC_ID_ROPE_POS_TYPE>(posType),
            eva::constant_id<SPEC_ID_ROPE_SECTION_H>(section[1]),
            eva::constant_id<SPEC_ID_ROPE_SECTION_W>(section[2]),
            eva::constant_id<SPEC_ID_ROPE_TILE_SIZE>(tileSize),
            eva::constant_id<SPEC_ID_ROPE_PREFIX_TOKENS>(prefixTokens),
            eva::constant_id<SPEC_ID_ROPE_SHARED_GRID_POS>(sharedGridPos),
            eva::constant_id<0>(uint32_t(config_.kvCacheRing)),                          // ring
            eva::constant_id<1>(uint32_t(!caching))                                      // ropeOnly
        });
        // clang-format on
        if (!descSet_)
            descSet_ = gVaiDestSetPool(pipe_.descSetLayout(0));
    }
}

inline void CacheManager::run(eva::CommandBuffer cmdBuff)
{
    const bool caching = config_.kvCacheSize > 0;
    auto K = (*this)["K"].buffer();
    auto V = (*this)["V"].buffer();
    auto Kc = (*this)["outK"].buffer();
    auto Vc = caching ? (*this)["V_cache"].buffer() : eva::Buffer();
    auto freqs = config_.ropeCfg ? (*this)["freqs"].buffer() : eva::Buffer();
    const bool mrope = config_.ropeCfg && config_.ropeCfg->posType == RopePosType::MRoPE;

    // Rows past the K / V ones zero V (a cache, no ring).
    const uint32_t zeroRows = caching && !config_.kvCacheRing ? Attention::kvZeroTail : 0u;
    struct
    {
        uint32_t Dh, Tkv, rows, zeroRows, gridW, gridH;
    } constants = {
        config_.headDim, Tkv_, caching ? config_.kvCacheSize : Tkv_, zeroRows, gridWidth_, gridHeight_,
    };

    descSet_.write({ K, V, Kc, Vc, startPos_, endPos_, done_, freqs, mrope ? positions_ : eva::Buffer() });
    cmdBuff.bindPipeline(pipe_)
        .bindDescSets({ descSet_ })
        .setPushConstants(0, sizeof(constants), &constants)
        .dispatch(CEIL_DIV(config_.headDim / 2, 64u), Tkv_ + zeroRows, heads_)
        .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / Kc / eva::SYNC_SCOPE::COMPUTE_READ);
    if (caching)
        cmdBuff.barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / Vc / eva::SYNC_SCOPE::COMPUTE_READ)
            .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / endPos_ /
                     (eva::PIPELINE_STAGE::COMPUTE_SHADER, eva::ACCESS::UNIFORM_READ))
            .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / endPos_ / (eva::PIPELINE_STAGE::HOST, eva::ACCESS::HOST_READ));
}

}   // namespace vai::node

#endif   // VAI_NODES_CACHE_MANAGER_H
