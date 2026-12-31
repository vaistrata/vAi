#ifndef VAI_NODES_CACHE_MANAGER_H
#define VAI_NODES_CACHE_MANAGER_H

#include "attention.h"
#include "rope.h"
#include <optional>

namespace vai::node {

/*=============================================================================
  CacheManager - K turned by RoPE and K / V written into a KV cache from the
  start position to the end position, which the node then writes, in one
  dispatch; without a cache, K turned and K / V laid out for the attention
  Input:  K / V [..., Tkv, H, Dh]   this forward's keys and values, K unrotated;
          H is Hkv, or more when one sits in a fused projection's rows
          (kHeadOffset / vHeadOffset place them); K's and V's may differ;
          positions [Tkv, 3] with MRoPE, uint32 in 4-byte slots
  Params: K_cache / V_cache at Config::kvCacheDtype (a cache only): a float dtype, or a
          quantized one the kernel quantizes to as it writes a row
  Output: outK / outV, for Attention's K / V: K_cache / V_cache with a cache,
          else K turned and V; [Hkv, rows, Dh] each (headFirst), else
          [rows, Hkv, Dh], rows the cache's or Tkv

  Row t of K turns by RoPE at startPos + t (Sequential), by its grid row and
  column (Grid2D, setGridWidth()), by its (t, h, w) row of positions (MRoPE),
  or not at all. With a cache (kvCacheSize > 0, one sequence) it lands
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
    uint32_t gridWidth_ = 0;   // Grid2D tokens per row
    bool borrowedStart_ = false;
    uint32_t Tkv_ = 0;
    uint32_t heads_ = 0;     // KV heads, times the sequences without a cache
    uint32_t kStride_ = 0;   // elements from one K token row to the next
    uint32_t vStride_ = 0;   // ... and one V token row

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
        bool headFirst = true;      // outK / outV head-major; false: token-major, as K / V arrive
        uint32_t kvCacheSize = 0;   // rows, 0 = no cache; a ring rounds them up to Attention::kvRingAlign
        vai::Dtype kvCacheDtype = vai::Dtype::None;   // required with a cache
        bool kvCacheRing = false;                     // the rows keep the last positions, p at row p % rows
        std::optional<RopeConfig> ropeCfg;            // K's rotation; absent: K is written as it is
        uint32_t kHeadOffset = 0;                     // heads ahead of K's in a K token row
        uint32_t vHeadOffset = 0;                     // heads ahead of V's in a V token row
    } config_;

    CacheManager(Config config);
    void prepare() override;
    void run(eva::CommandBuffer cmdBuff) override;

    void setStartPos(eva::Buffer buffer)
    {
        startPos_ = buffer;
        borrowedStart_ = true;
    }
    void setPositions(Tensor positions);
    // A push constant, as Rope's: a new width re-records, as the new image size behind it does anyway.
    void setGridWidth(uint32_t width);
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
            .reqMemProps =
                eva::MEMORY_PROPERTY::DEVICE_LOCAL | eva::MEMORY_PROPERTY::HOST_VISIBLE |
                eva::MEMORY_PROPERTY::HOST_COHERENT,
        });
        *(uint32_t*)buffer.map() = 0;
        return buffer;
    }
};


inline CacheManager::CacheManager(Config config)
: config_(config)
{
    const bool caching = config_.kvCacheSize > 0;
    VAI_ASSERT(!caching || config_.kvCacheDtype != Dtype::None);
    VAI_ASSERT(caching || config_.ropeCfg || config_.headFirst);   // else no work
    VAI_ASSERT(caching || !config_.kvCacheRing);
    if (config_.kvCacheRing)
        config_.kvCacheSize = ROUNDUP(config_.kvCacheSize, Attention::kvRingAlign);

    addSlot("outK");
    addSlot("outV");
    addSlot("K");
    addSlot("V");

    if (caching)
    {
        const uint32_t Hkv = config_.numKVHeads, rows = config_.kvCacheSize;
        const auto shape =
            config_.headFirst
                ? std::vector<uint32_t>{ Hkv, rows, config_.headDim }
                : std::vector<uint32_t>{ rows, Hkv, config_.headDim };
        // A quantized cache: a scale's dims lie in one workgroup of the writer, which holds 64 pairs
        // (their low dims, then their high ones).
        VAI_ASSERT(
            !isQuantDtype(config_.kvCacheDtype) ||
            (quantScheme(config_.kvCacheDtype).fits(shape) && config_.headDim % quantizeBlock == 0u &&
             (config_.headDim <= 128u ||
              (64u % quantScheme(config_.kvCacheDtype).elemPerScale == 0u &&
               config_.headDim / 2u % quantScheme(config_.kvCacheDtype).elemPerScale == 0u))));
        addSlot("K_cache");
        addSlot("V_cache");
        (*this)["K_cache"] = Tensor(shape, config_.kvCacheDtype);
        (*this)["V_cache"] = Tensor(shape, config_.kvCacheDtype);
    }
    if (config_.ropeCfg)
    {
        addSlot("freqs");
        if (config_.ropeCfg->posType == RopePosType::MRoPE)
            addSlot("positions");
        (*this)["freqs"] =
            Tensor({ config_.headDim / 2 }, Dtype::Fp32) << ropeFrequencies(*config_.ropeCfg, config_.headDim);
    }

    endPos_ = createCounter(device());
    startPos_ = endPos_;
    done_ = createCounter(device());
}

// The recording binds the positions' buffer and checks them against Tkv, so a change to either re-records.
// One without a buffer is set before the first forward, which records anyway.
inline void CacheManager::setPositions(Tensor positions)
{
    Tensor& current = (*this)["positions"];
    if (current.gpuBufferBound() && positions.gpuBufferBound() &&
        (current.buffer().buffer != positions.buffer().buffer || current.baseOffset() != positions.baseOffset() ||
         current.shape() != positions.shape()))
        ownedNet_->invalidateCommandBuffer();
    current = std::move(positions);
}

inline void CacheManager::setGridWidth(uint32_t width)
{
    if (width == gridWidth_)
        return;
    gridWidth_ = width;
    ownedNet_->invalidateCommandBuffer();
}

inline void CacheManager::prepare()
{
    const Tensor& K = (*this)["K"];
    const Tensor& V = (*this)["V"];
    const bool caching = config_.kvCacheSize > 0;
    const uint32_t Hkv = config_.numKVHeads, Dh = config_.headDim;
    const auto& shape = K.shape();
    VAI_ASSERT(K.validShape() && V.validShape() && shape.size() >= 3 && V.shape().size() == shape.size());
    // Heads of a token row: Hkv, or a fused projection's. The rest of the shapes agree.
    const uint32_t kHeads = shape[shape.size() - 2], vHeads = V.shape()[shape.size() - 2];
    VAI_ASSERT(shape.back() == Dh && config_.kHeadOffset + Hkv <= kHeads && config_.vHeadOffset + Hkv <= vHeads);
    VAI_ASSERT(outerSize(V.shape(), 2) == outerSize(shape, 2) && V.shape().back() == Dh);
    VAI_ASSERT(V.dtype() == K.dtype());
    const uint32_t B = uint32_t(outerSize(shape, 3));
    VAI_ASSERT(!caching || B == 1u);   // one sequence: one count
    Tkv_ = shape[shape.size() - 3];
    heads_ = B * Hkv;
    kStride_ = kHeads * Dh;
    vStride_ = vHeads * Dh;

    if (config_.ropeCfg && config_.ropeCfg->posType == RopePosType::MRoPE)
        VAI_ASSERT((*this)["positions"].isShapeOf(Tkv_, 3) && (*this)["positions"].dtype() == Dtype::Fp32);
    if (config_.ropeCfg && config_.ropeCfg->posType == RopePosType::Grid2D)
    {
        VAI_ASSERT(gridWidth_ > 0 && "CacheManager: setGridWidth() was never called");
        VAI_ASSERT(
            Tkv_ % gridWidth_ == 0 && gridWidth_ % config_.ropeCfg->tileSize == 0 &&
            (Tkv_ / gridWidth_) % config_.ropeCfg->tileSize == 0);
    }

    if (caching)
    {
        (*this)["outK"] = (*this)["K_cache"];
        (*this)["outV"] = (*this)["V_cache"];
    }
    else
    {
        // Leading axes come back as they went in.
        std::vector<uint32_t> outShape = shape;
        outShape[shape.size() - 3] = config_.headFirst ? Hkv : Tkv_;
        outShape[shape.size() - 2] = config_.headFirst ? Tkv_ : Hkv;
        (*this)["outK"] = Tensor(outShape, K.dtype());
        (*this)["outV"] = Tensor(outShape, K.dtype());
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
        // clang-format off
        pipe_ = pipelinePool().request("cache-manager", {
            eva::constant_id<SPEC_ID_DTYPE_I>(p.iDtype),                                    // dtypeI (K / V)
            eva::constant_id<SPEC_ID_DTYPE_O>(caching ? config_.kvCacheDtype : p.iDtype),   // dtypeO (outK / outV)
            eva::constant_id<SPEC_ID_ROPE_POS_TYPE>(posType),
            eva::constant_id<SPEC_ID_ROPE_SECTION_H>(section[1]),
            eva::constant_id<SPEC_ID_ROPE_SECTION_W>(section[2]),
            eva::constant_id<SPEC_ID_ROPE_TILE_SIZE>(tileSize),
            eva::constant_id<0>(uint32_t(config_.kvCacheRing)),                          // ring
            eva::constant_id<1>(uint32_t(!caching)),                                     // noCache
            eva::constant_id<11>(uint32_t(config_.headFirst))                            // headFirst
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
    auto Vc = (*this)["outV"].buffer();
    auto freqs = config_.ropeCfg ? (*this)["freqs"].buffer() : eva::Buffer();
    const bool mrope = config_.ropeCfg && config_.ropeCfg->posType == RopePosType::MRoPE;
    auto positions = mrope ? (*this)["positions"].buffer() : eva::Buffer();

    // Rows past the K / V ones zero V (a cache, no ring), for a kernel that reads fp16 K / V only.
    const bool zeroTail = caching && !config_.kvCacheRing && !isQuantDtype(config_.kvCacheDtype);
    const uint32_t zeroRows = zeroTail ? Attention::kvZeroTail : 0u;
    const uint32_t Dh = config_.headDim;
    struct
    {
        uint32_t Dh, Tkv, rows, zeroRows, gridW, heads, kStride, vStride, kOffset, vOffset;
    } constants = {
        Dh,
        Tkv_,
        caching ? config_.kvCacheSize : Tkv_,
        zeroRows,
        gridWidth_,
        config_.numKVHeads,
        kStride_,
        vStride_,
        config_.kHeadOffset * Dh,
        config_.vHeadOffset * Dh
    };

    descSet_.write({ K, V, Kc, Vc, startPos_, endPos_, done_, freqs, positions });
    cmdBuff.bindPipeline(pipe_)
        .bindDescSets({ descSet_ })
        .setPushConstants(0, sizeof(constants), &constants)
        .dispatch(CEIL_DIV(Dh / 2, 64u), Tkv_ + zeroRows, heads_)
        .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / Kc / eva::SYNC_SCOPE::COMPUTE_READ)
        .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / Vc / eva::SYNC_SCOPE::COMPUTE_READ);
    if (caching)
        cmdBuff
            .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / endPos_ /
                     (eva::PIPELINE_STAGE::COMPUTE_SHADER, eva::ACCESS::UNIFORM_READ))
            .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / endPos_ / (eva::PIPELINE_STAGE::HOST, eva::ACCESS::HOST_READ));
}

}   // namespace vai::node

#endif   // VAI_NODES_CACHE_MANAGER_H
