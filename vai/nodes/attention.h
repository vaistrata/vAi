#ifndef VAI_NODES_ATTENTION_H
#define VAI_NODES_ATTENTION_H

// Attention (separate-Q/K/V KV-cache attention, GQA-capable;
// the FA kernels are ports of the ggml/llama.cpp Vulkan flash_attn kernels).
#include "common.h"
#include "linear.h"
#include "rope.h"
#include <algorithm>
#include <array>
#include <cstring>
#include <optional>

namespace vai {


using CausalBlockEnd = std::array<uint32_t, MAX_CAUSAL_BLOCKS - 1>;

// The host mirror of shaders/common/causal_mask.h. A model owns the buffer and
// hands it to every attention it masks: an attention without one binds it null,
// which reads as no mask at all.
struct CausalMask
{
    uint32_t blockCount;
    uint32_t bits;
    CausalBlockEnd blockEnd;
    uint32_t span;
};

// bits marks each block causal, the first block in the highest of blockCount
// bits; blockEnd lists every end but the last, which is the prompt's, and
// stops at its first 0. span > 0 limits every query to its last span keys, a
// sliding window. Rewriting a mask the GPU is reading is a race: write it
// after sync().
inline void writeCausalMask(eva::Buffer buffer, uint32_t bits, const CausalBlockEnd& blockEnd = {}, uint32_t span = 0)
{
    CausalMask mask{ .blockCount = 1, .bits = bits, .blockEnd = blockEnd, .span = span };
    while (mask.blockCount < MAX_CAUSAL_BLOCKS && blockEnd[mask.blockCount - 1] != 0)
    {
        VAI_ASSERT(mask.blockCount == 1 || blockEnd[mask.blockCount - 1] > blockEnd[mask.blockCount - 2]);
        ++mask.blockCount;
    }
    std::memcpy(buffer.map(), &mask, sizeof(mask));
}

inline eva::Buffer createCausalMask(eva::Device device, uint32_t bits, const CausalBlockEnd& blockEnd = {},
                                    uint32_t span = 0)
{
    eva::Buffer buffer = device.createBuffer(
        { .size = sizeof(CausalMask),
          .usage = eva::BUFFER_USAGE::UNIFORM_BUFFER,
          .reqMemProps =
              eva::MEMORY_PROPERTY::DEVICE_LOCAL | eva::MEMORY_PROPERTY::HOST_VISIBLE |
              eva::MEMORY_PROPERTY::HOST_COHERENT });
    writeCausalMask(buffer, bits, blockEnd, span);
    return buffer;
}


}   // namespace vai


namespace vai::node {


/*=============================================================================
  Attention - causal attention (GQA) over K / V rows, split between five paths
  Input : Q [..., Tq, H, headDim], H = Hq or more;
          K / V [..., Hkv, kvRows, headDim] (kvHeadFirst), else [..., kvRows, H, headDim];
          positions [Tq, 3] with MRoPE, uint32 in 4-byte slots
  Output: out0 attention [..., Tq, Hq, headDim]

  Leading axes are more sequences swept in one dispatch; they ride the grid,
  so every count below stays per-sequence.

  Q, K, V arrive as three separate buffers (so callers can transform K but
  not V in between, e.g. CacheManager's RoPE). Supports GQA (numKVHeads <
  numQHeads). Q and K / V may differ in dtype (dtypeI / dtypeKV).

  Q is token-major, the projection's own layout. Its heads lead each token
  row, which may run on (a fused projection's K / V after them). K / V come
  head-major (kvHeadFirst), as CacheManager lays them out, or token-major as
  the projection leaves them; a token-major row may hold more heads too,
  kHeadOffset / vHeadOffset placing K's and V's.

  Config::ropeCfg turns Q by RoPE here, at the positions its keys sit at: query
  t at keys - Tq + t (Sequential), its grid row and column (Grid2D,
  setGridWidth()), or its (t, h, w) row of positions (MRoPE). The FA kernels
  turn Q as they stage it; the naive and Xe3 paths, which read Q again per
  key, turn it first in a pass of its own (rope, into turnedQ).

  - coopmat FA (attention-fa-cm): subgroup-MMA flash attention,
    fixed 16x64 tile; prefill and GQA-packed decode on cm-capable devices,
    and the only FA tile past Dh 256 (384 / 512 on NVIDIA / AMD).
  - scalar FA (attention-fa): flash attention with per-(shape,
    vendor) tuned tiles, Dh <= 256; everything the cm gates reject.
  - Intel FA (attention-fa-intel): Intel parts without a coopmat path, and
    Xe3 where its three-pass path does not apply; a 16-row tile packs one KV
    group's heads, subgroup-broadcast products.
  - naive (attention): the unconditional fallback — unfamiliar
    devices degrade instead of crashing. See supportsFlashAttention().
  - Xe3 on the fork's 2D block loads (ANV_CMAT_BLOCK2D=1), fp16 throughout.
    Grids of 256 8-row tiles or more run in one pass (attention-cm-xe3):
    Q K^T, the online softmax and P V stay in a subgroup's registers; its
    whole key tiles read V rows past the keys, which the writer zeroes
    (kvZeroTail rows). Smaller grids run three passes: the two products on the Linear
    kernel (linear-cm-xe3) with attention-softmax-xe3 between them, after
    attention-prep-xe3 lays V out. With a key count: one sequence and one KV
    head, no ring. Without one: any. Under 64 rows a KV head, and everything
    else on Xe3, keep the kernels below. See prepare().

  Intel's coopmat tiles (Xe2, and Xe3 for the grids the Intel kernel leaves)
  run attention-fa-cm-intel, the kernel Intel was verified with, under the
  tuning it was verified with; the other vendors' tuning moved
  attention-fa-cm on.

  The path and tuning are selected per (shape, device) in prepare(); a tuning
  change re-requests the pipeline from the pool.

  The node does not know whether K / V are a cache. Its keys are the rows of
  K / V: all of them, or with setKeyCount() the first keyCount, a uint the
  GPU writes (CacheManager does) and the kernels read at dispatch time, so
  K / V can be a whole cache whose shape never changes while the count grows.
  Queries and keys align at their ends: query t sits at key keys - Tq + t and
  reaches the keys up to its own mask end from there (Tq queries on Tk keys,
  e.g. a decoder over its encoder's output).

  The mask's span bounds a query to its last span keys, a sliding window
  (e.g. Gemma3's local blocks). With ringKeys the rows keep the last
  positions, position p at row p % rows; the count keeps counting positions.
  The writer holds rows to a multiple of kvRingAlign, so no key tile wraps it.

  No mask (setCausalMask never called) binds the mask null: every query
  attends every key it reaches.

  Split-K: when the grid would underfill the GPU, the keys a tile reaches are
  cut into kCount spans accumulating partials (partialO/partialML) that a
  second pass (attention-fa-reduce; attention-fa-reduce-intel on Intel or
  without subgroup arithmetic) folds with the online-softmax merge.
  kCount is the dispatch grid, so it holds for the whole recording: the
  vendor's tuner takes it from the grid's occupancy, the rows a key count
  reaches and the keys prepare() sees. Where the spans fall follows the key
  count, which grows under a recording, so the kernel derives that per forward.
=============================================================================*/
class Attention : public vai::Node
{
    eva::ComputePipeline pipeNaive;     // Fallback: naive attention, runs on any device
    eva::ComputePipeline pipeFA;        // Flash attention (scalar or coopmat kernel)
    eva::ComputePipeline pipeReduce;    // Split-K second pass (merges partial results)
    eva::DescriptorSet descSetNaive;
    eva::DescriptorSet descSetFA;
    eva::DescriptorSet descSetReduce;

    uint32_t Hkv;   // derived: numKVHeads > 0 ? numKVHeads : numQHeads
    uint32_t groupSize_;   // numQHeads / Hkv: query heads sharing one KV head

    eva::Buffer keyCount_;
    eva::Buffer causalMask;

    uint32_t kvRows_ = 0;   // K / V rows: every one a key, or with a key count the first keyCount

    uint32_t gridWidth_ = 0;           // Q's RoPE, Grid2D: tokens per grid row
    eva::ComputePipeline pipeRopeQ_;   // the naive and Xe3 paths' Q rotation (rope)
    eva::DescriptorSet descSetRopeQ_;

public:
    // FA tuning = ggml vk_fa_tuning_params (wgRows/wgKv/dhSplit/rowGroups =
    // ggml Br/Bc/d_split/row_split), plus the kernel, what a workgroup covers,
    // and the dtypes the pipeline is specialized on.
    struct PipeParamsFA {
        // Tile geometry
        uint32_t wgSize = 0;
        uint32_t sgSize = 0;       // forced subgroup size (0 = don't force: the Intel scalar flavor)
        uint32_t wgRows = 0;       // Q rows per tile
        uint32_t wgKv = 0;         // KV columns per tile step
        uint32_t dhSplit = 0;      // scalar: adjacent lanes splitting the head dim
        uint32_t rowGroups = 0;    // scalar: row-groups per workgroup (1 or 4)
        uint32_t tileTokens = 0;   // tokens one workgroup covers ...
        uint32_t tileHeads = 0;    // ... x query heads it covers (> 1: one KV group's, packed)
        // Kernel
        bool coopmat = false;   // the coopmat kernel instead of the scalar one (on Intel, attention-fa-cm-intel)
        bool intel = false;     // attention-fa-intel (packs its KV group itself)
        // Precision
        bool stagingF16 = false;   // scalar: the shared Q and K / V tiles are f16 (= ggml FLOAT_TYPE)
        bool accF16 = false;       // scalar / intel: f16 O accumulator (intel: oAccDtype())
        bool qkAccF32 = false;     // intel: Q K^T summed in fp32, else fp16 within 32 dims (qkAccDtype())
        // Per-kernel flags
        bool shmemStaging = false;          // stage K / V tiles through shared memory (Q always is)
        uint32_t limitShmem = 0;            // scalar (AMD): unused shared memory, in vec4s, capping occupancy (spec 9)
        bool skipEmptySplits = false;       // cm / scalar: a split with no keys leaves at once (spec 17)
        bool persistentOAcc = false;        // staged cm, f32 O: O stays in coopmat accumulators across tiles (spec 18)
        bool kvWideLoads = false;           // staged cm: f16 K / V tiles load 16 bytes, not 8 (spec 19)
        bool prefetchV = false;             // staged cm, kvWideLoads: V loads issued before GEMM1 (spec 21)
        uint32_t pvDrainParts = 0;          // unstaged cm: P.V drains through s_s in this many head-dim parts (spec 24)
        bool directLoadPaddedDh = false;    // unstaged cm, Dh % 16 != 0: K / V load direct, pad into next row (spec 25)
        uint32_t smallKvVChunks = 0;        // unstaged cm: V chunks per GEMM2 pass; 0 = one per subgroup (spec 28)
        uint32_t stagedPartDims = 0;        // staged cm: head dims per K / V part; 0 = 128 (spec 29)
        // Inputs
        vai::Dtype iDtype = vai::Dtype::None;    // Q
        vai::Dtype kvDtype = vai::Dtype::None;   // K / V
        bool hasKeyCount = false;                // the keys are K / V's first keyCount rows (spec 15)
        uint32_t kvStride = 0;                   // token-major K / V: elements from one row to the next, 0 head-first (spec 26)
        uint32_t kOffset = 0, vOffset = 0;       // token-major K / V: elements to K's and V's first heads (spec 22 / 23)

        bool valid() const { return wgSize != 0; }
        bool operator==(const PipeParamsFA&) const = default;
    };

    struct PipeParamsReduce {
        uint32_t blockSize = 0;         // workgroup threads (spec 0): threadsPerRow, or the Intel reduce's blockSize
        bool skipEmptySplits = false;   // the FA's skipEmptySplits: fold the busy prefix only (spec 2)
        bool intel = false;             // attention-fa-reduce-intel (Intel, or no subgroup arithmetic)

        bool operator==(const PipeParamsReduce&) const = default;
    };

    struct PipeParamsNaive {
        vai::Dtype iDtype = vai::Dtype::None;    // Q
        vai::Dtype kvDtype = vai::Dtype::None;   // K / V

        bool operator==(const PipeParamsNaive&) const = default;
    };

    struct Config {
        uint32_t headDim;
        uint32_t numQHeads;
        uint32_t numKVHeads = numQHeads;   // fewer for GQA
        bool kvHeadFirst = true;           // K / V head-major; false: token-major
        bool ringKeys = false;     // K / V rows keep the last positions, p at row p % rows (a sliding window's)
        std::optional<RopeConfig> ropeCfg;   // Q's rotation; absent: Q is read as it is
        uint32_t kHeadOffset = 0;            // token-major K: heads ahead of K's in a token row
        uint32_t vHeadOffset = 0;            // token-major V: heads ahead of V's in a token row
    } config_;

    // Every path's key tile (fa / cm wgKv, Intel BK) divides it; prepare()
    // checks the tile it picks.
    static constexpr uint32_t kvRingAlign = 256;
    // V rows past the keys a key count's writer zeroes: the Xe3 one-pass kernel reads whole key tiles.
    static constexpr uint32_t kvZeroTail = 64;

    Attention(Config config);
    void prepare() override;
    void run(eva::CommandBuffer cmdBuff) override;
    // Read at dispatch time: rewriting the mask needs no re-recording.
    void setCausalMask(eva::Buffer buffer)
    {
        causalMask = buffer;
    }

    vai::DtypeKnob& qkAccDtype() { return qkAccDtype_; }

    vai::DtypeKnob& oAccDtype() { return oAccDtype_; }

    // The keys are K / V's first keyCount rows, a uint read at dispatch time. Unset, every row is a key.
    void setKeyCount(eva::Buffer buffer) { keyCount_ = buffer; }

    void setPositions(Tensor positions);
    // A push constant, as Rope's: a new width re-records, as the new image size behind it does anyway.
    void setGridWidth(uint32_t width);

    // The ggml kernels' packed-decode push constant: the heads a tile packs, 0
    // when unpacked (the Intel kernel packs on its own and ignores it).
    static uint32_t gqaRatioOf(const PipeParamsFA& t) { return !t.intel && t.tileHeads > 1u ? t.tileHeads : 0u; }

    // Test / bench only: which path prepare() selected.
    bool usingFa() const { return useFa; }
    bool usingCm() const { return useFa && pipeParamsFA.coopmat; }
    bool usingIntel() const { return useFa && pipeParamsFA.intel; }
    bool usingXe3() const { return xe3_; }
    const PipeParamsFA& getPipeParamsFA() const { return pipeParamsFA; }
    uint32_t getSplitKCount() const { return splitKCount; }
    uint32_t getGqaRatio() const { return gqaRatioOf(pipeParamsFA); }

private:
    // The output rows of one forward: what the split-K partials hold and the reduce folds.
    uint32_t outRows() const { return B * Tq_ * config_.numQHeads; }

    // Accumulators of the Intel kernel; the ggml kernels choose their own.
    vai::DtypeKnob qkAccDtype_{ vai::Dtype::Fp16 };   // Q K^T: Fp16 sums 32 head dims in fp16, the rest in fp32
    vai::DtypeKnob oAccDtype_{ vai::Dtype::Fp16 };    // O (P V)

    PipeParamsFA pipeParamsFA;
    PipeParamsReduce pipeParamsReduce;
    PipeParamsNaive pipeParamsNaive;
    bool useFa = false;
    uint32_t B = 0;             // per-forward: sequences the leading axes carry
    uint32_t Tq_ = 0;           // per-forward: query rows
    uint32_t splitKCount = 1;   // KV splits = the grid multiplier
    uint32_t qStride_ = 0;      // elements from one Q token row to the next
    uint32_t kvStride_ = 0;     // elements from one K / V token row to the next (token-major)

    // Xe3 path: three passes over chunks of query rows (see prepare()). A group is one KV head of
    // one sequence with the query heads that share it; a chunk is some heads of the only group, or
    // whole groups run as one batched dispatch.
    bool xe3_ = false;
    uint32_t xe3Keys_ = 0;       // key columns of S: K / V's rows
    uint32_t xe3KeyRows_ = 0;    // xe3Keys_ up to whole 16s: key rows of P and V
    uint32_t xe3Dh16_ = 0;       // headDim up to whole 16s (Q is padded to it when they differ)
    uint32_t xe3PerChunk_ = 0;   // tokens (one group) or groups a chunk of S / P holds
    bool xe3CopyQ_ = false;      // the products read Q's packed, padded copy (xe3Q)
    bool xe3CopyK_ = false;      // ... and K's (xe3Kt)
    bool xe3KInPlaceTm_ = false; // Q K^T reads token-major K in place (no copy), product g = (sequence, KV head)
    // One pass (attention-cm-xe3) in place of the three, where the rows fill the GPU.
    bool xe3OnePass_ = false;
    uint32_t xe3Subgroups_ = 0, xe3KeyTiles_ = 0;   // subgroups a workgroup, 16-key tiles a block
    uint32_t xe3Spans_ = 1;                         // key spans a tile (> 1: a workgroup is one tile)
    eva::ComputePipeline pipeXe3OnePass_;
    eva::DescriptorSet descSetXe3OnePass_;
    Xe3Pick xe3QkPick_ = {}, xe3PvPick_ = {};
    eva::ComputePipeline pipeXe3Prep_, pipeXe3Qk_, pipeXe3Softmax_, pipeXe3Pv_;
    eva::DescriptorSet descSetXe3Prep_, descSetXe3Softmax_;
    std::vector<eva::DescriptorSet> descSetXe3Qk_, descSetXe3Pv_;   // one per chunk: each binds its own rows
};


/////////////////////////////////////////////////////////////////////////////////////////
// Helpers
/////////////////////////////////////////////////////////////////////////////////////////

// Split-K reduce threads per output row: lanes of Dh / 4 columns take the splits round-robin, about 8
// splits per lane, 64 ... 1024.
inline uint32_t reduceThreadsPerRow(uint32_t Dh, uint32_t kCount)
{
    const uint32_t dh4 = Dh / 4u;
    const uint32_t want = std::max(dh4, dh4 * kCount / 8u);
    uint32_t block = 64u;
    while (block < want && block < 1024u)
        block <<= 1u;
    return block;
}

// The tile's shared memory in bytes: one line per shader shared array, in shader order.
inline size_t tileSharedMemoryBytes(const Attention::PipeParamsFA& t, uint32_t Dh)
{
    constexpr size_t vec4 = 16, f16vec4 = 8;   // bytes
    size_t bytes = 0;

    if (t.coopmat)
    {
        const size_t dh4Pad = ((Dh + 15) & ~15u) / 4;                                         // DH4_PAD
        const size_t partDh4 = t.stagedPartDims ? t.stagedPartDims / 4 : 32;                  // KV_PART_DH4
        const size_t kvParts = (t.shmemStaging && dh4Pad > partDh4) ? dh4Pad / partDh4 : 1;   // KV_PARTS
        const size_t dh4Part = dh4Pad / kvParts;                                              // DH4_PART
        const size_t sStride = t.wgRows / 4;                                                  // S_STRIDE = P_STRIDE
        const size_t drainParts = t.shmemStaging ? kvParts : std::max(t.pvDrainParts, 1u);    // DRAIN_PARTS
        const size_t pvStride = dh4Pad / drainParts + 2;                                      // PV_STRIDE
        const size_t ssDrain = std::max(t.wgKv * sStride, t.wgRows * pvStride);               // SS_DRAIN
        const bool smallKv = !t.shmemStaging && dh4Pad == Dh / 4;                             // SMALL_KV
        const size_t numSg = t.wgSize / t.sgSize;                                             // NUM_SG
        const size_t vpChunks = t.smallKvVChunks ? t.smallKvVChunks : numSg;                  // VP_CHUNKS

        bytes += t.wgRows * (dh4Pad + 2) * f16vec4;                           // s_q  [wgRows][Q_STRIDE]
        bytes += t.wgKv * (smallKv ? vpChunks * 4 : dh4Part + 2) * f16vec4;   // s_kv [wgKv][VS_STRIDE | KV_STRIDE]
        bytes += (ssDrain + (t.persistentOAcc ? t.wgRows / 4 : 0)) * vec4;    // s_s  [SS_SIZE]: S^T / P.V drain + corr
        bytes += t.wgKv * sStride * f16vec4;                                  // s_p  [wgKv][P_STRIDE]
    }
    else
    {
        const size_t stride = Dh / 4 + 1;                                                                // SHMEM_STRIDE
        const size_t numSg = t.sgSize ? t.wgSize / t.sgSize : 1;                                         // NUM_SG
        const size_t redEntries = !t.sgSize ? t.wgSize : t.rowGroups == 1 ? numSg * t.dhSplit : numSg;   // RED_ENTRIES
        const size_t element = t.stagingF16 ? f16vec4 : vec4;
        bytes += t.wgRows * stride * element;   // s_q16 | s_q32
        if (t.shmemStaging)
            bytes += t.wgKv * stride * element;                                // s_kv16 | s_kv32
        bytes += redEntries * (sizeof(float) + (t.accF16 ? f16vec4 : vec4));   // s_red + s_redv4h | s_redv4
        bytes += t.limitShmem * vec4;                                          // s_occupancy
    }
    return bytes;
}

// The same for Intel's coopmat kernel (attention-fa-cm-intel), the fixed 16x64 tile: the budget it was
// verified with.
inline size_t intelCoopmatTileSharedMemoryBytes(const Attention::PipeParamsFA& t, uint32_t Dh)
{
    constexpr size_t vec4 = 16, f16vec4 = 8;   // bytes
    const size_t dh4Pad = ((Dh + 15) & ~15u) / 4;
    const bool smallKv = !t.shmemStaging && dh4Pad == Dh / 4;
    const size_t parts = (t.shmemStaging && Dh == 256) ? 2 : 1;   // KV_PARTS
    size_t bytes = 16 * (dh4Pad + 2) * f16vec4;                   // s_q
    bytes += 64 * (smallKv ? 16 : dh4Pad / parts + 2) * f16vec4;   // s_kv
    bytes += (vec4 + f16vec4) * 64 * (16 / 4);                     // s_s / s_p
    bytes += 16 * (dh4Pad + 2) * f16vec4;                          // s_pv
    return bytes;
}

// Whether the tile fits the device's shared memory, laid out as the kernel the device runs.
inline bool tileFitsSharedMemory(const Attention::PipeParamsFA& t, uint32_t Dh, eva::Device device)
{
    const bool intelCoopmat = device.vendorID() == eva::VENDOR_ID::INTEL && t.coopmat;
    const size_t bytes = intelCoopmat ? intelCoopmatTileSharedMemoryBytes(t, Dh) : tileSharedMemoryBytes(t, Dh);
    return bytes <= device.maxComputeSharedMemorySize();
}

// 16x16x16 f16 x f16 at subgroup scope with both f32 and f16 accumulators, as upstream requires
// (coopmat_support_16x16x16_f16acc); the kernel accumulates S and P.V in f32.
inline bool supportsCoopmat16Shapes(eva::Device device)
{
    if (!device.supportsCooperativeMatrix())
        return false;
    bool f32Acc = false, f16Acc = false;
    for (const auto& p : device.cooperativeMatrixProperties())
        if (p.M == 16 && p.N == 16 && p.K == 16 &&
            p.aType == eva::COMPONENT_TYPE::FLOAT16 && p.bType == eva::COMPONENT_TYPE::FLOAT16 &&
            p.scope == eva::SCOPE::SUBGROUP)
        {
            if (p.cType == eva::COMPONENT_TYPE::FLOAT32 && p.resultType == eva::COMPONENT_TYPE::FLOAT32)
                f32Acc = true;
            if (p.cType == eva::COMPONENT_TYPE::FLOAT16 && p.resultType == eva::COMPONENT_TYPE::FLOAT16)
                f16Acc = true;
        }
    return f32Acc && f16Acc;
}

// = ggml d_split: at most the subgroup size, 8, and the largest power of two dividing Dh/4.
inline uint32_t scalarDhSplit(uint32_t Dh, uint32_t sg)
{
    uint32_t lsb = Dh & (~Dh + 1u);
    return std::min(std::min(sg, 8u), lsb / 4u);
}


/////////////////////////////////////////////////////////////////////////////////////////
// FA tile selection shared by the vendors: the coopmat and scalar tiles, the split count
/////////////////////////////////////////////////////////////////////////////////////////

// The coopmat kernel's fixed 16x64 tile (= ggml get_fa_tuning_params_coopmat1
// minus the vendor lines).
inline Attention::PipeParamsFA coopmatFlashAttentionTile(uint32_t Dh, uint32_t nRows, bool staging, eva::Device device)
{
    if (nRows <= 1u && Dh <= 256u)
        return {};   // scalar wins single rows; past Dh 256 this tile is the only FA tile

    if (!supportsCoopmat16Shapes(device))
        return {};

    uint32_t sg = device.subgroupSize();
    if (sg < 16u || (sg & (sg - 1u)) != 0u || 64u % sg != 0u)
        return {};

    Attention::PipeParamsFA t = { .wgSize = 4u * sg,
                                  .sgSize = sg,
                                  .wgRows = 16u,
                                  .wgKv = 64u,
                                  .dhSplit = 1u,
                                  .rowGroups = 4u,
                                  .coopmat = true,
                                  .shmemStaging = staging };
    t.accF16 = false;   // O in f32 (llama.cpp cm1: f16)

    if (!tileFitsSharedMemory(t, Dh, device))
        return {};

    return t;
}

// = ggml get_fa_tuning_params_scalar minus the vendor lines: the scalar tile's
// geometry from the vendor's subgroup size, row-split bound and no-subgroup flag.
inline Attention::PipeParamsFA scalarFlashAttentionDefaultTile(uint32_t Dh, uint32_t nRows, uint32_t nKv, uint32_t sg,
                                                               uint32_t rowSplitMaxDh, bool noSubgroups)
{
    // rowGroups: only for large batch + large head size.
    uint32_t rowGroups = (nRows < 4u || Dh <= rowSplitMaxDh) ? 1u : 4u;

    // 2 or 4 subgroups per workgroup.
    uint32_t wgSize = (sg > 32u && (nRows < 4u || Dh < (rowGroups == 1u ? 128u : 64u)))
                    ? sg * 2u : sg * 4u;

    // wgRows/wgKv; Dh&8 = head size not a multiple of 16.
    bool reduceRows = ((Dh & 8u) != 0u) || nKv < 1024u || noSubgroups;
    uint32_t wgRows, wgKv;
    if (nRows == 1u)
    {
        wgRows = 1u;
        wgKv = 64u;
    }
    else
    {
        if (rowGroups == 1u) wgRows = (nRows == 2u) ? 2u : ((nRows <= 4u || reduceRows) ? 4u : 8u);
        else                 wgRows = (nRows <= 4u) ? 4u : ((nRows <= 8u || reduceRows) ? 8u : 16u);
        wgKv = ((Dh & 8u) != 0u) ? 64u : 32u;
    }

    Attention::PipeParamsFA t = { .wgSize = wgSize,
                                  .sgSize = noSubgroups ? 0u : sg,
                                  .wgRows = wgRows,
                                  .wgKv = wgKv,
                                  .dhSplit = scalarDhSplit(Dh, sg),
                                  .rowGroups = rowGroups };
    return t;
}

// The scalar kernel's tile from the vendor's default tile and flags: the
// kernel's structural checks, then the shared-memory gate (halve wgRows once,
// then give up).
inline Attention::PipeParamsFA scalarFlashAttentionTile(Attention::PipeParamsFA t, uint32_t Dh, eva::Device device)
{
    if (t.sgSize != 0u && t.rowGroups > 1u && t.wgSize != t.rowGroups * t.sgSize) return {};
    if (t.wgRows % t.rowGroups != 0u) return {};
    uint32_t colsPerStep = t.wgSize / t.dhSplit / t.rowGroups;
    if (colsPerStep == 0u || t.wgKv % colsPerStep != 0u) return {};
    if ((Dh / 4u) % t.dhSplit != 0u)
        return {};

    if (!tileFitsSharedMemory(t, Dh, device))
    {
        if (t.wgRows < 2u || (t.wgRows / 2u) % t.rowGroups != 0u) return {};
        t.wgRows /= 2u;
        if (!tileFitsSharedMemory(t, Dh, device))
            return {};
    }
    return t;
}

// = the split_k block of ggml_vk_flash_attn: ~2 workgroups per shader core.
// ggml sizes the splits from the KV length; vai records once, so the count
// comes from occupancy and the kernel cuts the keys it reaches by it.
inline uint32_t occupancyFlashAttentionSplitK(uint32_t totalWgs, uint32_t cores)
{
    if (cores == 0)
        cores = 16;   // ggml's placeholder when unreported
    if (totalWgs == 0 || totalWgs >= cores * 2)
        return 1;
    return std::max(1u, cores * 2 / totalWgs);
}

// The occupancy count for a tile: a small unpacked cm grid over many more keys than rows aims at 4
// workgroups per core, not 2.
inline uint32_t tileOccupancySplitK(uint32_t totalWgs, uint32_t nKv, uint32_t Tq, const Attention::PipeParamsFA& t,
                                    uint32_t cores)
{
    const uint32_t k = occupancyFlashAttentionSplitK(totalWgs, cores);
    if (t.coopmat && t.tileHeads == 1u && k <= 2u && nKv >= 8u * Tq)
        return occupancyFlashAttentionSplitK(totalWgs, cores * 2u);
    return k;
}

// The most splits that can hold keys: the wgKv blocks of the rows a key count reaches (countedRows, else nKv)
// and, with a window, the span + Tq keys a sweep reaches (one more block for the alignment). span is the
// mask's, as prepare() read it.
inline uint32_t reachableSplitK(uint32_t nKv, uint32_t Tq, uint32_t countedRows, uint32_t span, uint32_t wgKv)
{
    uint32_t k = std::max(1u, CEIL_DIV(countedRows > 0 ? countedRows : nKv, wgKv));
    if (span > 0)
        k = std::min(k, CEIL_DIV(span + Tq, wgKv) + 1u);
    return k;
}

// The key tiles one split sweeps when kSplit splits share nKv keys: the kernels' splitSpan, in wgKv tiles.
inline uint32_t splitSpanTiles(uint32_t nKv, uint32_t kSplit, uint32_t wgKv)
{
    return CEIL_DIV(CEIL_DIV(nKv, std::max(1u, kSplit)), wgKv);
}

// skipEmptySplits from 4 splits, for decode (Tq <= 8), a small reduce or half-empty splits.
inline bool skipEmptySplitsFor(const Attention::PipeParamsFA& t, uint32_t Dh, uint32_t Tq, uint32_t nKv,
                               uint32_t kSplit, uint32_t rows)
{
    const uint32_t span = splitSpanTiles(nKv, kSplit, t.wgKv) * t.wgKv;   // keys per split
    const uint32_t busy = std::min(kSplit, CEIL_DIV(nKv, std::max(1u, span)));
    const uint32_t reduceSize =
        rows * CEIL_DIV(Dh, t.sgSize ? t.sgSize : 32u);   // rows x head-dim blocks the reduce folds
    return kSplit >= 4u && (Tq <= 8u || reduceSize <= 2048u || 2u * (kSplit - busy) >= kSplit);
}


/////////////////////////////////////////////////////////////////////////////////////////
// NVIDIA
/////////////////////////////////////////////////////////////////////////////////////////

inline Attention::PipeParamsFA nvFlashAttentionTile(uint32_t Dh, uint32_t nRows, uint32_t nKv, eva::Device device)
{
    // Turing: scalar, as upstream (the cm1 FA shader miscompiles there).
    if (device.architectureID() != eva::Architecture::NVIDIA_TURING)
    {
        Attention::PipeParamsFA t = coopmatFlashAttentionTile(Dh, nRows, /*staging*/ true, device);
        if (t.valid())
            return t;
    }

    // Past Dh 256 only the staged coopmat tile fits; none here means the naive path.
    if (Dh > 256u)
        return {};

    const uint32_t sg = device.subgroupSize();
    Attention::PipeParamsFA t = scalarFlashAttentionDefaultTile(Dh, nRows, nKv, sg, 64u, false);
    // = ggml (every Dh < 256) minus Dh < 128: unstaged full-tile loads measured faster at Dh = 64.
    t.shmemStaging = Dh >= 128u && Dh < 256u;
    // f16 staging needs shaderFloat16 (= ggml device->fp16), which eva does not
    // expose: assumed on NVIDIA. TODO (eva): the feature query.
    t.stagingF16 = true;
    t.accF16 = false;   // O in f32: more accurate, and measured faster than ggml's f16 here

    return scalarFlashAttentionTile(t, Dh, device);
}

// The tile's occupancy count, capped at the splits that can hold keys.
inline uint32_t nvFlashAttentionSplitK(
    uint32_t totalWgs, uint32_t nKv, uint32_t Tq, uint32_t countedRows, uint32_t span, const Attention::PipeParamsFA& t,
    eva::Device device)
{
    return std::min(
        tileOccupancySplitK(totalWgs, nKv, Tq, t, device.computeBlockCount()),
        reachableSplitK(nKv, Tq, countedRows, span, t.wgKv));
}

// skipEmptySplits (skipEmptySplitsFor). Staged cm: persistentOAcc for unpacked Dh 64 / 128 / 256 while its
// corr vector fits; kvWideLoads but for packed decode past Dh 128; prefetchV up to Dh 128.
inline void nvFlashAttentionOptions(Attention::PipeParamsFA& t, uint32_t Dh, uint32_t Tq, uint32_t nKv, uint32_t kSplit,
                                    uint32_t rows, eva::Device device)
{
    t.skipEmptySplits = skipEmptySplitsFor(t, Dh, Tq, nKv, kSplit, rows);
    if (t.coopmat && t.shmemStaging)
    {
        const bool persistentDh = Dh <= 128u ? Dh % 16u == 0u : Dh == 256u;
        t.persistentOAcc = t.tileHeads == 1u && persistentDh;
        if (t.persistentOAcc)
            t.persistentOAcc = tileFitsSharedMemory(t, Dh, device);
        t.kvWideLoads = t.tileHeads == 1u || Dh <= 128u;
        t.prefetchV = t.kvWideLoads && Dh <= 128u;
    }
}


/////////////////////////////////////////////////////////////////////////////////////////
// AMD
/////////////////////////////////////////////////////////////////////////////////////////

// cm (= ggml_vk_khr_cooperative_matrix_support): the proprietary and AMDVLK
// drivers over-report the extension, so only RDNA3+ there; RADV as reported.
inline bool amdAllowsCoopmat(eva::Device device)
{
    return (device.driverID() == eva::DRIVER_ID::AMD_PROPRIETARY ||
            device.driverID() == eva::DRIVER_ID::AMD_OPEN_SOURCE)
               ? device.architectureID() == eva::Architecture::AMD_POST_RDNA2
               : true;
}

inline Attention::PipeParamsFA amdFlashAttentionTile(uint32_t Dh, uint32_t nRows, uint32_t nKv, eva::Device device)
{
    const eva::Architecture arch = device.architectureID();
    const bool rdna = arch != eva::Architecture::AMD_GCN;   // = upstream: undetected parts count as RDNA

    // K/V staging only for Dh 256 tiles of 3 to 8 rows (packed decode of KV groups past 2).
    if (amdAllowsCoopmat(device))
    {
        const bool staging = Dh == 256u && nRows > 2u && nRows <= 8u;
        Attention::PipeParamsFA t = coopmatFlashAttentionTile(Dh, nRows, staging, device);
        if (t.valid())
        {
            // Unstaged Dh 128 and 256 drain P.V in two head-dim parts (Dh 256 in four where that saves a wave,
            // see amdFlashAttentionOptions); past Dh 256 in 64-dim parts. s_s then holds one part.
            if ((Dh == 128u || Dh == 256u) && !staging)
                t.pvDrainParts = 2u;
            else if (Dh > 256u)
                t.pvDrainParts = Dh / 64u;
            // Dh off the 16 grid: K / V input tiles load straight from global, the pad past Dh reading the next
            // row (x Q's zero pad). The tile with the last input row stages; the pipeline is robust besides.
            t.directLoadPaddedDh = !staging && Dh % 16u != 0u && device.supportsPipelineRobustness();
            // Shared memory decides how many tiles stay resident (amdResidentTiles): the small K / V buffer
            // holds two V chunks per pass, and a staged tile takes K / V in 64-dim parts.
            if (staging)
                t.stagedPartDims = 64u;
            else
                t.smallKvVChunks = 2u;
            return t;
        }
    }

    // Past Dh 256 only the coopmat tile; none here means the naive path.
    if (Dh > 256u)
        return {};

    // scalar (= ggml get_fa_tuning_params_scalar, AMD branches): wave32 for
    // small batches on RDNA, only where the device can pin it.
    uint32_t sg = device.subgroupSize();
    if (rdna && nRows < 4u && device.minSubgroupSize() <= 32u)
        sg = 32u;

    // = upstream row_split_max_hsk: non-UMA RDNA raises the bound to 128 past 8 rows.
    uint32_t rowSplitMaxDh = 64u;
    if (rdna && device.deviceType() != eva::DEVICE_TYPE::INTEGRATED_GPU)
        rowSplitMaxDh = (nRows <= 8u) ? 64u : 128u;

    Attention::PipeParamsFA t = scalarFlashAttentionDefaultTile(Dh, nRows, nKv, sg, rowSplitMaxDh, false);
    t.shmemStaging = false;   // = ggml: staging is NVIDIA-only

    // Occupancy limiter (= ggml's RDNA2 / GCN values). ggml applies the RDNA
    // branch to all of RDNA; vai keeps RDNA3+ out: measured harmful there.
    if (device.maxComputeSharedMemorySize() == 65536u)
    {
        if (rdna && arch != eva::Architecture::AMD_POST_RDNA2 && nRows >= 64u && Dh <= 128u)
            t.limitShmem = (Dh <= 64u ? 26u : 30u) * 1024u / 4u / 4u;
        else if (!rdna && nRows <= 8u && Dh >= 256u)
            t.limitShmem = (nRows < 4u ? 14u : 26u) * 1024u / 4u / 4u;
    }
    t.stagingF16 = true;   // shaderFloat16 assumed, as on NVIDIA
    // O in f32 except where ggml's f16 measured faster (RDNA3+ small-batch, big-head decode); the f16
    // exchange is uvec2-packed, so no subgroup-extended-types gate.
    t.accF16 = arch == eva::Architecture::AMD_POST_RDNA2 && nRows <= 8u && Dh >= 128u;

    return scalarFlashAttentionTile(t, Dh, device);
}

// Tiles resident at once, bound by LDS: a CU's 64 KB. (A driver that packs a WGP's 128 KB may hold one more
// per WGP; this count holds either way.) drainParts > 0 counts the tile with that P.V drain instead of its own.
inline uint32_t amdResidentTiles(Attention::PipeParamsFA t, uint32_t Dh, eva::Device device, uint32_t drainParts = 0u)
{
    if (drainParts)
        t.pvDrainParts = drainParts;
    const uint32_t cus = device.computeBlockCount() ? device.computeBlockCount() : 16u;
    const uint32_t bytes =
        (uint32_t(tileSharedMemoryBytes(t, Dh)) + 1023u) & ~1023u;   // LDS is allocated in 1 KB granules
    return std::max(1u, cus * (65536u / bytes));   // a lone CU still holds a tile: the callers divide by this
}

// Coopmat: the splits fill the resident tiles less one, capped at the splits that can hold keys. Scalar: the occupancy count.
inline uint32_t amdFlashAttentionSplitK(
    uint32_t totalWgs, uint32_t nKv, uint32_t Tq, uint32_t countedRows, uint32_t span, uint32_t Dh,
    const Attention::PipeParamsFA& t, eva::Device device)
{
    const uint32_t cus = device.computeBlockCount() ? device.computeBlockCount() : 16u;
    uint32_t k = occupancyFlashAttentionSplitK(totalWgs, cus);
    if (t.coopmat)
    {
        const uint32_t resident = amdResidentTiles(t, Dh, device, (Dh == 256u && t.pvDrainParts == 2u) ? 4u : 0u);
        k = std::max(1u, (resident > 1u ? resident - 1u : resident) / std::max(1u, totalWgs));
        if (t.tileHeads == 1u && countedRows == 0u && CEIL_DIV(nKv, t.wgKv) < 8u)
            k = 1u;
    }
    return std::min(k, reachableSplitK(nKv, Tq, countedRows, span, t.wgKv));
}

// skipEmptySplits (skipEmptySplitsFor); kvWideLoads on the staged tiles (Dh 256); no persistentOAcc / prefetchV.
inline void amdFlashAttentionOptions(Attention::PipeParamsFA& t, uint32_t Dh, uint32_t Tq, uint32_t nKv,
                                     uint32_t kSplit, uint32_t rows, uint32_t totalWgs, eva::Device device)
{
    // Unpacked cm sweeps of 2+ key tiles per split run in wave32 (4 x 32 lanes); shorter sweeps and packed
    // decode keep wave64.
    const uint32_t splitTiles = splitSpanTiles(nKv, kSplit, t.wgKv);
    if (t.coopmat && t.tileHeads == 1u && t.sgSize > 32u && device.minSubgroupSize() <= 32u && splitTiles >= 2u)
    {
        t.sgSize = 32u;
        t.wgSize = 4u * 32u;
    }
    t.skipEmptySplits = skipEmptySplitsFor(t, Dh, Tq, nKv, kSplit, rows);
    t.kvWideLoads = t.coopmat && t.shmemStaging;
    // Dh 256: four drain parts where they leave fewer waves of the grid's busy tiles than two. (At Dh 128
    // four parts would not be a multiple of the subgroups' chunks.)
    if (t.pvDrainParts == 2u && Dh == 256u)
    {
        const uint32_t wgs = totalWgs * kSplit;
        if (CEIL_DIV(wgs, amdResidentTiles(t, Dh, device, 4u)) < CEIL_DIV(wgs, amdResidentTiles(t, Dh, device)))
            t.pvDrainParts = 4u;
    }
}


/////////////////////////////////////////////////////////////////////////////////////////
// Intel
/////////////////////////////////////////////////////////////////////////////////////////

// Intel kernel (attention-fa-intel) for Intel parts the coopmat path leaves
// out: a 16-row tile of tileTokens tokens x the KV group's heads, subgroups of
// 16 taking 8 keys each, at most 22 KB of shared memory. The KV group has to
// fit the tile and its rows to fill it (Tq x groupSize >= 16). Otherwise the
// ggml kernels: cm on Xe2 / Xe3, else the scalar tile.
// Xe3 takes the Intel kernel too: its matrix engine serves the three-pass path
// (prepare()'s xe3_), and where that does not apply this kernel runs pi0.5's
// attention in half the time of the coopmat one (121 ms against 240 ms an
// inference on an Arc B390), with 128 threads up to Dh 127.
inline Attention::PipeParamsFA intelFlashAttentionTile(uint32_t Dh, uint32_t nRows, uint32_t nKv, uint32_t groupSize,
                                                       uint32_t Tq, eva::Device device)
{
    const bool xe2Plus = device.architectureID() == eva::Architecture::INTEL_XE2 ||
                         device.architectureID() == eva::Architecture::INTEL_XE3;

    const bool xe3 = device.architectureID() == eva::Architecture::INTEL_XE3;
    if ((!xe2Plus || xe3) && device.supportsSubgroupExtendedTypes() && groupSize <= 16u && Tq * groupSize >= 16u)
    {
        const uint32_t wgSize = Dh <= (xe3 ? 127u : 64u) ? 128u : 256u;
        Attention::PipeParamsFA t = {
            .wgSize = wgSize, .sgSize = 16u, .wgRows = 16u, .wgKv = wgSize / 2u, .dhSplit = 1u, .rowGroups = 1u
        };
        t.intel = true;
        t.tileTokens = 16u / groupSize;   // accumulators: qkAccDtype() / oAccDtype(), applied by prepare()
        t.tileHeads = groupSize;
        return t;
    }

    // Vendor screen for the cm kernel (ggml_vk_khr_cooperative_matrix_support
    // port): Intel runs it on Xe2 / Xe3 only. No K/V staging.
    if (xe2Plus)
    {
        Attention::PipeParamsFA t = coopmatFlashAttentionTile(Dh, nRows, /*staging*/ false, device);
        if (t.valid())
            return t;
    }

    // Intel: don't force a subgroup size (upstream disable_subgroups); sg=32
    // feeds the wgSize/dhSplit formulas, the pipeline gets sgSize = 0 and the
    // kernel's shared-tree epilogue flavor.
    Attention::PipeParamsFA t = scalarFlashAttentionDefaultTile(Dh, nRows, nKv, /*sg*/ 32u, 64u, /*noSubgroups*/ true);
    t.shmemStaging = false;   // = ggml: staging is NVIDIA-only
    // f16 staging needs the shaderFloat16 feature (= ggml device->fp16); eva
    // doesn't expose it, so Intel is taken as having it.
    // TODO (eva): shaderFloat16 + storageBuffer16BitAccess feature queries
    //             (= ggml fp16_compute / fp16_storage)
    t.stagingF16 = true;
    t.accF16 = false;   // O accumulates in fp32

    return scalarFlashAttentionTile(t, Dh, device);
}

// Split-K for the Intel kernel: the keys split into enough spans to fill every
// Xe core, which holds 128 hardware threads (16 EUs x 8) = 128 / (wgSize / 16)
// workgroups, but no more spans than the keys a recording can reach have
// blocks: the rows a key count reaches, or without one this dispatch's own keys.
// The ggml kernels take the occupancy count, with pre-Xe2 cores counted double
// (ggml's Alchemist multiplier; not applied to the placeholder).
inline uint32_t intelFlashAttentionSplitK(
    uint32_t totalWgs, uint32_t nKv, uint32_t countedRows, const Attention::PipeParamsFA& t, eva::Device device)
{
    if (t.intel)
    {
        const uint32_t target = device.computeBlockCount() * 128u / (t.wgSize / 16u);
        if (nKv == 0 || totalWgs == 0 || totalWgs >= target)
            return 1;
        const uint32_t keys = countedRows > 0 ? countedRows : nKv;
        return std::min(CEIL_DIV(target, totalWgs), CEIL_DIV(keys, t.wgKv));
    }
    uint32_t cores = device.computeBlockCount();
    if (cores != 0 && device.architectureID() != eva::Architecture::INTEL_XE2 &&
        device.architectureID() != eva::Architecture::INTEL_XE3)
        cores *= 2;
    return occupancyFlashAttentionSplitK(totalWgs, cores);
}


/////////////////////////////////////////////////////////////////////////////////////////
// Other vendors (Qualcomm, software, unknown): ggml's default branches
/////////////////////////////////////////////////////////////////////////////////////////

// cm as reported, then ggml's default scalar branches with fp32 staging.
inline Attention::PipeParamsFA otherFlashAttentionTile(uint32_t Dh, uint32_t nRows, uint32_t nKv, eva::Device device)
{
    Attention::PipeParamsFA t = coopmatFlashAttentionTile(Dh, nRows, /*staging*/ false, device);
    if (t.valid())
        return t;

    const uint32_t sg = device.subgroupSize();
    t = scalarFlashAttentionDefaultTile(Dh, nRows, nKv, sg, 64u, false);
    t.shmemStaging = false;
    t.stagingF16 = false;   // shaderFloat16 unknown: fp32 staging
    t.accF16 = false;

    return scalarFlashAttentionTile(t, Dh, device);
}


/////////////////////////////////////////////////////////////////////////////////////////
// FA kernel, tile, split count and options: the vendor decides
/////////////////////////////////////////////////////////////////////////////////////////

inline Attention::PipeParamsFA selectFlashAttentionTile(uint32_t Dh, uint32_t nRows, uint32_t nKv, uint32_t groupSize,
                                                        uint32_t Tq, eva::Device device)
{
    switch (device.vendorID())
    {
    case eva::VENDOR_ID::NVIDIA:
        return nvFlashAttentionTile(Dh, nRows, nKv, device);
    case eva::VENDOR_ID::AMD:
        return amdFlashAttentionTile(Dh, nRows, nKv, device);
    case eva::VENDOR_ID::INTEL:
        return intelFlashAttentionTile(Dh, nRows, nKv, groupSize, Tq, device);
    default:
        return otherFlashAttentionTile(Dh, nRows, nKv, device);
    }
}

inline uint32_t selectFlashAttentionSplitK(
    uint32_t totalWgs, uint32_t nKv, uint32_t Tq, uint32_t countedRows, uint32_t span, uint32_t Dh,
    const Attention::PipeParamsFA& t, eva::Device device)
{
    // ggml's occupancy count but for Intel; NVIDIA and AMD cap it at the blocks the keys can reach.
    switch (device.vendorID())
    {
    case eva::VENDOR_ID::INTEL:
        return intelFlashAttentionSplitK(totalWgs, nKv, countedRows, t, device);
    case eva::VENDOR_ID::NVIDIA:
        return nvFlashAttentionSplitK(totalWgs, nKv, Tq, countedRows, span, t, device);
    case eva::VENDOR_ID::AMD:
        return amdFlashAttentionSplitK(totalWgs, nKv, Tq, countedRows, span, Dh, t, device);
    default:
        return occupancyFlashAttentionSplitK(totalWgs, device.computeBlockCount());
    }
}

// The kernel options the vendor turns on (none elsewhere). rows: the output rows the reduce folds; totalWgs: the
// grid's workgroups per split.
inline void selectFlashAttentionOptions(Attention::PipeParamsFA& t, uint32_t Dh, uint32_t Tq, uint32_t nKv,
                                        uint32_t kSplit, uint32_t rows, uint32_t totalWgs, eva::Device device)
{
    switch (device.vendorID())
    {
    case eva::VENDOR_ID::NVIDIA:
        nvFlashAttentionOptions(t, Dh, Tq, nKv, kSplit, rows, device);
        break;
    case eva::VENDOR_ID::AMD:
        amdFlashAttentionOptions(t, Dh, Tq, nKv, kSplit, rows, totalWgs, device);
        break;
    default:
        break;
    }
    // Without subgroup arithmetic the reduce is attention-fa-reduce-intel, which folds every split.
    if (!device.supportsSubgroupArithmetic())
        t.skipEmptySplits = false;
}

// The split-K reduce the device runs. attention-fa-reduce folds with subgroup arithmetic: one workgroup per
// row, sized for the split count (reduceThreadsPerRow), over the busy prefix with skipEmptySplits. Intel keeps the
// kernel its paths were verified with (attention-fa-reduce-intel), and a device without subgroup arithmetic
// takes it too (it uses none): blockSize threads, the subgroup size (32 when not forced), per head-dim block
// of a row, every split folded.
inline Attention::PipeParamsReduce selectFlashAttentionReduce(const Attention::PipeParamsFA& t, uint32_t Dh,
                                                              uint32_t kSplit, eva::Device device)
{
    if (device.vendorID() == eva::VENDOR_ID::INTEL || !device.supportsSubgroupArithmetic())
    {
        VAI_ASSERT(!t.skipEmptySplits && "Attention: attention-fa-reduce-intel folds every split's acc");
        return { .blockSize = t.sgSize ? t.sgSize : 32u, .intel = true };
    }
    return { .blockSize = reduceThreadsPerRow(Dh, kSplit), .skipEmptySplits = t.skipEmptySplits };
}


/////////////////////////////////////////////////////////////////////////////////////////
// FA or naive: the first decision
/////////////////////////////////////////////////////////////////////////////////////////

inline bool supportsFlashAttention(uint32_t Dh, eva::Device device)
{
    // Dh the FA kernels address: multiples of 8 (= ggml), 16..256. Past that (a VAE mid-block, Dh 512)
    // only the coopmat kernel goes: staged in 128-dim head parts on NVIDIA after Turing, unstaged with a
    // partial P.V drain on AMD where cm is allowed; the naive kernel takes the rest.
    if (Dh > 256u)
        return Dh % 128u == 0u && Dh <= 512u &&
               ((device.vendorID() == eva::VENDOR_ID::NVIDIA &&
                 device.architectureID() != eva::Architecture::NVIDIA_TURING &&
                 coopmatFlashAttentionTile(Dh, 16u, /*staging*/ true, device).valid()) ||
                (device.vendorID() == eva::VENDOR_ID::AMD && amdAllowsCoopmat(device) &&
                 coopmatFlashAttentionTile(Dh, 16u, /*staging*/ false, device).valid()));

    if (Dh % 8u != 0u || Dh < 16u)
        return false;

    // The subgroup-forced flavors need a sane subgroup size.
    const uint32_t sg = device.subgroupSize();
    if (sg < 8u || (sg & (sg - 1u)) != 0u)
        return false;

    // The smallest scalar tile (one row, no staging) must fit shared memory.
    const Attention::PipeParamsFA minTile = {
        .wgSize = 64u, .sgSize = 0u, .wgRows = 1u, .wgKv = 64u, .dhSplit = 1u, .rowGroups = 1u
    };

    return tileFitsSharedMemory(minTile, Dh, device);
}


inline Attention::Attention(Config config)
: config_(config)
{
    addSlot("out0");
    addSlot("Q");
    addSlot("K");
    addSlot("V");
    addSlot("partialO");   // split-K partials, assigned when kCount > 1
    addSlot("partialML");
    addSlot("xe3Kt");   // Xe3 path: K and Q padded (odd head dims), V padded, S / P / 1 / sum of one chunk
    addSlot("xe3V");
    addSlot("xe3S");
    addSlot("xe3P");
    addSlot("xe3Q");
    addSlot("xe3L");
    if (config_.ropeCfg)
    {
        addSlot("freqs");
        addSlot("turnedQ");   // the naive and Xe3 paths: Q turned by rope
        if (config_.ropeCfg->posType == RopePosType::MRoPE)
            addSlot("positions");
        (*this)["freqs"] =
            Tensor({ config_.headDim / 2 }, Dtype::Fp32).setFloats(ropeFrequencies(*config_.ropeCfg, config_.headDim));
    }

    Hkv = config_.numKVHeads;
    VAI_ASSERT(config_.numQHeads % Hkv == 0);
    groupSize_ = config_.numQHeads / Hkv;   // a leading batch axis scales both sides alike
}

// The recording binds the positions' buffer and checks them against Tq, so a change to either re-records.
// One without a buffer is set before the first forward, which records anyway.
inline void Attention::setPositions(Tensor positions)
{
    Tensor& current = (*this)["positions"];
    if (current.gpuBufferBound() && positions.gpuBufferBound() &&
        (current.buffer().buffer != positions.buffer().buffer || current.baseOffset() != positions.baseOffset() ||
         current.shape() != positions.shape()))
        ownedNet_->invalidateCommandBuffer();
    current = std::move(positions);
}

inline void Attention::setGridWidth(uint32_t width)
{
    if (width == gridWidth_)
        return;
    gridWidth_ = width;
    ownedNet_->invalidateCommandBuffer();
}

inline void Attention::prepare()
{
    const Dtype oDtype = (oDtype_ == Dtype::None) ? oDefaultDtype() : oDtype_;
    const Tensor& Q = (*this)["Q"];
    const Tensor& K = (*this)["K"];
    const Tensor& V = (*this)["V"];

    // Axes ahead of the last three are more sequences, as a Linear's leading
    // axes are more rows.
    VAI_ASSERT(Q.validShape() && K.validShape() && V.validShape());
    VAI_ASSERT(K.shape() == V.shape() && K.dtype() == V.dtype());
    VAI_ASSERT(!config_.ringKeys || keyCount_);
    const auto& qShape = Q.shape();
    const auto& kvShape = K.shape();
    VAI_ASSERT(qShape.size() >= 3 && kvShape.size() >= 3);
    VAI_ASSERT(qShape.back() == config_.headDim && kvShape.back() == config_.headDim);
    const uint32_t qHeads = qShape[qShape.size() - 2];
    const uint32_t kvHeads = config_.kvHeadFirst ? Hkv : kvShape[kvShape.size() - 2];
    VAI_ASSERT(qHeads >= config_.numQHeads);
    if (config_.kvHeadFirst)
        VAI_ASSERT(kvShape[kvShape.size() - 3] == Hkv && config_.kHeadOffset == 0 && config_.vHeadOffset == 0);
    else
        VAI_ASSERT(config_.kHeadOffset + Hkv <= kvHeads && config_.vHeadOffset + Hkv <= kvHeads);
    qStride_ = qHeads * config_.headDim;
    kvStride_ = kvHeads * config_.headDim;

    const uint32_t kvRows = kvShape[kvShape.size() - (config_.kvHeadFirst ? 2 : 3)];
    kvRows_ = kvRows;
    // The rows a key count reaches, 0 without one: the tuning's bound on the keys a recording can see.
    const uint32_t countedRows = keyCount_ ? kvRows : 0u;

    const Dtype iDtype = Q.dtype();
    const Dtype kvDtype = K.dtype();
    // Intel keeps the tuning it was verified with, and its coopmat tiles the kernel too (attention-fa-cm-intel).
    const bool intelKernels = device().vendorID() == eva::VENDOR_ID::INTEL;

    B = outerSize(qShape, 3);
    VAI_ASSERT(outerSize(kvShape, 3) == B);
    // One count per dispatch: counted sequences cannot sit at different positions.
    VAI_ASSERT(B == 1 || !keyCount_);

    const uint32_t Tq = qShape[qShape.size() - 3];
    Tq_ = Tq;
    // The keys as the host sees them at recording time. A key count's writer (e.g. CacheManager) adds its
    // rows on the GPU before this node runs: a self-attention adds Tq of them.
    const uint32_t keys = keyCount_ ? *(uint32_t*)keyCount_.map() + Tq : kvRows;
    VAI_ASSERT(keys <= kvRows || config_.ringKeys);

    // Q's RoPE, the SPEC_ID_ROPE_* constants of every kernel that reads Q (3: no rotation).
    const auto& rope = config_.ropeCfg;
    const uint32_t ropePosType = rope ? uint32_t(rope->posType) : 3u;
    const auto ropeSection = rope ? rope->mropeSection : std::array<uint32_t, 3>{};
    const uint32_t ropeTileSize = rope ? rope->tileSize : 1u;
    if (rope && rope->posType == RopePosType::MRoPE)
        VAI_ASSERT((*this)["positions"].isShapeOf(Tq, 3) && (*this)["positions"].dtype() == Dtype::Fp32);
    if (rope && rope->posType == RopePosType::Grid2D)
    {
        VAI_ASSERT(gridWidth_ > 0 && "Attention: setGridWidth() was never called");
        VAI_ASSERT(Tq % gridWidth_ == 0 && gridWidth_ % ropeTileSize == 0 && (Tq / gridWidth_) % ropeTileSize == 0);
    }

    // FA or naive first; on the FA side the GQA packing, then the vendor's tile.
    // Tuning depends on (Tq, KV): the pipeline is re-requested on change. nKv counts the keys
    // the dispatch holds, for the tuning alone: a ring keeps the last rows positions
    // (Intel's tuning counts them as it did).
    const uint32_t Dh = config_.headDim;
    const uint32_t nKv = config_.ringKeys && !intelKernels ? std::min(keys, kvRows) : keys;
    // Xe3 on the fork's 2D block loads: Q K^T and P V run on the Linear kernel (linear-cm-xe3) with a
    // softmax pass between them, fp16 throughout. Every size is K / V's rows, so the recording holds while
    // a key count moves. With one: one sequence, one KV head, no ring. Without one: any sequences and heads,
    // each KV head a product of a batched dispatch.
    xe3_ =
        device().vendorID() == eva::VENDOR_ID::INTEL && device().architectureID() == eva::Architecture::INTEL_XE3 &&
        ggmlCoopmatShape(device()).valid() && intelBlock2dDriver() && iDtype == Dtype::Fp16 && kvDtype == Dtype::Fp16 &&
        Dh >= 16u && Dh % 4u == 0u && groupSize_ * Tq >= 64u &&
        (keyCount_ ? (B == 1u && Hkv == 1u && !config_.ringKeys) : kvRows >= 16u);
    if (xe3_)
    {
        const uint32_t Hq = config_.numQHeads, groups = B * Hkv, groupRows = groupSize_ * Tq;
        // Q's rows hold its heads alone: the projection's own, or turned (turnedQ is packed).
        const bool qPacked = rope || qHeads == Hq;

        // One pass (attention-cm-xe3): a subgroup sweeps the keys of its 8 rows in registers. From 256
        // tiles on they fill the GPU by themselves. Below that the kernel can split a tile's keys over
        // the subgroups of a workgroup (key spans) and fold them in shared memory, but the three passes
        // measured faster there (pi0.5's action expert, 50 tiles: 0.98 ms a step against 1.10 ms with 5
        // spans), so small grids keep them. xe3SpansOnSmallGrids = true runs every grid in one pass.
        // Its 8 rows load at one stride: one head a group, or one KV head with Q packed. The three
        // passes copy Q for any other.
        constexpr bool xe3SpansOnSmallGrids = false;
        const uint32_t tiles = groups * CEIL_DIV(groupRows, 8u);
        xe3OnePass_ = (tiles >= 256u || xe3SpansOnSmallGrids) && (groupSize_ == 1u || (Hkv == 1u && qPacked));
        if (xe3OnePass_)
        {
            // A subgroup holds the O tiles (Dh / 16) and a block's S tiles together: 2 key tiles beside
            // more than 8 O tiles, 4 beside fewer.
            const uint32_t oTiles = CEIL_DIV(Dh, 16u);
            xe3KeyTiles_ = oTiles > 8u ? 2u : 4u;
            // Key spans: 64 keys a span or more, the spans' O rows in fp16 within the shared memory (16 *
            // 16 bytes an O tile a span), and no more spans than threads an EU holds of this kernel (5 with
            // more than 8 O tiles, 8 with fewer): past that a workgroup's subgroups measured slower.
            const uint32_t spanLimit = std::min(
                { kvRows / 64u,
                  uint32_t(device().maxComputeSharedMemorySize() / (oTiles * 256u + 64u)),
                  oTiles > 8u ? 5u : 8u });
            xe3Spans_ = tiles >= 256u ? 1u : std::clamp(CEIL_DIV(256u, tiles), 1u, std::max(1u, spanLimit));
            xe3Subgroups_ = xe3Spans_ > 1u ? xe3Spans_ : 8u;
            // clang-format off
            pipeXe3OnePass_ = pipelinePool().request("attention-cm-xe3", {
                eva::constant_id<0>(16u * xe3Subgroups_),      // wgSize
                eva::constant_id<1>(CEIL_DIV(Dh, 16u)),        // dh steps and O tiles
                eva::constant_id<2>(xe3KeyTiles_),             // 16-key tiles a block
                eva::constant_id<3>(uint32_t(bool(keyCount_))), // hasKeyCount
                eva::constant_id<4>(xe3Spans_),                // key spans a tile
                eva::constant_id<11>(uint32_t(config_.kvHeadFirst)),
                eva::constant_id<SPEC_ID_DTYPE_O>(oDtype)
            }, {
                .requiredSubgroupSize = 16,
            });
            // clang-format on
            if (!descSetXe3OnePass_)
                descSetXe3OnePass_ = gVaiDestSetPool(pipeXe3OnePass_.descSetLayout(0));
        }
        xe3Keys_ = kvRows;
        xe3KeyRows_ = ROUNDUP(xe3Keys_, 16u);
        xe3Dh16_ = ROUNDUP(Dh, 16u);
        const bool padQ = xe3Dh16_ != Dh;
        // The products read Q's rows in place where one group's lie packed, (token, head), and Dh is whole
        // 16s; K's where a group's rows lie [key, Dh], whole 16s too. Else prep copies them so.
        xe3CopyQ_ = padQ || groups > 1u || !qPacked;
        xe3CopyK_ = padQ;
        // Token-major K, read in place: each product's group is a sequence's KV head, its rows kvStride apart.
        xe3KInPlaceTm_ = !xe3CopyK_ && !config_.kvHeadFirst;
        const uint32_t ldv = xe3WeightPitch(Dh);
        // Chunks whose S stays about 8 MB, so S and P stay in the cache between the passes: a chunk counts
        // tokens of the one group (a token's Hq rows each) or groups.
        const uint64_t sBudget = 8ull << 20;
        const uint32_t units = groups == 1u ? Tq : groups;
        const uint32_t productRows = groups == 1u ? Hq : groupRows;   // rows of what a chunk counts
        xe3PerChunk_ = std::clamp(uint32_t(sBudget / (uint64_t(productRows) * xe3KeyRows_ * 4u)), 1u, units);
        const uint32_t chunkRows = xe3PerChunk_ * productRows;
        const uint32_t chunks = CEIL_DIV(units, xe3PerChunk_);
        const uint32_t gemmRows = groups == 1u ? chunkRows : groupRows;   // M of one product
        xe3QkPick_ = xe3LinearPick(gemmRows, xe3Dh16_, xe3KeyRows_, false);
        xe3PvPick_ = xe3LinearPick(gemmRows, xe3KeyRows_, Dh, false);

        auto gemm = [&](const Xe3Pick& k, Dtype out, uint32_t oPerm) {   // oPerm: the P V product, else Q K^T
            // clang-format off
            return pipelinePool().request("linear-cm-xe3", {
                eva::constant_id<0>(16u * k.sgM * k.sgN),   // wgSize
                eva::constant_id<1>(k.sgM),
                eva::constant_id<2>(k.sgN),
                eva::constant_id<3>(k.uM),
                eva::constant_id<4>(k.uN),
                eva::constant_id<5>(k.kUnroll),
                eva::constant_id<6>(k.order),
                eva::constant_id<7>(k.prefetch),            // pf
                eva::constant_id<8>(k.prefetch),            // bar (with pf)
                eva::constant_id<9>(0u),                    // skew
                eva::constant_id<10>(0u),                   // smod
                eva::constant_id<11>(oPerm),                // token-major O
                eva::constant_id<12>(1u),                   // z = a product
                eva::constant_id<13>(oPerm),                // rows scaled by the softmax pass's 1 / sum
                eva::constant_id<14>(1u - oPerm),           // Q K^T: K as it lies, [key, Dh], loaded transposed
                eva::constant_id<17>(oPerm == 0u && xe3KInPlaceTm_ ? Dh : 0u),                     // wGroupCols
                eva::constant_id<18>(oPerm == 0u && xe3KInPlaceTm_ ? config_.kHeadOffset * Dh : 0u),   // wColOff
                eva::constant_id<SPEC_ID_DTYPE_O>(out)
            }, {
                .requiredSubgroupSize = 16,
            });
            // clang-format on
        };
        pipeXe3Qk_ = gemm(xe3QkPick_, Dtype::Fp32, 0u);
        pipeXe3Pv_ = gemm(xe3PvPick_, oDtype, 1u);
        pipeXe3Prep_ = pipelinePool().request(
            "attention-prep-xe3",
            { eva::constant_id<0>(uint32_t(bool(keyCount_))),
              eva::constant_id<1>(uint32_t(xe3CopyQ_)),
              eva::constant_id<2>(uint32_t(xe3CopyK_)),
              eva::constant_id<11>(uint32_t(config_.kvHeadFirst)) });
        // A lane keeps its quads of a row in registers between the softmax's two sweeps, up to 32 of them
        // (2048 keys): one read of S a row in place of two.
        const uint32_t held = CEIL_DIV(xe3KeyRows_, 64u) <= 32u ? CEIL_DIV(xe3KeyRows_, 64u) : 0u;
        pipeXe3Softmax_ = pipelinePool().request(
            "attention-softmax-xe3",
            { eva::constant_id<0>(uint32_t(bool(keyCount_))), eva::constant_id<1>(held) },
            { .requiredSubgroupSize = 16 });
        if (!descSetXe3Prep_)
        {
            descSetXe3Prep_ = gVaiDestSetPool(pipeXe3Prep_.descSetLayout(0));
            descSetXe3Softmax_ = gVaiDestSetPool(pipeXe3Softmax_.descSetLayout(0));
        }
        while (descSetXe3Qk_.size() < chunks)
        {
            descSetXe3Qk_.push_back(gVaiDestSetPool(pipeXe3Qk_.descSetLayout(0)));
            descSetXe3Pv_.push_back(gVaiDestSetPool(pipeXe3Pv_.descSetLayout(0)));
        }

        const bool three = !xe3OnePass_;   // the one pass keeps everything in registers
        (*this)["xe3Kt"] = three && xe3CopyK_ ? Tensor({ groups, xe3KeyRows_, xe3Dh16_ }, Dtype::Fp16) : Tensor();
        (*this)["xe3V"] = three ? Tensor({ groups, xe3KeyRows_, ldv }, Dtype::Fp16) : Tensor();
        (*this)["xe3S"] = three ? Tensor({ chunkRows, xe3KeyRows_ }, Dtype::Fp32) : Tensor();
        (*this)["xe3P"] = three ? Tensor({ chunkRows, xe3KeyRows_ }, Dtype::Fp16) : Tensor();
        (*this)["xe3L"] = three ? Tensor({ chunkRows }, Dtype::Fp32) : Tensor();
        (*this)["xe3Q"] = three && xe3CopyQ_ ? Tensor({ groups * groupRows, xe3Dh16_ }, Dtype::Fp16) : Tensor();
    }

    useFa = !xe3_ && supportsFlashAttention(Dh, device());

    if (useFa)
    {
        auto tune = [&](uint32_t nRows) { return selectFlashAttentionTile(Dh, nRows, nKv, groupSize_, Tq, device()); };

        // GQA-packed decode (= ggml ggml_vk_flash_attn): one KV group's heads share a
        // tile when the vendor's largest tile (the 512-row probe) holds them.
        uint32_t packed = (Tq <= 8u && groupSize_ > 1u && groupSize_ <= tune(512u).wgRows) ? groupSize_ : 0u;

        PipeParamsFA t = tune(packed ? groupSize_ : Tq);    // = ggml: N is promoted before tuning
        if (packed && (t.intel || t.wgRows < groupSize_))   // Intel packs itself; a halved tile cannot hold the group
        {
            packed = 0;
            t = tune(Tq);
        }
        VAI_ASSERT(t.valid() && "Attention: supportsFlashAttention() passed but the vendor tuner returned no tile");
        // A key tile that does not divide the ring would wrap it: kvRingAlign is stale.
        VAI_ASSERT(!config_.ringKeys || kvRows % t.wgKv == 0);

        // What one workgroup covers: the ggml kernels take wgRows tokens of one
        // head, or one token of a KV group's heads when packed; the Intel kernel
        // set its own, and its accumulators are the node's setting.
        if (!t.intel)
        {
            t.tileTokens = packed ? 1u : t.wgRows;
            t.tileHeads = packed ? groupSize_ : 1u;
        }
        else
        {
            t.qkAccF32 = qkAccDtype_ == Dtype::Fp32;
            t.accF16 = oAccDtype_ == Dtype::Fp16;
        }
        t.iDtype = iDtype;
        t.kvDtype = kvDtype;
        t.hasKeyCount = bool(keyCount_);
        t.kvStride = config_.kvHeadFirst ? 0u : kvStride_;
        t.kOffset = config_.kvHeadFirst ? 0u : config_.kHeadOffset * Dh;
        t.vOffset = config_.kvHeadFirst ? 0u : config_.vHeadOffset * Dh;

        // The split count is fixed here for the recording: from the grid, the rows a key count reaches and
        // the keys this prepare() sees (nKv). The kernel places the spans from the live count.
        // The mask's span as this prepare() sees it bounds the keys a sweep reaches: a hint for the
        // split count alone (the kernels read the live mask).
        const uint32_t span = causalMask ? ((const CausalMask*)causalMask.map())->span : 0u;
        const uint32_t totalWgs = B * CEIL_DIV(Tq, t.tileTokens) * (config_.numQHeads / t.tileHeads);
        const uint32_t rows = outRows();
        const uint32_t kSplit = selectFlashAttentionSplitK(totalWgs, nKv, Tq, countedRows, span, Dh, t, device());
        selectFlashAttentionOptions(t, Dh, Tq, nKv, kSplit, rows, totalWgs, device());

        // Spec constants carry the tuning: re-request only when it changes.
        if (!pipeFA || t != pipeParamsFA)
        {
            pipeParamsFA = t;

            // clang-format off
            if (t.intel)
                pipeFA = pipelinePool().request("attention-fa-intel", {
                    eva::constant_id<0>(t.wgSize),
                    eva::constant_id<1>(t.tileTokens),
                    eva::constant_id<3>(Dh),
                    eva::constant_id<4>(uint32_t(t.qkAccF32)),
                    eva::constant_id<10>(uint32_t(t.accF16)),
                    eva::constant_id<11>(uint32_t(config_.kvHeadFirst)),         // kvHeadFirst
                    eva::constant_id<12>(uint32_t(config_.ringKeys)),          // ringKeys
                    eva::constant_id<13>(iDtype),                              // dtypeI (Q)
                    eva::constant_id<14>(kvDtype),                             // dtypeKV (K / V)
                    eva::constant_id<15>(uint32_t(t.hasKeyCount)),             // hasKeyCount
                    eva::constant_id<26>(t.kvStride),                          // kvStrideSpec (token-major K / V)
                    eva::constant_id<22>(t.kOffset),                           // kOffsetSpec
                    eva::constant_id<23>(t.vOffset),                           // vOffsetSpec
                    eva::constant_id<SPEC_ID_ROPE_POS_TYPE>(ropePosType),      // Q's RoPE
                    eva::constant_id<SPEC_ID_ROPE_SECTION_H>(ropeSection[1]),
                    eva::constant_id<SPEC_ID_ROPE_SECTION_W>(ropeSection[2]),
                    eva::constant_id<SPEC_ID_ROPE_TILE_SIZE>(ropeTileSize),
                    eva::constant_id<SPEC_ID_DTYPE_O>(oDtype)
                }, { .requiredSubgroupSize = t.sgSize });
            else if (intelKernels && t.coopmat)   // Intel's coopmat kernel, as verified there
                pipeFA = pipelinePool().request("attention-fa-cm-intel", {
                    eva::constant_id<0>(t.wgSize),
                    eva::constant_id<1>(t.wgRows),
                    eva::constant_id<2>(t.wgKv),
                    eva::constant_id<3>(Dh),
                    eva::constant_id<6>(t.sgSize),
                    eva::constant_id<7>(uint32_t(t.shmemStaging)),
                    eva::constant_id<10>(uint32_t(t.accF16)),
                    eva::constant_id<11>(uint32_t(config_.kvHeadFirst)),         // kvHeadFirst
                    eva::constant_id<12>(uint32_t(config_.ringKeys)),          // ringKeys
                    eva::constant_id<13>(iDtype),                              // dtypeI (Q)
                    eva::constant_id<14>(kvDtype),                             // dtypeKV (K / V)
                    eva::constant_id<15>(uint32_t(t.hasKeyCount)),             // hasKeyCount
                    eva::constant_id<26>(t.kvStride),                          // kvStrideSpec (token-major K / V)
                    eva::constant_id<22>(t.kOffset),                           // kOffsetSpec
                    eva::constant_id<23>(t.vOffset),                           // vOffsetSpec
                    eva::constant_id<SPEC_ID_ROPE_POS_TYPE>(ropePosType),      // Q's RoPE
                    eva::constant_id<SPEC_ID_ROPE_SECTION_H>(ropeSection[1]),
                    eva::constant_id<SPEC_ID_ROPE_SECTION_W>(ropeSection[2]),
                    eva::constant_id<SPEC_ID_ROPE_TILE_SIZE>(ropeTileSize),
                    eva::constant_id<SPEC_ID_DTYPE_O>(oDtype)
                }, { .requiredSubgroupSize = t.sgSize });
            else
                pipeFA = pipelinePool().request(t.coopmat ? "attention-fa-cm" : "attention-fa", {
                    eva::constant_id<0>(t.wgSize),
                    eva::constant_id<1>(t.wgRows),
                    eva::constant_id<2>(t.wgKv),
                    eva::constant_id<3>(Dh),
                    eva::constant_id<4>(t.dhSplit),
                    eva::constant_id<5>(t.rowGroups),
                    eva::constant_id<6>(t.sgSize),
                    eva::constant_id<7>(uint32_t(t.shmemStaging)),
                    eva::constant_id<8>(uint32_t(t.stagingF16)),               // scalar only
                    eva::constant_id<9>(t.limitShmem),                         // scalar only
                    eva::constant_id<10>(uint32_t(t.accF16)),
                    eva::constant_id<11>(uint32_t(config_.kvHeadFirst)),         // kvHeadFirst
                    eva::constant_id<12>(uint32_t(config_.ringKeys)),          // ringKeys
                    eva::constant_id<13>(iDtype),                              // dtypeI (Q)
                    eva::constant_id<15>(uint32_t(t.hasKeyCount)),             // hasKeyCount
                    eva::constant_id<26>(t.kvStride),                          // kvStrideSpec (token-major K / V)
                    eva::constant_id<22>(t.kOffset),                           // kOffsetSpec
                    eva::constant_id<23>(t.vOffset),                           // vOffsetSpec
                    eva::constant_id<16>(kvDtype),                             // dtypeKV (K / V)
                    eva::constant_id<17>(uint32_t(t.skipEmptySplits)),         // skipEmptySplits
                    eva::constant_id<18>(uint32_t(t.persistentOAcc)),          // persistentOAcc (cm only)
                    eva::constant_id<19>(uint32_t(t.kvWideLoads)),             // kvWideLoads (cm only)
                    eva::constant_id<21>(uint32_t(t.prefetchV)),               // prefetchV (cm only)
                    eva::constant_id<24>(t.pvDrainParts),                      // pvDrainParts (cm only)
                    eva::constant_id<25>(uint32_t(t.directLoadPaddedDh)),      // directLoadPaddedDh (cm only)
                    eva::constant_id<28>(t.smallKvVChunks),                    // smallKvVChunks (cm only)
                    eva::constant_id<29>(t.stagedPartDims),                    // stagedPartDims (cm only)
                    eva::constant_id<SPEC_ID_ROPE_POS_TYPE>(ropePosType),      // Q's RoPE
                    eva::constant_id<SPEC_ID_ROPE_SECTION_H>(ropeSection[1]),
                    eva::constant_id<SPEC_ID_ROPE_SECTION_W>(ropeSection[2]),
                    eva::constant_id<SPEC_ID_ROPE_TILE_SIZE>(ropeTileSize),
                    eva::constant_id<SPEC_ID_DTYPE_O>(oDtype)
                }, {
                    .requiredSubgroupSize = t.sgSize,   // 0 = not forced
                    .robustBufferAccess = t.directLoadPaddedDh,
                });
            // clang-format on

            if (!descSetFA)
                descSetFA = gVaiDestSetPool(pipeFA.descSetLayout(0));
        }

        splitKCount = kSplit;
        if (splitKCount > 1)
        {
            (*this)["partialO"] = Tensor({ rows, splitKCount, Dh }, Dtype::Fp32);
            (*this)["partialML"] = Tensor({ rows, splitKCount, 2 }, Dtype::Fp32);
            // The vendor's reduce (selectFlashAttentionReduce), re-requested when its block size changes:
            // a stale smaller block would leave head-dim columns unreduced.
            const PipeParamsReduce r = selectFlashAttentionReduce(t, Dh, splitKCount, device());
            if (!pipeReduce || r != pipeParamsReduce)
            {
                pipeParamsReduce = r;
                // clang-format off
                if (r.intel)
                    pipeReduce = pipelinePool().request("attention-fa-reduce-intel", {
                        eva::constant_id<0>(r.blockSize),
                        eva::constant_id<SPEC_ID_DTYPE_O>(oDtype)
                    });
                else
                    pipeReduce = pipelinePool().request("attention-fa-reduce", {
                        eva::constant_id<0>(r.blockSize),
                        eva::constant_id<2>(uint32_t(r.skipEmptySplits)),
                        eva::constant_id<SPEC_ID_DTYPE_O>(oDtype)
                    });
                // clang-format on
                if (!descSetReduce)
                    descSetReduce = gVaiDestSetPool(pipeReduce.descSetLayout(0));
            }
        }
    }

    const PipeParamsNaive n = { .iDtype = iDtype, .kvDtype = K.dtype() };
    if (!useFa && !xe3_ && (!pipeNaive || n != pipeParamsNaive))
    {
        pipeParamsNaive = n;
        // clang-format off
        pipeNaive = pipelinePool().request("attention", {
            eva::constant_id<0>(uint32_t(config_.ringKeys)),   // ringKeys
            eva::constant_id<1>(iDtype),                       // dtypeI (Q)
            eva::constant_id<3>(uint32_t(bool(keyCount_))),     // hasKeyCount
            eva::constant_id<4>(K.dtype()),                    // dtypeKV
            eva::constant_id<11>(uint32_t(config_.kvHeadFirst)), // kvHeadFirst
            eva::constant_id<SPEC_ID_DTYPE_O>(oDtype)
        });
        // clang-format on

        if (!descSetNaive)
            descSetNaive = gVaiDestSetPool(pipeNaive.descSetLayout(0));
    }

    // The naive and Xe3 paths read Q per key: Q turns once, ahead of them.
    const bool turnQ = rope && !useFa;
    if (turnQ)
    {
        // clang-format off
        pipeRopeQ_ = pipelinePool().request("rope", {
            eva::constant_id<SPEC_ID_DTYPE_I>(iDtype),           // dtypeI (Q)
            eva::constant_id<SPEC_ID_DTYPE_O>(iDtype),           // dtypeO (turnedQ)
            eva::constant_id<SPEC_ID_ROPE_POS_TYPE>(ropePosType),
            eva::constant_id<SPEC_ID_ROPE_SECTION_H>(ropeSection[1]),
            eva::constant_id<SPEC_ID_ROPE_SECTION_W>(ropeSection[2]),
            eva::constant_id<SPEC_ID_ROPE_TILE_SIZE>(ropeTileSize),
            eva::constant_id<0>(uint32_t(bool(keyCount_))),      // hasPosBase: the key count
            eva::constant_id<1>(1u)                              // tokenMajor
        });
        // clang-format on
        if (!descSetRopeQ_)
            descSetRopeQ_ = gVaiDestSetPool(pipeRopeQ_.descSetLayout(0));
    }

    // Token-major [..., Tq, Hq, Dh] (the FA kernels' store layout): the merge to
    // [..., Tq, Hq*Dh] is a reshape. Leading axes come back as they went in. turnedQ
    // is Q's heads alone, packed alike.
    std::vector<uint32_t> outShape = qShape;
    outShape[outShape.size() - 2] = config_.numQHeads;
    if (rope)
        (*this)["turnedQ"] = turnQ ? Tensor(outShape, iDtype) : Tensor();
    (*this)["out0"] = Tensor(outShape, oDtype);
}

inline void Attention::run(eva::CommandBuffer cmdBuff)
{
    auto O = (*this)["out0"].buffer();
    auto Q = (*this)["Q"].buffer();
    auto K = (*this)["K"].buffer();
    auto V = (*this)["V"].buffer();
    const bool mrope = config_.ropeCfg && config_.ropeCfg->posType == RopePosType::MRoPE;
    auto freqs = config_.ropeCfg ? (*this)["freqs"].buffer() : eva::Buffer();
    auto positions = mrope ? (*this)["positions"].buffer() : eva::Buffer();
    // Q's token rows apart (turnedQ packs its heads), and the token-major K / V's first heads.
    uint32_t qStride = qStride_;
    const uint32_t kOffset = config_.kHeadOffset * config_.headDim, vOffset = config_.vHeadOffset * config_.headDim;

    if (config_.ropeCfg && !useFa)
    {
        auto turnedQ = (*this)["turnedQ"].buffer();
        const uint32_t Dh = config_.headDim, Hq = config_.numQHeads;
        // Query t sits at keys - Tq + t: the key count (posBase) or kvRows, less Tq.
        struct
        {
            uint32_t H, Tq, Dh, gridW;
            int32_t posOffset;
            uint32_t seqHeads, iStride;
        } constants = { B * Hq, Tq_, Dh, gridWidth_, int32_t(keyCount_ ? 0u : kvRows_) - int32_t(Tq_), Hq, qStride_ };
        descSetRopeQ_.write({ turnedQ, Q, keyCount_, freqs, positions });
        cmdBuff.bindPipeline(pipeRopeQ_)
            .bindDescSets({ descSetRopeQ_ })
            .setPushConstants(0, sizeof(constants), &constants)
            .dispatch2(Dh / 2, Tq_, B * Hq)
            .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / turnedQ / eva::SYNC_SCOPE::COMPUTE_READ);
        Q = turnedQ;
        qStride = Hq * Dh;
    }

    if (xe3_ && xe3OnePass_)
    {
        const uint32_t Dh = config_.headDim, groups = B * Hkv, groupRows = groupSize_ * Tq_;
        const auto computeToCompute = eva::SYNC_SCOPE::COMPUTE_WRITE / eva::SYNC_SCOPE::COMPUTE_READ;

        const uint32_t tiles = groups * CEIL_DIV(groupRows, 8u);
        const uint32_t wgs = xe3Spans_ > 1u ? tiles : CEIL_DIV(tiles, xe3Subgroups_);
        const uint32_t gy = CEIL_DIV(wgs, device().maxComputeWorkGroupCount()[0]), gx = CEIL_DIV(wgs, gy);
        struct
        {
            uint32_t Dh, Hq, groupSize, Tq, kvRows, groups;
            float scale;
            uint32_t gridX, qStride, kvStride, kOffset, vOffset;
        } consts = {
            Dh, config_.numQHeads, groupSize_, Tq_,     kvRows_, groups, 1.0f / std::sqrt(float(Dh)),
            gx, qStride,           kvStride_,  kOffset, vOffset
        };
        descSetXe3OnePass_.write({ O, Q, K, V, keyCount_, causalMask });
        cmdBuff.bindPipeline(pipeXe3OnePass_)
            .bindDescSets({ descSetXe3OnePass_ })
            .setPushConstants(0, sizeof(consts), &consts)
            .dispatch(gx, gy, 1)
            .barrier(computeToCompute);
        return;
    }

    if (xe3_)
    {
        const uint32_t Dh = config_.headDim, dh16 = xe3Dh16_, Hq = config_.numQHeads;
        const uint32_t groups = B * Hkv, groupRows = groupSize_ * Tq_;
        const uint32_t ldv = xe3WeightPitch(Dh);
        auto Kp = xe3CopyK_ ? (*this)["xe3Kt"].buffer() : eva::Buffer();
        auto Vp = (*this)["xe3V"].buffer();
        auto S = (*this)["xe3S"].buffer();
        auto P = (*this)["xe3P"].buffer();
        auto L = (*this)["xe3L"].buffer();
        auto Qp = xe3CopyQ_ ? (*this)["xe3Q"].buffer() : eva::Buffer();
        const auto computeToCompute = eva::SYNC_SCOPE::COMPUTE_WRITE / eva::SYNC_SCOPE::COMPUTE_READ;

        // The keys of this dispatch, laid out for both products, and the copies of Q / K they read.
        const uint32_t prepConsts[] = {
            Dh / 4u,    dh16 / 4u, kvRows_,      xe3KeyRows_,    ldv / 4u,     groupRows,   Tq_,
            groupSize_, Hkv,       qStride / 4u, kvStride_ / 4u, kOffset / 4u, vOffset / 4u
        };
        descSetXe3Prep_.write({ Kp, Vp, K, V, keyCount_, Qp, Q });
        cmdBuff.bindPipeline(pipeXe3Prep_)
            .bindDescSets({ descSetXe3Prep_ })
            .setPushConstants(0, sizeof(prepConsts), prepConsts)
            .dispatch(CEIL_DIV(dh16 / 4u, 16u), std::max(xe3KeyRows_, xe3CopyQ_ ? groupRows : 0u), groups)
            .barrier(computeToCompute);

        descSetXe3Softmax_.write({ P, S, keyCount_, causalMask, L });
        auto grid = [](const Xe3Pick& k, uint32_t M, uint32_t N, uint32_t& gx, uint32_t& gy) {
            const uint32_t tilesM = CEIL_DIV(M, k.sgM * k.uM * 8u), tilesN = CEIL_DIV(N, k.sgN * k.uN * 16u);
            gx = k.order == 0u ? tilesN : tilesM;
            gy = k.order == 0u ? tilesM : tilesN;
        };
        const uint32_t maxX = device().maxComputeWorkGroupCount()[0];
        const uint32_t units = groups == 1u ? Tq_ : groups;   // what a chunk counts: tokens, or groups
        const uint64_t qPitch = xe3CopyQ_ ? dh16 : Dh;
        for (uint32_t u0 = 0, chunk = 0; u0 < units; u0 += xe3PerChunk_, ++chunk)
        {
            const uint32_t count = std::min(xe3PerChunk_, units - u0);
            // One group: `count` of its tokens, (token, head) rows, as one product. Else `count` groups, a
            // product each.
            const uint32_t products = groups == 1u ? 1u : count;
            const uint32_t t0 = groups == 1u ? u0 : 0u, g0 = groups == 1u ? 0u : u0;
            const uint32_t M = groups == 1u ? count * Hq : groupRows, rows = products * M;
            const uint64_t row0 = groups == 1u ? uint64_t(t0) * Hq : uint64_t(g0) * groupRows;
            uint32_t gx, gy;

            // S = Q K^T against every key row. K is read where it lies, or the padded copy.
            const uint32_t kRows = xe3CopyK_ ? xe3KeyRows_ : kvRows_;   // of one group
            auto kSrc = xe3CopyK_ ? Kp : K;
            // N is the key rows up to whole 16s: the columns past the keys hold nothing the softmax reads.
            const uint32_t qkConsts[] = {
                M, xe3KeyRows_, dh16, dh16, uint32_t(qPitch), xe3KInPlaceTm_ ? kvStride_ : dh16, 0u, 0u, 0u,
                xe3KInPlaceTm_ ? Hkv : 1u, xe3KInPlaceTm_ ? g0 : 0u, M, xe3KInPlaceTm_ ? kvRows_ : kRows
            };
            descSetXe3Qk_[chunk].write(
                { S,
                  (xe3CopyQ_ ? Qp : Q)(row0 * qPitch * 2u, uint64_t(rows) * qPitch * 2u),
                  xe3KInPlaceTm_ ? K : kSrc(uint64_t(g0) * kRows * dh16 * 2u, uint64_t(products) * kRows * dh16 * 2u),
                  L,
                  L,
                  L,
                  L });   // 4 / 5 / 6: Linear's bias / shift / scale, unread here
            grid(xe3QkPick_, M, xe3KeyRows_, gx, gy);
            cmdBuff.bindPipeline(pipeXe3Qk_)
                .bindDescSets({ descSetXe3Qk_[chunk] })
                .setPushConstants(0, sizeof(qkConsts), qkConsts)
                .dispatch(gx, gy, products)
                .barrier(computeToCompute);

            // P = softmax over the keys each query may read.
            const uint32_t smY = CEIL_DIV(rows, maxX), smX = CEIL_DIV(rows, smY);
            struct
            {
                uint32_t M, Tq, kvRows, ld;
                float scale;
                uint32_t gridX, productRows, perToken, t0;
            } smConsts = {
                rows, Tq_, kvRows_, xe3KeyRows_, 1.0f / std::sqrt(float(Dh)), smX, M, groups == 1u ? Hq : groupSize_, t0
            };
            cmdBuff.bindPipeline(pipeXe3Softmax_)
                .bindDescSets({ descSetXe3Softmax_ })
                .setPushConstants(0, sizeof(smConsts), &smConsts)
                .dispatch(smX, smY, 1)
                .barrier(computeToCompute);

            // O = P V, stored [sequence, token, head].
            const uint32_t pvConsts[] = {
                M, Dh, xe3KeyRows_, xe3KeyRows_, xe3KeyRows_, ldv, Tq_, Hq, t0, Hkv, g0, M, xe3KeyRows_
            };
            descSetXe3Pv_[chunk].write(
                { O,
                  P,
                  Vp(uint64_t(g0) * xe3KeyRows_ * ldv * 2u, uint64_t(products) * xe3KeyRows_ * ldv * 2u),
                  L,
                  L,
                  L,
                  L });
            grid(xe3PvPick_, M, Dh, gx, gy);
            cmdBuff.bindPipeline(pipeXe3Pv_)
                .bindDescSets({ descSetXe3Pv_[chunk] })
                .setPushConstants(0, sizeof(pvConsts), pvConsts)
                .dispatch(gx, gy, products)
                .barrier(computeToCompute);
        }
        return;
    }

    // Bindings: 0 O, 1 Q, 2 K, 3 V, 4 keyCount (null without one), then the causal mask at 5 (naive) or 7
    // (FA, after the split-K partials), and on FA Q's RoPE freqs and positions at 8 / 9 (null when unread).
    if (useFa)
    {
        struct {
            uint32_t Dh, Hq, groupSize, Tq, kvRows, gqaRatio, kCount;
            float scale;
            uint32_t gridW, qStride, kvStride, kOffset, vOffset;
        } faConsts = {
            config_.headDim, config_.numQHeads,
            groupSize_,      Tq_,
            kvRows_,         gqaRatioOf(pipeParamsFA),
            splitKCount,     1.0f / std::sqrt(float(config_.headDim)),
            gridWidth_,      qStride,
            kvStride_,       kOffset,
            vOffset
        };

        // One workgroup per (tileTokens tokens x tileHeads heads); split-K multiplies x.
        // Unused partial bindings take O (= ggml's fully-bound trick).
        const PipeParamsFA& p = pipeParamsFA;
        bool split = splitKCount > 1;
        auto PO  = split ? (*this)["partialO"].buffer()  : O;
        auto PML = split ? (*this)["partialML"].buffer() : O;

        descSetFA.write({ O, Q, K, V, keyCount_, PO, PML, causalMask, freqs, positions });
        cmdBuff.bindPipeline(pipeFA)
            .bindDescSets({ descSetFA })
            .setPushConstants(0, sizeof(faConsts), &faConsts)
            .dispatch(CEIL_DIV(Tq_, p.tileTokens) * splitKCount, config_.numQHeads / p.tileHeads, B)
            .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / eva::SYNC_SCOPE::COMPUTE_READ);

        if (split)
        {
            struct { uint32_t Dh, kCount; } reduceConsts = { config_.headDim, splitKCount };

            descSetReduce.write({ O, PO, PML });
            cmdBuff.bindPipeline(pipeReduce)
                .bindDescSets({ descSetReduce })
                .setPushConstants(0, sizeof(reduceConsts), &reduceConsts)
                // One workgroup per output row; the Intel reduce splits the head dim across y.
                .dispatch(
                    outRows(), pipeParamsReduce.intel ? CEIL_DIV(config_.headDim, pipeParamsReduce.blockSize) : 1u, 1)
                .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / O / eva::SYNC_SCOPE::COMPUTE_READ);
        }
    }
    else
    {
        struct
        {
            uint32_t Dh, Hq, groupSize, Tq, kvRows;
            float scale;
            uint32_t qStride, kvStride, kOffset, vOffset;
        } constants = {
            config_.headDim, config_.numQHeads, groupSize_, Tq_,    kvRows_, 1.0f / std::sqrt(float(config_.headDim)),
            qStride,         kvStride_,         kOffset,    vOffset
        };

        descSetNaive.write({ O, Q, K, V, keyCount_, causalMask });
        cmdBuff.bindPipeline(pipeNaive)
            .bindDescSets({ descSetNaive })
            .setPushConstants(0, sizeof(constants), &constants)
            .dispatch2(config_.headDim, Tq_, B * config_.numQHeads)
            .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / eva::SYNC_SCOPE::COMPUTE_READ);
    }
}


}   // namespace vai::node

#endif   // VAI_NODES_ATTENTION_H
