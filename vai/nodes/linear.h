#ifndef VAI_NODES_LINEAR_H
#define VAI_NODES_LINEAR_H

// Linear / fully-connected layer, tile (scalar / coopmat) and slab kernels
// (ports of the ggml/llama.cpp Vulkan mul_mm / mul_mat_vec kernels).
#include "common.h"
#include "linear-tune-table.h"
#include "rope.h"
#include "rms-norm.h"
#include <optional>
#include <bit>
#include <cmath>
#include <cstdlib>

namespace vai::node {


/*=============================================================================
  Linear - O = I · Wᵀ, split between two output decompositions
  Input:  [..., inDim]
  Output: [..., outDim]

  vai naming: O [M, N], I [M, K] (M = flattened batch), W [N, K]
  (N = outDim, K = inDim).

  - slab (M <= 8, linear-slab): a workgroup owns wgN whole columns of O,
    so K is split across its threads and reduced; bias / activation are fused
    in-kernel. See useSlabPath().
  - tile (M > 8): a workgroup owns a wgM x wgN tile. Two kernels share the
    frame, chosen per device in selectLinearTile(): scalar
    (linear-tile, each thread accumulates its own outputs) and
    cooperative-matrix (linear-cm, subgroup MMA tiles; NVIDIA's Fill tiles
    run linear-cm-nv, which masks the K tail per k-block).
  - AMD on RADV : linear-cm-amd for the
    tuned shapes, as a wave32 lane schedule (amdLinearLaneTile) or, on Strix,
    a cooperative schedule with its own load orders (amdLinearTile),
    reading W packed once on the GPU (linear-preshuffle, packWeightAmd).
    Other shapes keep linear-cm, on those chips also M-first or prefetching.
  - Intel (useIntelTile; every M, slab included): linear-tile-intel, a port of
    OpenVINO's fully_connected_gpu_bf_tiled, reading W packed once on the GPU
    (packWeightIntel); its tile choice is intelTileParams(), its split
    intelTileSplitCount().
  - Xe3 (useXe3Cm; every M, slab included): linear-cm-xe3, coopmat loads
    straight from global memory. Runs only on the local Mesa fork started
    with ANV_CMAT_BLOCK2D=1 (tests/linear-tune-intel-cm). fp16 I and W only;
    W is transposed once into [K, N] rows (repackWeightXe3). Its tile, split
    and the rest are xe3LinearTile().
  Everything below applies to every tile kernel:

  The tile params are selected per output shape in prepare(); when a shape
  change selects a different tile, the pipeline is re-requested from the pool.

  Split-K (splitSize option; 0 selects the vendor's rule per shape)
  accumulates partials P[splitCount, M, N] (oDtype) in a temporary buffer
  and folds them in a second pass (linear-reduce); bias / activation / the
  residual live in that reduce pass, unless linear-cm-amd fuses them into an
  unsplit tile.

  O = s · activation(I · Wᵀ + bias) + R      residualOrder AfterActivation
  O = s · activation(I · Wᵀ + bias + R)      residualOrder BeforeActivation

  s is Config::scalarScale (e.g. dt of an Euler step x + dt · v), 1 by default.

  "bias" (its own dtype) is a parameter and "residual" R (oDtype) an input. Each is
  [M, N] or rows that repeat over M: [N], or one image's position table under
  a batch. The "bias" slot always exists; the bias applies only when the
  weight loader filled it.
=============================================================================*/
class Linear : public vai::Node
{
    eva::ComputePipeline pipeTile;
    eva::ComputePipeline pipeSlab;
    eva::ComputePipeline pipeReduce;
    eva::DescriptorSet descSetTile;
    eva::DescriptorSet descSetAmd_;
    eva::DescriptorSet descSetSlab;
    eva::DescriptorSet descSetReduce;

public:
    // The device's coopmat GEMM capability. The reported (M, N, K) maps to
    // vai tile axes as (tN, tM, tK) — ggml feeds coopmat A from the weights,
    // so the coopmat M axis runs along vai's N. valid() = the device allows
    // the cm kernel at all (per-tile gates are coopmatTileUsable's).
    struct CmShape
    {
        uint32_t m = 0, n = 0, k = 0;   // device-reported coopmat shape
        bool accF16 = false;            // the same shape also accumulates in fp16

        bool valid() const { return m != 0; }
    };

    // W as the kernel reads it. Rows is the loader's [N, K]; the others are
    // written once on the GPU by linear-preshuffle (packWeightAmd):
    //   Fragments [N / 16, K / 16, 256]: one 16x16 coopmat fragment per block,
    //             loaded straight from the buffer;
    //   PermuteN  [N / 128, 2, 4, K / 16, 2, 16, 8]: the lane schedule's wave32
    //             fragments, even and odd channels of a 32-channel group apart;
    //   Kn        [K, N, 1]: W transposed (N and K multiples of 64).
    // The values are linear-cm-amd's and linear-preshuffle's weightLayout.
    // Xe3 has its own, written once by linear-pack-xe3 (packWeightXe3):
    //   KnPitch32 [1, K, xe3WeightPitch(N)]: W transposed, its k rows a pitch of
    //             N up to whole 32s apart and zero past N; the leading 1 keeps
    //             the shape apart from Kn's.
    enum class WeightLayout : uint32_t { Rows = 0, Fragments = 1, PermuteN = 2, Kn = 3, KnPitch32 = 4 };

    // Workgroup visit order of linear-cm-amd's lane schedule (its tileOrder):
    // CK's spatially local blocks, N tiles first, or M tiles first.
    enum class LaneOrder : uint32_t { Blocks = 0, NFirst = 1, MFirst = 2 };

    // What linear-cm-amd's lane schedule (laneGemm, wave32) takes beyond the tile
    // geometry.
    struct LaneTile
    {
        uint32_t stages = 1;   // shared-memory copies of I: 0 reads it from the buffer, 2 double-buffers
        LaneOrder order = LaneOrder::Blocks;
        bool packed = true;          // W as PermuteN; false: Rows
        bool fuseResidual = false;   // the kernel adds a full fp16 residual: no reduce pass

        bool operator==(const LaneTile&) const = default;
    };

    // amdLinearLaneTile()'s pick: a workgroup geometry and the kernel that runs
    // it, the lane schedule or (cmSubgroup != 0) linear-cm at that subgroup size.
    struct RadvPick
    {
        // ( wgSize, wgM, wgN, wgK, sgN, stages, order, packed, fuseResidual )
        uint32_t wgSize, wgM, wgN, wgK, sgN, stages;
        LaneOrder order;
        bool packed;
        bool fuseResidual = false;
        uint32_t cmSubgroup = 0;   // linear-cm: order MFirst is its rowMajor
        bool prefetch = false;     // linear-cm: its prefetch loop

        // ( wgSize, wgM, wgN, wgK, sgN, sgSize, mFirst, prefetch )
        static constexpr RadvPick cm(
            uint32_t wgSize, uint32_t wgM, uint32_t wgN, uint32_t wgK, uint32_t sgN, uint32_t sgSize,
            bool mFirst = false, bool prefetch = false)
        {
            RadvPick pick{ wgSize, wgM, wgN, wgK, sgN, 0, mFirst ? LaneOrder::MFirst : LaneOrder::Blocks, false };
            pick.cmSubgroup = sgSize;
            pick.prefetch = prefetch;
            return pick;
        }
    };

    // linear-cm-amd's cooperative schedule (cooperativeGemm) options, its
    // `schedule` bits. They apply on Fragments weights and whole k-blocks.
    enum StrixSchedule : uint32_t {
        SchedulePrefetch = 1,       // load the next k-block's W fragments and I ahead
        ScheduleVectorInput = 2,    // stage I as uvec4 (8 fp16 per slot)
        ScheduleDoubleInput = 4,    // two I stages, alternating per k-block
        ScheduleInputStream = 8,    // stream I through the uvec4 stage, W one slice ahead
        ScheduleInterleave = 512,   // alternate two I fragments over the W fragments
        ScheduleRowCursor = 4096,   // InputStream: one read cursor instead of per-load indices
    };

    // The Strix Point / Halo tile of linear-cm-amd's cooperative schedule: the
    // picked split and order, the weight layout, and the activation the kernel
    // fuses when K is not split. All of it is in the pipeline key.
    struct StrixTile
    {
        uint32_t splits = 0;      // picked split count (0: none, see amdLinearSplitCount)
        uint32_t groupM = 0;      // dispatch order: 0 N tiles first, g groups of g M tiles first
        uint32_t schedule = 0;    // StrixSchedule bits
        uint32_t loadWidth = 0;   // amdStrixLoadWidth()
        WeightLayout weights = WeightLayout::Rows;
        bool fused = false;   // bias / activation / residual / scale in the kernel: no reduce pass
        bool hasBias = false, hasResidual = false;
        uint32_t biasRepeat = 0, residualRepeat = 0, scaleBits = 0;
        vai::Dtype accType = vai::Dtype::None;
        vai::Dtype biasDtype = vai::Dtype::None;
        vai::ActType actType = vai::ActType::None;
        vai::ResidualOrder residualOrder = vai::ResidualOrder::AfterActivation;

        bool operator==(const StrixTile&) const = default;
    };

    // Tile: wgSize threads = (wgM/sgM)*(wgN/sgN) subgroups of sgSize
    // lanes. Scalar path: each subgroup owns a sgM x sgN tile as
    // sgpMIter x sgpNIter pieces of sgpM x sgpN, each lane accumulating a
    // tM x tN register tile per piece. Coopmat path (tK != 0): the piece
    // level vanishes (sgp* = 0) and tN x tM is a subgroup-collective
    // coopmat accumulator tile.
    struct PipeParamsTile {
        uint32_t wgSize;
        uint32_t sgSize;    // scalar: may differ from the real subgroup size; coopmat: must equal it
        uint32_t wgM;       // workgroup tile
        uint32_t wgN;
        uint32_t wgK;       // k elements per workgroup tile
        uint32_t sgM;       // subgroup tile
        uint32_t sgN;
        uint32_t sgpM;      // subgroup tile piece
        uint32_t sgpN;
        uint32_t sgpMIter;  // sgM / sgpM
        uint32_t sgpNIter;  // sgN / sgpN
        uint32_t tM;        // thread tile
        uint32_t tN;
        uint32_t tK = 0;    // coopmat k tile: k depth per coopMatMulAdd (= device coopmat K);
                            // 0 on the scalar path — doubles as the coopmat-tile marker
        std::optional<LaneTile> lane;     // linear-cm-amd, lane schedule (AMD RADV)
        std::optional<StrixTile> strix;   // linear-cm-amd, cooperative schedule (Strix Point / Halo)
        uint32_t laneM = 0;               // lane: M, which that pipeline bakes in
        uint32_t prefetch = 0;            // linear-cm: Strix prefetch; linear-cm-nv: 1 two stages, 2 + interleaved rows
        uint32_t rowMajor = 0;            // 0: N-first tile order; M-first: linear-cm M tile count, linear-cm-nv 1
        bool kTailMasked = false;   // coopmat: linear-cm-nv (K tail masked per k-block)
        bool singleKBlock = false;   // linear-cm-nv: one full block per split
        uint32_t groupM = 0;         // linear-cm-nv, N-first order: bands of this many M tiles
        vai::Dtype iDtype = vai::Dtype::None;
        bool store = false;   // linear-tile / linear-cm: the epilogue in the store (storeInKernel_)

        PipeParamsTile() = default;

        PipeParamsTile(
            uint32_t wgSize,
            uint32_t sgSize,
            uint32_t tN,
            uint32_t tM,
            uint32_t sgpNIter,
            uint32_t sgpMIter,
            uint32_t wgN,
            uint32_t wgK,
            uint32_t sgN
        ) : wgSize(wgSize), sgSize(sgSize), wgN(wgN), wgK(wgK), sgN(sgN)
          , sgpMIter(sgpMIter), sgpNIter(sgpNIter), tM(tM), tN(tN)
        {
            VAI_ASSERT((wgSize * tM * tN * sgpMIter * sgpNIter) % wgN == 0);
            wgM = wgSize * (tM * tN * sgpMIter * sgpNIter) / wgN;

            VAI_ASSERT(sgN % sgpNIter == 0);
            sgpN = sgN / sgpNIter;
            VAI_ASSERT((sgSize * tM * tN) % sgpN == 0);
            sgpM = (sgSize * tM * tN) / sgpN;
            sgM = sgpMIter * sgpM;

            // The subgroups must tile the workgroup tile exactly.
            VAI_ASSERT(wgM % sgM == 0 && wgN % sgN == 0);
            // The thread tiles must tile the subgroup tile piece exactly
            // (with the exact divisions above, this also guarantees
            //  sgSize = (sgpM/tM)*(sgpN/tN) and wgSize = (wgM/sgM)*(wgN/sgN)*sgSize).
            VAI_ASSERT(sgpM % tM == 0 && sgpN % tN == 0);
        }

        bool operator==(const PipeParamsTile&) const = default;
    };

    struct PipeParamsSlab {
        uint32_t M = 0;
        uint32_t wgSize = 0;
        uint32_t biasRepeat = 0;
        uint32_t residualRepeat = 0;
        vai::Dtype iDtype = vai::Dtype::None;

        bool operator==(const PipeParamsSlab&) const = default;
    };

    struct PipeParamsReduce {
        uint32_t biasRepeat = 0;
        uint32_t residualRepeat = 0;
        uint32_t gluBlock = 0;   // > 0: the GLU here (gluBlock_)
        uint32_t wgM = 256;
        uint32_t headDim = 0;     // > 0: head-major O (Config::headDim)
        uint32_t ropeHeads = 0;   // headDim: the heads that take RoPE
        uint32_t norm = 0;        // normalizeOutput(): 1 RMSNorm, wgM its wgSize
        bool normReduce = false, normScale = false, normShift = false, normAligned = false;
        uint32_t normSubgroup = 0;   // the subgroup size the norm pins
        vai::Dtype normDtype = vai::Dtype::None;   // its scale / shift
        vai::Dtype gateDtype = vai::Dtype::None;   // Config::gatedResidual: the gate's

        bool operator==(const PipeParamsReduce&) const = default;
    };

    // Intel scalar path (linear-tile-intel): tileB rows x 32 columns per subgroup.
    struct PipeParamsIntel
    {
        uint32_t tileB = 0;
        uint32_t bandTiles = 0;
        vai::Dtype accDtype = vai::Dtype::None;
        vai::Dtype iDtype = vai::Dtype::None;
        bool store = false;   // the epilogue in the store (storeInKernel_)

        bool operator==(const PipeParamsIntel&) const = default;
    };

    // Xe3 coopmat path (linear-cm-xe3): wgSgM x wgSgN subgroups, each uM x uN
    // accumulator tiles of 8 x 16; kUnroll 16-k steps per trip; pf = prefetch
    // and split barrier on; skew / smod = the M rows of subgroups read k apart.
    struct PipeParamsXe3
    {
        uint32_t wgSgM = 0, wgSgN = 0;
        uint32_t uM = 0, uN = 0;
        uint32_t kUnroll = 0;
        uint32_t order = 0;   // 0: x walks N tiles, 1: x walks M tiles
        uint32_t pf = 0;
        uint32_t skew = 0, smod = 0;
        uint32_t store = 0;    // the epilogue in the store (storeInKernel_; set by prepare(), not by a pick)
        uint32_t accF16 = 0;   // 1: fp16 accumulators (setAccDtype(Fp16); set by prepare(), not by a pick)
        vai::Dtype oDtype = vai::Dtype::None;

        uint32_t tileM() const { return wgSgM * uM * 8u; }
        uint32_t tileN() const { return wgSgN * uN * 16u; }
        bool operator==(const PipeParamsXe3&) const = default;
    };

    // A warptile's workgroup grid over the (M, N) output: workgroup counts
    // per axis, and whether the grid's padding reaches M/2 rows.
    struct TileGrid {
        uint32_t tilesM, tilesN;
        bool smallM;

        TileGrid(uint32_t M, uint32_t N, uint32_t wgM, uint32_t wgN)
        : tilesM(CEIL_DIV(M, wgM)), tilesN(CEIL_DIV(N, wgN))
        , smallM(tilesM * wgM >= M + M / 2u)
        {}

        uint32_t tiles() const { return tilesM * tilesN; }
    };

    struct Config {
        uint32_t inDim;
        uint32_t outDim;

        bool acceptResidual = false;   // input "residual"
        vai::ResidualOrder residualOrder = vai::ResidualOrder::AfterActivation;
        // The activation on the output, or under glu on the gate.
        vai::ActType actType = vai::ActType::None;
        float scalarScale = 1.0f;   // s, right after the activation

        uint32_t splitSize = 0;   // split-K: K length per split (0: the vendor's count per shape)

        // GLU (a gated FFN's first projection): W holds the gate's H rows, then
        // the up's (outDim = 2H), and O [..., H] = activation(gate + b_gate) *
        // (up + b_up). The kernel's store computes it with one split, else the
        // reduce pass does. Takes no residual or scalarScale.
        bool glu = false;

        // Head-major O (headDim > 0; no GLU, residual or scale): O [N / headDim, M, headDim], the
        // layout an attention reads its operands in, which the reduce pass writes whether K is split
        // or not. With rope, its first ropeHeads heads also take RoPE at the KV-cache position
        // (setKvCacheCounter) plus the row, as a Rope node after the projection would.
        uint32_t headDim = 0;
        uint32_t ropeHeads = 0;
        std::optional<RopeConfig> rope;

        // A gated residual (needs acceptResidual, AfterActivation): input "residualGate" [N] (or [1, N]) scales
        // the projection before the residual adds, O = fma(gate, Y, R) with Y = s * activation(I · Wᵀ + bias)
        // as O would store it: an EleAffine after the projection (adaLN's gated residual, pi0.5's expert).
        bool gatedResidual = false;
    } config_;

    Linear(Config config);
    void prepare() override;
    void run(eva::CommandBuffer cmdBuff) override;

    // The weight loader filled "bias"; fixed once the weights are up.
    bool hasBias() const { return (*this)["bias"].validShape(); }

    void setAccDtype(vai::Dtype dtype, vai::DtypeKey) { accDtype_ = dtype; }

#ifndef VAI_NO_XE3_TUNE
    // Tuning hook (tests/linear-tune-intel-cm/pi05-cfg): the Xe3 path runs these
    // parameters and split count in place of xe3LinearChoose()'s. oDtype is
    // prepare()'s; the next recording picks the change up.
    // VAI_NO_XE3_TUNE leaves the hook out; define it for the whole build or not at all.
    void setXe3Tune(const PipeParamsXe3& params, uint32_t splits)
    {
        xe3Tune_ = params;
        xe3TuneSplits_ = splits;
    }
    void clearXe3Tune() { xe3TuneSplits_ = 0; }
#endif

    // Tuning hook: false leaves the epilogue (bias / activation / scale /
    // residual, the GLU) to the reduce pass even without a split, as before the
    // kernels' stores took it, for comparisons. The next recording picks it up.
    void setStoreInKernel(bool allowed) { storeAllowed_ = allowed; }

    // Head-major O with rope: the buffer holding the position of the first row (the KV-cache counter).
    void setKvCacheCounter(eva::Buffer buffer) { kvCacheCounter_ = buffer; }

    // Normalized O: the reduce pass, which then runs whether K is split or not, also writes norm(O) to
    // output "normalized", as norm (its scale, shift and eps) would compute it from O, for norm to pass
    // through (its "normalized" input). norm's coefficients are its parameters, or under its coeffsAsInputs
    // the inputs "normScale" / "normShift" here, wired from the same producers. Row-major O; the tile path.
    void normalizeOutput(RmsNorm& norm)
    {
        VAI_ASSERT(!outputNorm_ && !norm.config_.acceptResidual && config_.headDim == 0u && !config_.glu);
        outputNorm_ = &norm;
        outputNormEps_ = norm.config_.eps;
        normCoeffsAsInputs_ = norm.config_.coeffsAsInputs;
        addSlot("normalized", NodeSlot::output);
        if (normCoeffsAsInputs_)
        {
            addSlot("normScale", NodeSlot::input);
            addSlot("normShift", NodeSlot::input);
        }
    }

private:
    vai::Dtype accDtype_ = vai::Dtype::None;   // None: FP32 on every device

    // Intel path: the "weight" slot rewritten into linear-tile-intel's layout,
    // [ceil(N / 32), ceil(K / 2), 64], once (the first prepare).
    void packWeightIntel();
    bool weightPackedIntel() const;

    // No bias / activation / residual / scale: the GEMM is the whole output.
    // (A GLU's activation is on its gate, not on the output.)
    bool plainOutput() const
    {
        return !hasBias() && !config_.acceptResidual && (config_.glu || config_.actType == vai::ActType::None) &&
               config_.scalarScale == 1.0f;
    }

    // Xe3 path: the "weight" slot holds the layout linear-cm-xe3 reads
    // (KnPitch32), rewritten once (repackWeightXe3; the Rows weight is not
    // kept, no shape picks another layout). weightLayoutXe3() reads the slot's
    // layout off its shape.
    WeightLayout weightLayoutXe3() const;
    void repackWeightXe3(WeightLayout layout);
    // `source` (Rows) rewritten into `target` by linear-pack-xe3, in a buffer
    // from the net's pool.
    Tensor packWeightXe3(const Tensor& source, WeightLayout target);

    // The reduce pass runs when K is split and/or bias / activation / the residual
    // / the GLU is requested, unless the kernel's store did the epilogue
    // (storeInKernel_) or linear-cm-amd fused it.
    bool needReducePass() const
    {
        if (config_.headDim != 0u || outputNorm_ || config_.gatedResidual)   // head-major, normalized or gated: the reduce's
            return true;
        if (storeInKernel_)
            return false;
        if (config_.glu)
            return true;
        if (!intel_ && !xe3_ &&
            ((pipeParamsTile.lane && pipeParamsTile.lane->fuseResidual) ||
             (pipeParamsTile.strix && pipeParamsTile.strix->fused)))
            return false;
        return splitCount > 1 || !plainOutput();
    }

    // Small batches run the slab kernel instead of the tile one;
    // 8 = ggml mul_mat_vec_max_cols.
    bool useSlabPath(uint32_t M) const
    {
        return M <= 8u && !intel_ && !xe3_ && (!config_.glu || gluSlabOk_) && config_.headDim == 0u && !outputNorm_ &&
               !config_.gatedResidual;
    }

    // The epilogue: O = s * activation(C + bias) + residual (or the GLU, with
    // its bias), as linear-reduce computes it. With K not split, linear-cm-xe3,
    // linear-tile-intel, linear-tile and linear-cm do it in their store
    // (common/linear-store.h) when storeInKernel_; else the reduce pass does.
    // addStoreConstants() gives such a pipeline the stage's constants; without
    // them a kernel stores C as it is.
    void addStoreConstants(
        eva::SpecializationConstant& spec, Dtype bDtype, uint32_t biasElems, uint32_t residualElems) const;
    bool storeInKernel_ = false;   // this shape's kernel writes the epilogue itself
    bool storeAllowed_ = true;     // setStoreInKernel()
    eva::Buffer kvCacheCounter_;   // setKvCacheCounter()
    RmsNorm* outputNorm_ = nullptr;   // normalizeOutput(): the norm whose result the reduce pass writes
    float outputNormEps_ = 0.0f;
    bool normCoeffsAsInputs_ = false;   // its scale / shift come on "normScale" / "normShift"
    // normalizeOutput()'s scale or shift ("scale", "shift"): the norm's parameter, or the input wired here.
    const Tensor& outputNormCoeff(const std::string& name)
    {
        return normCoeffsAsInputs_ ? (*this)[name == "scale" ? "normScale" : "normShift"] : (*outputNorm_)[name];
    }

    // GLU (config_.glu): permuteGluRows() reorders the weight rows once, before
    // any packing, into blocks of gluBlock_ gate rows then gluBlock_ up rows, so
    // a gate and its up land in one thread of the kernel's store: 16 on Intel
    // (a lane's columns l and l + 16) and NVIDIA (linear-cm-nv's accumulator
    // tiles a and a + 1, tN = 16), 1 elsewhere (adjacent columns). The store
    // does the GLU with the epilogue; with a split the reduce pass does, from
    // the same layout.
    uint32_t gluBlockFor() const
    {
        const bool block16 = xe3_ || intel_ || device().vendorID() == eva::VENDOR_ID::NVIDIA;
        return (block16 && (config_.outDim / 2u) % 16u == 0u) ? 16u : 1u;
    }
    void permuteGluRows();
    // linear-cm-xe3 can do the GLU in its store (rows interleaved by 16): with
    // one split and an even uN.
    bool xe3Glu() const { return config_.glu && xe3_ && gluBlock_ == 16u; }
    uint32_t gluBlock_ = 0;   // the block the rows went into (0: not yet permuted)
    bool gluSlabOk_ = true;   // the slab kernel can take the GLU (fp16 W pairs, plain output)

    // Strix Point / Halo: the "weight" slot holds the layout the picked tile
    // reads, as on the Intel path, and is rewritten when a shape picks another
    // (repackWeightAmd). weightLayoutAmd() reads the slot's layout off its shape.
    WeightLayout weightLayoutAmd() const;
    void repackWeightAmd(WeightLayout layout);
    // `source` (Rows) rewritten into `target` by linear-preshuffle, in a buffer
    // from the net's pool.
    Tensor packWeightAmd(
        const Tensor& source, WeightLayout target, eva::MEMORY_PROPERTY memory = eva::MEMORY_PROPERTY::DEVICE_LOCAL);

    // Strix: the Rows weight a packed slot was made from, kept so the next
    // layout is packed from it.
    Tensor rowWeight_;
    // Other AMD parts: the slot stays Rows and a packed lane tile reads this
    // PermuteN copy instead. To update a packed weight, bind a new source range
    // and record the graph again. The source is kept alive so the pool cannot
    // recycle its buffer.
    Tensor packedWeight_, packedSource_;
    eva::BufferRange packedSourceRange_;
    bool intel_ = false;   // the Intel tile path (useIntelTile), set by prepare()
    bool xe3_ = false;     // the Xe3 coopmat path (useXe3Cm), set by prepare()
    // Xe3 with an fp32 I: prepare() sets it from the input's dtype and lays out
    // "inputF16"; run() casts I into it and the product reads that.
    bool xe3CastInput_ = false;
    eva::ComputePipeline pipeCast_;   // cast fp32 -> fp16
    eva::DescriptorSet descSetCast_;
    PipeParamsIntel pipeParamsIntel;
    PipeParamsXe3 pipeParamsXe3_;
#ifndef VAI_NO_XE3_TUNE
    PipeParamsXe3 xe3Tune_;        // setXe3Tune()
    uint32_t xe3TuneSplits_ = 0;   // 0: no tuning, xe3LinearChoose() decides
#endif
    PipeParamsTile pipeParamsTile;
    PipeParamsSlab pipeParamsSlab;
    PipeParamsReduce pipeParamsReduce;
    uint32_t splitSize  = 0;  // K length per split for the current shape (= K when not splitting)
    uint32_t splitCount = 1;
};


/////////////////////////////////////////////////////////////////////////////////////////
// Helpers: shared across the sections below and prepare()
/////////////////////////////////////////////////////////////////////////////////////////

// Shared memory of a coopmat tile: tileA/tileB + the fp32 store stage. NOTE (vs llama.cpp): ggml
// divides the stage term by warps — the shader declares cmStage[warps * tN * tM], so vai multiplies.
// linear-cm-nv's two-stage loop (kTailMasked && prefetch) holds its k-block twice.
inline uint32_t coopmatTileShmem(const Linear::PipeParamsTile& t)
{
    const uint32_t stages = (t.kTailMasked && t.prefetch) ? 2u : 1u;
    return stages * (t.wgN + t.wgM) * (t.wgK / 2 + 4) * 4 + (t.wgSize / t.sgSize) * t.tN * t.tM * 4;
}

// Whether a coopmat tile candidate works on this device. A failure means
// "not on this device" (degrade the tier / fall back to scalar), not a bad
// table.
inline bool coopmatTileUsable(const Linear::PipeParamsTile& t, eva::Device device)
{
    // Subgroups exactly cover the wg tile (warps are placed by gl_SubgroupID).
    if (t.wgM % t.sgM != 0 || t.wgN % t.sgN != 0 || t.wgSize % t.sgSize != 0)
        return false;
    if ((t.wgM / t.sgM) * (t.wgN / t.sgN) != t.wgSize / t.sgSize)
        return false;

    // The coopmat grid exactly covers the subgroup tile.
    if (t.sgN % t.tN != 0 || t.sgM % t.tM != 0)
        return false;

    // The k loop steps by tK; f16vec2 slots need even tK (i / 2 offsets).
    if (t.wgK % t.tK != 0 || t.tK % 2 != 0)
        return false;

    // Staged-store lane split. NOTE (vs llama.cpp): ggml skips this — every
    // reported coopmat shape satisfies it (power-of-two dims, sgSize/tN <= tM).
    if (t.sgSize % t.tN != 0 || t.tM % (t.sgSize / t.tN) != 0)
        return false;

    // Shared budget.
    return coopmatTileShmem(t) <= device.maxComputeSharedMemorySize();
}

// Whether the cooperative loaders (shared by both tile kernels) cover a tile:
// wgK 8-wide-load aligned, and whole wgM / wgN tiles per pass at the load
// code's elements per load call (1: 8-wide 8, 2: 4-wide 4, 3: 2-wide and
// 0: scalar 2).
inline bool tileLoadersFit(const Linear::PipeParamsTile& t, uint32_t loadCode)
{
    const uint32_t el = (loadCode == 1u) ? 8u : (loadCode == 2u) ? 4u : 2u;
    if (t.wgK % 8 != 0 || (t.wgSize * el) % t.wgK != 0)
        return false;
    const uint32_t rows = t.wgSize * el / t.wgK;
    return t.wgM % rows == 0 && t.wgN % rows == 0;
}


/////////////////////////////////////////////////////////////////////////////////////////
// ggml ports: llama.cpp's Vulkan mul_mm / mul_mat_vec tile, split and slab rules
/////////////////////////////////////////////////////////////////////////////////////////

// Vendor screen for the linear cm kernel (ggml_vk_khr_cooperative_matrix_support
// port): drivers that report the coopmat extension but aren't trusted to run
// it well.
inline bool ggmlCoopmatAllowedLinear(eva::Device device)
{
    switch (device.vendorID())
    {
    case eva::VENDOR_ID::INTEL:
        return device.architectureID() == eva::Architecture::INTEL_XE2 ||
               device.architectureID() == eva::Architecture::INTEL_XE3 ||
               ((device.architectureID() == eva::Architecture::INTEL_XE ||
                 device.architectureID() == eva::Architecture::INTEL_XE_LPG) &&
                device.deviceType() == eva::DEVICE_TYPE::INTEGRATED_GPU &&
                device.driverID() == eva::DRIVER_ID::INTEL_PROPRIETARY_WINDOWS);
    case eva::VENDOR_ID::AMD:
        if (device.driverID() == eva::DRIVER_ID::AMD_PROPRIETARY
            || device.driverID() == eva::DRIVER_ID::AMD_OPEN_SOURCE)
            return device.architectureID() == eva::Architecture::AMD_POST_RDNA2;   // over-reporting drivers: RDNA3 only
        return true;   // RADV etc: trusted as-is
    default:
        return true;   // pre-Turing NVIDIA lacks the extension itself
    }
}

// Every device-side coopmat condition in one answer (ggml's coopmat_support
// flag): extension + vendor screen + shape lock — the first fp16 A/B
// subgroup-scope shape wins, only acc types reported for that exact shape
// count, and no fp32 acc disables the path entirely.
//
// NOTE (vs llama.cpp): ggml also gates on computeFullSubgroups and sets
// REQUIRE_FULL_SUBGROUPS_BIT (warps are placed by gl_SubgroupID); eva
// exposes neither yet. Full subgroups still hold structurally — eva never
// uses ALLOW_VARYING_SUBGROUP_SIZE, and coopmatTileUsable() requires
// wgSize % sgSize == 0 (= ggml's fallback without the feature).
inline Linear::CmShape ggmlCoopmatShape(eva::Device device)
{
    Linear::CmShape s;
    if (!device.supportsCooperativeMatrix() || !ggmlCoopmatAllowedLinear(device))
        return s;

    bool accF32 = false;
    for (const auto& p : device.cooperativeMatrixProperties())
    {
        if (p.aType != eva::COMPONENT_TYPE::FLOAT16
            || p.bType != eva::COMPONENT_TYPE::FLOAT16
            || p.scope != eva::SCOPE::SUBGROUP)
            continue;

        const bool f32 = p.cType == eva::COMPONENT_TYPE::FLOAT32
                      && p.resultType == eva::COMPONENT_TYPE::FLOAT32;
        const bool f16 = p.cType == eva::COMPONENT_TYPE::FLOAT16
                      && p.resultType == eva::COMPONENT_TYPE::FLOAT16;
        if (!f32 && !f16)
            continue;

        if (!s.valid())
        {
            s.m = p.M; s.n = p.N; s.k = p.K;
        }
        else if (s.m != p.M || s.n != p.N || s.k != p.K)
        {
            continue;   // acc types count only for the locked shape
        }

        accF32   = accF32 || f32;
        s.accF16 = s.accF16 || f16;
    }

    if (!accF32)
        s = {};   // ggml: no fp32 accumulation -> no matrix cores
    return s;
}

// The ggml mul_mm l/m/s warptiles as vai tile params (ggml's M/N are vai's
// N/M; ggml's WNITER maps to sgpMIter and is precomputed here as
// (WM x WN) / (WARP x TM x TN x WMITER)). The coopmat candidates take the
// same geometry with their thread-tile level replaced.
inline Linear::PipeParamsTile ggmlScalarWarptile(int tier, eva::Device device)
{
    const uint32_t sgSize = device.subgroupSize();
    const uint32_t sg8  = std::max(sgSize, 8u);
    const uint32_t sg32 = std::max(sgSize, 32u);
    const uint32_t sSgN = (sgSize == 8) ? 8 : (sgSize == 16) ? 16 : 32;

    // ( wgSize, sgSize, tN, tM, sgpNIter, sgpMIter, wgN, wgK, sgN )
    if (tier == 0)          // S
        return {
            sg32, sg8,
            2, 2, 2, 4 * sSgN / sg8,
            32, 32, sSgN
        };

    if (tier == 1)          // M
        return {
            128, sg8,
            4, 2, 2, 2,
            64, 32, sg8
        };

    return {                // L
        128, sg8,
        4, 4, 2, 4,
        128, 32, sg8 * 2
    };
}

// ggml_vk_guess_matmul_pipeline port: the shape tier, narrowed to the tiers
// this device may run (ggml's device->mul_mat_l/m/s — a vendor switch sets
// it, a shared-memory check clears what does not fit). `coopmat` picks which
// kernel the tiers stand for: upstream makes L conditional on coopmat for
// Intel and AMD, and the coopmat tiles carry their own shared-memory check.
inline int ggmlGuessTier(uint32_t M, uint32_t N, eva::Device device, bool coopmat, bool stageF32 = false)
{
    // tileA/tileB slots (f16vec2, or vec2 with fp32 staging) over stride
    // wgK / 2 + 1. S fits everywhere. ggml sizes both with sizeof(float).
    const uint32_t slotBytes = stageF32 ? 8u : 4u;
    auto fits = [&](int tier) {
        const Linear::PipeParamsTile t = ggmlScalarWarptile(tier, device);
        return (t.wgN + t.wgM) * (t.wgK / 2 + 1) * slotBytes <= device.maxComputeSharedMemorySize();
    };

    const uint32_t vendor = device.vendorID();
    const bool appleLike  = vendor == eva::VENDOR_ID::APPLE          // medium only
                         || device.driverID() == eva::DRIVER_ID::MESA_HONEYKRISP;

    const bool mmS = !appleLike;
    const bool mmM = coopmat || fits(1);
    // clang-format off
    const bool mmL = !appleLike
                  && vendor != eva::VENDOR_ID::QUALCOMM
                  && (coopmat || (fits(2)                              // scalar: shared memory,
                               && vendor != eva::VENDOR_ID::INTEL      // L wants coopmat, and
                               && vendor != eva::VENDOR_ID::AMD));     // a trusted driver on AMD
    // clang-format on

    if ((mmS && (M <= 32 || N <= 32)) || (!mmM && !mmL)) return 0;
    if ((mmM && (M <= 64 || N <= 64)) || !mmL)           return 1;
    return 2;
}

// A tier's coopmat warptile: the scalar tier with its thread-tile level
// replaced by the device coopmat shape (the derived wgM / sgM are ggml's
// path-independent warptile slots).
inline Linear::PipeParamsTile ggmlCoopmatWarptile(int tier, const Linear::CmShape& cm, eva::Device device)
{
    const uint32_t sgSize = device.subgroupSize();
    const uint32_t sg8    = std::max(sgSize, 8u);

    Linear::PipeParamsTile t = ggmlScalarWarptile(tier, device);
    if (tier == 2)   // coopmat-only L vendor overrides (ggml l_warptile tuning)
    {
        if (device.vendorID() == eva::VENDOR_ID::AMD)        { t.wgSize = 256; t.sgN = sg8; }
        else if (device.vendorID() == eva::VENDOR_ID::INTEL) { t.wgSize = 512; t.sgN = sg8; t.sgM = 32; }
    }

    t.sgSize = sgSize;    // real subgroup size: warps place by gl_SubgroupID
    t.tN     = cm.m;      // device coopmat M runs along vai's N
    t.tM     = cm.n;
    t.tK     = cm.k;
    t.sgpM = t.sgpN = t.sgpMIter = t.sgpNIter = 0;   // no thread-tile level
    return t;
}

// ggml_vk_guess_matmul_pipeline port, the tile (vai naming: M = flattened
// batch, N = outDim): the device coopmat tile of the shape's tier where one is
// usable, degrading L -> M -> S, the gated scalar warptile otherwise. ggml's
// pick as such: AMD refines it in its section below, and NVIDIA falls back to
// it where no Fill tile fits (nvLinearTile).
inline Linear::PipeParamsTile ggmlMulmmWarptile(uint32_t M, uint32_t N, eva::Device device, bool stageF32 = false)
{
    const Linear::CmShape cm = ggmlCoopmatShape(device);
    if (cm.valid())
    {
        for (int tier = ggmlGuessTier(M, N, device, true); tier >= 0; tier--)
        {
            const Linear::PipeParamsTile t = ggmlCoopmatWarptile(tier, cm, device);
            if (coopmatTileUsable(t, device))
                return t;
        }
    }
    return ggmlScalarWarptile(ggmlGuessTier(M, N, device, false, stageF32), device);
}

// ggml's tile pipeline params for one shape: the warptile above, with the input dtype.
inline Linear::PipeParamsTile ggmlMulmmTileParams(uint32_t M, uint32_t N, Dtype iDtype, Dtype wDtype,
                                                  eva::Device device)
{
    Linear::PipeParamsTile t = ggmlMulmmWarptile(M, N, device, iDtype == Dtype::Fp32 && wDtype == Dtype::Fp32);
    t.iDtype = iDtype;
    return t;
}

// The K span each split covers, rounded so whole 256-blocks stream.
inline uint32_t ggmlSplitSize(uint32_t K, uint32_t splitCount)
{
    return ROUNDUP_POW2(CEIL_DIV(K, splitCount), 256u);
}

// ggml_vk_guess_split_k port (ggml m/n are vai N/M): split only an
// underfilled deep-K grid; shrink while the 256-rounded split size would
// leave the last split empty. ggml's guess as such: AMD's refined picks take
// AMD's own rule first.
inline uint32_t ggmlGuessSplitCount(uint32_t M, uint32_t N, uint32_t K,
                                    const Linear::PipeParamsTile& t, eva::Device device)
{
    const uint32_t cores = device.computeBlockCount();
    const uint32_t tiles = Linear::TileGrid(M, N, t.wgM, t.wgN).tiles();

    if (cores == 0 || N < t.wgN || M < t.wgM || K < 2048)
        return 1;

    uint32_t splitCount = 1;
    if (tiles <= cores / 2)          splitCount = cores / tiles;
    else if (tiles <= cores * 2 / 3) splitCount = 3;
    splitCount = std::min(splitCount, 8u);

    while (splitCount > 1)
    {
        const uint32_t splitSize = ggmlSplitSize(K, splitCount);
        if (splitSize * (splitCount - 1) < K)
            break;
        splitCount--;
    }
    return splitCount;
}

// ggml mul_mat_vec subgroup-size rule: Intel runs the slab kernel at subgroup size
// 16 when the device can pin it (Xe is SIMD8/16 native); everyone else uses
// the device default. The pinned size feeds the workgroup sizing below and
// the pipeline's requiredSubgroupSize.
inline uint32_t ggmlSlabSgSize(eva::Device device)
{
    uint32_t sg = device.subgroupSize();
    if (device.vendorID() == eva::VENDOR_ID::INTEL
        && device.minSubgroupSize() <= 16u && 16u <= device.maxSubgroupSize())
        sg = 16;
    return sg;
}

// ggml mul_mat_vec workgroup-size heuristic port (ggml m/k are vai N/K):
// NVIDIA/Intel spread deep-K, few-row layers (N <= 8192, K >= 1024) over a
// 4-subgroup workgroup (LARGE, hybrid reduction); everything else stays at a
// single subgroup (SUBGROUP) — enough rows to fill the GPU, so the extra
// reduction stage would be pure overhead. Pre-Turing NVIDIA is excluded like
// upstream: its fingerprint there is the absence of VK_KHR_cooperative_matrix,
// which supportsCooperativeMatrix() reports (eva::architectureID() carries
// no PRE_TURING class). ggml's rule as such: AMD deviates in its section below.
inline uint32_t ggmlSlabWgSize(uint32_t K, uint32_t N, uint32_t sgSize, eva::Device device)
{
    const uint32_t vendor = device.vendorID();
    const bool nvPostTuring = vendor == eva::VENDOR_ID::NVIDIA && device.supportsCooperativeMatrix();
    if ((nvPostTuring || vendor == eva::VENDOR_ID::INTEL)
        && N <= 8192u && 1024u <= K )
        return sgSize * 4u;   // LARGE
    return sgSize;            // SUBGROUP
}


/////////////////////////////////////////////////////////////////////////////////////////
// NVIDIA
/////////////////////////////////////////////////////////////////////////////////////////

inline constexpr uint32_t nvRtx4090DeviceId = 0x2684u;
inline constexpr uint32_t nvRtx5090DeviceId = 0x2b85u;

// The Fill selector: a coopmat tile and split count from M, N, Kp, the core count and the
// shared-memory budget — no vendor tables, no per-GPU constants. Its tiles run linear-cm-nv.comp
// (kTailMasked).

// Candidate at wgM x wgN: 4 subgroups as 2x2, 1x4 or 4x1, whichever minimizes sgM + sgN
// (16-multiples).
inline Linear::PipeParamsTile fillCandidate(const Linear::PipeParamsTile& base, uint32_t m, uint32_t n)
{
    Linear::PipeParamsTile c = base;
    c.wgM = m;
    c.wgN = n;
    uint32_t bestSum = ~0u;
    for (auto [rows, cols] : { std::pair{ 2u, 2u }, std::pair{ 1u, 4u }, std::pair{ 4u, 1u } })
    {
        const uint32_t sm = m / rows, sn = n / cols;
        if (m % rows || n % cols || sm % 16u || sn % 16u)
            continue;
        if (sm + sn < bestSum)
        {
            bestSum = sm + sn;
            c.sgM = sm;
            c.sgN = sn;
        }
    }
    return c;
}

// Workgroups of a tile, and the fill target (1.5 waves).
inline uint32_t fillTiles(uint32_t M, uint32_t N, const Linear::PipeParamsTile& c)
{
    return CEIL_DIV(M, c.wgM) * CEIL_DIV(N, c.wgN);
}

inline bool fillFilled(uint32_t tiles, uint32_t cores)
{
    return tiles * 2u >= cores * 3u;
}

// The M-tile ladder and its cost (tilesM x rows covered).
inline uint32_t fillNextM(uint32_t m)
{
    return m == 128u ? 96u : m == 96u ? 64u : 32u;
}

inline uint64_t fillMCost(uint32_t M, uint32_t m)
{
    const uint64_t tm = CEIL_DIV(M, m);
    return tm * tm * m;
}

// Split count: the smallest S (2..8) that fills the grid, each split >= minSpan deep and the last
// one non-empty. A grid below half a wave may split from K 1024, others from 2048.
// `settle` -> the largest allowed S.
inline uint32_t fillSplitFor(uint32_t Kp, uint32_t tiles, uint32_t cores, uint32_t minSpan, bool settle)
{
    if (Kp < (tiles * 2u < cores ? 1024u : 2048u))
        return 1u;
    uint32_t last = 1u;
    for (uint32_t s = 2; s <= 8u; ++s)
    {
        if (Kp / s < minSpan)
            break;
        if (ggmlSplitSize(Kp, s) * (s - 1u) >= Kp)
            continue;
        if (fillFilled(tiles * s, cores))
            return s;
        last = s;
    }
    return settle ? last : 1u;
}

// The smallest S (2..8) of >= minSpan-deep splits that fills this grid, the last split non-empty; 1 if
// none. fillSplitFor's search without its K gate and without `settle`, for the M ladder.
inline uint32_t fillSplitToFill(uint32_t Kp, uint32_t tiles, uint32_t cores, uint32_t minSpan)
{
    for (uint32_t s = 2; s <= 8u; ++s)
    {
        if (Kp / s < minSpan)
            break;
        if (ggmlSplitSize(Kp, s) * (s - 1u) >= Kp)
            continue;
        if (fillFilled(tiles * s, cores))
            return s;
    }
    return 1u;
}

// Half-height tile for a 128x128 grid below half a wave: S = cores / tiles (<= 8, >= 256 deep),
// then 64x128 or 64x64 if that grid x S reaches one WG per core.
inline bool fillHalfTile(uint32_t M, uint32_t N, uint32_t Kp, uint32_t cores, const Linear::PipeParamsTile& base,
                         eva::Device device, Linear::PipeParamsTile& t, uint32_t& splitCount)
{
    uint32_t s = std::min(8u, std::max(1u, cores / fillTiles(M, N, t)));
    while (s > 1u && (Kp / s < 256u || ggmlSplitSize(Kp, s) * (s - 1u) >= Kp))
        --s;
    if (s < 2u)
        return false;
    for (auto [hm, hn] : { std::pair{ 64u, 128u }, std::pair{ 64u, 64u } })
    {
        const Linear::PipeParamsTile d = fillCandidate(base, hm, hn);
        if (coopmatTileUsable(d, device) && fillTiles(M, N, d) * s >= cores)
        {
            t = d;
            splitCount = s;
            return true;
        }
    }
    return false;
}

// Workgroups of tile t the device keeps resident, from shared memory alone: the per-workgroup shared
// limit is taken as half of a core's.
inline uint64_t fillResidentSlots(const Linear::PipeParamsTile& t, eva::Device device)
{
    const uint32_t perCore = std::max(1u, 2u * device.maxComputeSharedMemorySize() / coopmatTileShmem(t));
    return uint64_t(std::max(device.computeBlockCount(), 1u)) * perCore;
}

// Resident-round split: the S (1..8, splits >= 512 deep) that minimizes rounds of resident workgroups
// x k-blocks per round plus the partials' traffic; only raises Fill's S, compute-bound GEMMs only.
inline uint32_t fillSplitRounds(
    uint32_t M, uint32_t N, uint32_t tiles, uint32_t Kp, uint64_t wBytes, const Linear::PipeParamsTile& t,
    eva::Device device)
{
    if (Kp < 2048u)
        return 1u;
    if (2.0 * double(M) * double(N) * double(Kp) < double(wBytes) * 100.0)
        return 1u;   // W-bandwidth-bound regime
    const uint64_t slots = fillResidentSlots(t, device);
    const double roundWork = double(slots) * 2.0 * t.wgM * t.wgN * t.wgK;
    const double partialFlopPerSplit = 8.0 * double(M) * double(N) * 100.0;
    const double weightStream = double(wBytes) * 100.0;
    uint32_t best = 1u;
    double bestCost = 0.0;
    for (uint32_t s = 1; s <= 8u; ++s)
    {
        if (Kp / s < 512u)
            break;
        if (s > 1u && ggmlSplitSize(Kp, s) * (s - 1u) >= Kp)
            continue;   // empty last split
        const uint64_t rounds = CEIL_DIV(uint64_t(tiles) * s, slots);
        const uint64_t blocks = CEIL_DIV(uint64_t(s > 1u ? ggmlSplitSize(Kp, s) : Kp), uint64_t(t.wgK));
        const double cost = std::max(double(rounds) * double(blocks) * roundWork, weightStream) +
                            (s > 1u ? s * partialFlopPerSplit : 0.0);
        if (s == 1u || cost < bestCost)
        {
            bestCost = cost;
            best = s;
        }
    }
    return best;
}

// The Fill selector on Kp (K rounded up to 64 when K % 32 != 0; the kernel masks the tail).
// splitCount 0: no fill tile fits the device (nvLinearTile then takes ggml's pick and split).
inline Linear::PipeParamsTile fillTileParams(uint32_t M, uint32_t N, uint32_t Kp, Dtype iDtype, Dtype wDtype,
                                             eva::Device device, uint32_t& splitCount)
{
    splitCount = 1;
    const Linear::CmShape cm = ggmlCoopmatShape(device);
    if (!cm.valid())   // no coopmat GEMM: ggml's pick
    {
        splitCount = 0;
        return {};
    }

    const uint32_t cores = std::max(device.computeBlockCount(), 1u);
    Linear::PipeParamsTile base = ggmlCoopmatWarptile(2, cm, device);   // ggml L: 128x128, 4 subgroups
    base.wgK = (Kp % 64u == 0u) ? 64u : 32u;

    uint32_t wgM = 128, wgN = 128;
    if (N <= 32u)
    {
        wgM = 32;
        wgN = 32;
    }
    else if (M <= 32u)
    {
        wgM = 32;
        wgN = 64;
    }
    else if (M <= 64u || N <= 64u)
    {
        wgM = 64;
        wgN = 64;
    }
    for (uint32_t m = wgM; m > 32u; m = fillNextM(m))
        if (fillMCost(M, fillNextM(m)) < fillMCost(M, wgM))
            wgM = fillNextM(m);
    Linear::PipeParamsTile t = fillCandidate(base, wgM, wgN);

    if (!fillFilled(fillTiles(M, N, t), cores))
    {
        splitCount = fillSplitFor(Kp, fillTiles(M, N, t), cores, 1024u, false);
        if (splitCount == 1u)
        {
            const uint32_t sMax = fillSplitFor(Kp, fillTiles(M, N, t), cores, 1024u, true);
            if (sMax >= 4u && fillTiles(M, N, t) * sMax * 4u >= cores * 3u)
                splitCount = sMax;
        }
        if (splitCount == 1u && t.wgM == 128u && t.wgN == 128u && Kp >= 2048u && fillTiles(M, N, t) * 2u < cores)
            fillHalfTile(M, N, Kp, cores, base, device, t, splitCount);
        if (splitCount == 1u)
        {
            // M ladder. Where the next rung would not fill the grid either, and neither would a usable 64-row
            // rung, the smallest split of >= 512-deep spans that fills this rung ends it: the taller tile moves
            // fewer bytes. Where the 64-row rung fills, the ladder goes on: a 64-row tile already reads its
            // inputs efficiently, so a split there only adds the reduce.
            const Linear::PipeParamsTile r64 = fillCandidate(base, 64u, t.wgN);
            const bool r64Short = coopmatTileUsable(r64, device) && !fillFilled(fillTiles(M, N, r64), cores);
            while (!fillFilled(fillTiles(M, N, t), cores) && t.wgM > 32u)
            {
                const Linear::PipeParamsTile d = fillCandidate(base, fillNextM(t.wgM), t.wgN);
                if (!coopmatTileUsable(d, device))
                    break;
                if (r64Short && !fillFilled(fillTiles(M, N, d), cores))
                    splitCount = fillSplitToFill(Kp, fillTiles(M, N, t), cores, 512u);
                if (splitCount > 1u)
                    break;
                t = d;
            }
        }
        if (splitCount == 1u)   // N ladder and late split, unless the M ladder took a split
        {
            while (!fillFilled(fillTiles(M, N, t), cores) && t.wgN > 64u)
            {
                const Linear::PipeParamsTile d = fillCandidate(base, t.wgM, t.wgN == 128u ? 96u : 64u);
                if (!coopmatTileUsable(d, device))
                    break;
                t = d;
            }
            if (!fillFilled(fillTiles(M, N, t), cores))
            {
                splitCount = fillSplitFor(Kp, fillTiles(M, N, t), cores, 1024u, false);
                if (splitCount == 1u)
                    splitCount = fillSplitFor(Kp, fillTiles(M, N, t), cores, 256u, true);
            }
        }
    }

    if (!coopmatTileUsable(t, device))
    {
        t = fillCandidate(base, 128, 128);
        splitCount = 1;
    }

    if (t.wgM + t.wgN <= 96u && Kp % 128u == 0u            // k-block 128: a small tile
        && fillTiles(M, N, t) * splitCount * 2u < cores)   // below half a wave
    {
        Linear::PipeParamsTile d = t;
        d.wgK = 128u;
        if (coopmatTileUsable(d, device))
            t = d;
    }

    if (!coopmatTileUsable(t, device))
    {
        splitCount = 0;   // no fill tile on this device: ggml's pick and its split guess
        return {};
    }

    // Only ever raises Fill's S.
    const uint64_t wBytes = uint64_t(Kp) * N * (wDtype == Dtype::Fp16 ? 2u : 4u);
    splitCount = std::max(splitCount, fillSplitRounds(M, N, fillTiles(M, N, t), Kp, wBytes, t, device));

    t.iDtype = iDtype;
    t.kTailMasked = true;   // linear-cm-nv
    return t;
}

// M-first runs the M tiles that share each W tile consecutively.
// Use it for split K, N grids wider than the resident slots, or wide FP16 weights on a 128x128 tile.
// The kernel reads the M tile count from gl_NumWorkGroups.y, so the specialization only needs a flag.
inline uint32_t nvWeightMajor(
    uint32_t M, uint32_t N, uint32_t K, uint32_t splits, const Linear::PipeParamsTile& t, eva::Device device)
{
    // 64 Mi FP16 elements occupy 128 MiB.
    const bool wideW = M < N && t.wgM == 128u && t.wgN == 128u && uint64_t(N) * K >= (64u << 20);
    return CEIL_DIV(M, t.wgM) > 1u && (splits > 1u || CEIL_DIV(N, t.wgN) > fillResidentSlots(t, device) || wideW)
               ? 1u
               : 0u;
}

// Which Fill tiles run linear-cm-nv's two-stage k loop (PipeParamsTile::prefetch, spec constant 15).
// The first row whose minSliceMma the tile reaches decides; nvStageTile() is the only reader. The large
// tiles fit two stages only at half their k-block. There, shapes with fewer than six M tiles per W tile
// measured slower than in Fill's single stage, and the halved k-block was slower even in one stage. So
// the smaller tiles take two stages only at Fill's own k-block.
struct NvStageRule
{
    uint32_t minSliceMma;    // coopmat MulAdds a subgroup issues per tK slice: (sgM / tM) * (sgN / tN)
    uint32_t minMTiles;      // M tiles that must share each W tile
    bool halveK;             // where wgK's doubled footprint does not fit, two stages at wgK / 2
    bool mustStayResident;   // only when the launch still fits the resident slots of the two-stage tile
    uint32_t minBlocks;      // two-stage k-blocks a split span must hold
};
inline constexpr NvStageRule nvStageRules[] = {
    { 12u, 6u, true, false, 4u },   // 128x128 and 96x128 (64x64 and 48x64 subgroups)
    { 1u, 1u, false, true, 4u },    // smaller tiles
};

// The two-stage form of Fill's pick where a rule takes it, else the pick itself: two stages at the
// deepest k-block the rule allows whose doubled footprint fits, so wgK stays the K per stage. Never
// next to fp32 accumulators that alone take 128 registers per lane: the held loads spilled there.
// Never on fp32 sources either: their conversions wait on the loads dozens of MMAs before the k-block
// ends, not in the stores after its last one. Only where every k-block of every split is whole: with a
// K tail, several shapes measured slower with two stages than with Fill's single one. Otherwise Fill's
// pick stays whole, k-block too.
// `splitSize` = the split size the shader gets; `workgroups` = the launch's tiles x splits.
inline Linear::PipeParamsTile nvStageTile(
    const Linear::PipeParamsTile& t, uint32_t M, uint32_t K, uint32_t splitSize, uint32_t workgroups, Dtype iDtype,
    Dtype wDtype, bool accF32, eva::Device device)
{
    if (accF32 && t.sgM * t.sgN / t.sgSize >= 128u)
        return t;
    if (iDtype != Dtype::Fp16 || wDtype != Dtype::Fp16)
        return t;
    const uint32_t sliceMma = (t.sgM / t.tM) * (t.sgN / t.tN);
    for (const NvStageRule& rule : nvStageRules)
    {
        if (sliceMma < rule.minSliceMma)
            continue;
        if (CEIL_DIV(M, t.wgM) < rule.minMTiles)
            return t;
        for (const uint32_t wgK : { t.wgK, t.wgK / 2u })
        {
            if (wgK != t.wgK && !rule.halveK)
                break;
            Linear::PipeParamsTile s = t;
            s.wgK = wgK;
            s.prefetch = 1u;
            // Load code 1 needs the most rows per loader pass, so it covers every code prepare() may pick.
            if (!coopmatTileUsable(s, device) || !tileLoadersFit(s, 1u))
                continue;
            if (K % wgK != 0u || splitSize % wgK != 0u || std::min(K, splitSize) / wgK < rule.minBlocks)
                return t;
            if (rule.mustStayResident && workgroups > fillResidentSlots(s, device))
                return t;
            return s;
        }
        return t;
    }
    return t;
}

// The tile and split count: the Fill selector on Kp, ggml's pick and split guess where no fill tile
// fits the device (no coopmat GEMM, or none within the shared-memory budget). A Fill tile also takes
// its stage count, then its visit order from the staged tile, both for the split prepare() hands the
// shader: `splitSize` (Config::splitSize) where set, else the one prepare() derives from that split count.
// The RTX 4090 down cases with 785 or 922 rows can change the automatic split count after stage selection,
// and so can the RTX 5090's schedules for pi0's and the experimental pi0.5's shapes.
inline Linear::PipeParamsTile nvLinearTile(
    uint32_t M, uint32_t N, uint32_t K, Dtype iDtype, Dtype wDtype, Dtype oDtype, Dtype accDtype, uint32_t splitSize,
    eva::Device device, uint32_t& splitCount, bool fusedGlu = false)
{
    const uint32_t Kp = (K % 32u != 0u) ? ROUNDUP_POW2(K, 64u) : K;
    Linear::PipeParamsTile t = fillTileParams(M, N, Kp, iDtype, wDtype, device, splitCount);
    if (splitCount == 0)
    {
        t = ggmlMulmmTileParams(M, N, iDtype, wDtype, device);
        splitCount = ggmlGuessSplitCount(M, N, K, t, device);
    }
    else
    {
        const auto base = t;
        const uint32_t tiles = fillTiles(M, N, base);
        uint32_t splits = splitSize ? CEIL_DIV(K, splitSize) : splitCount;
        const uint32_t span = splitSize ? splitSize : splits > 1u ? ggmlSplitSize(K, splits) : K;
        t = nvStageTile(base, M, K, span, tiles * splits, iDtype, wDtype, accDtype == Dtype::Fp32, device);
        // Use S11 for M785 and S8 for M922, both with interleaved loader rows.
        if (splitSize == 0u && splitCount == 2u && (M == 785u || M == 922u) && N == 2048u && K == 16384u &&
            device.deviceID() == nvRtx4090DeviceId && device.driverID() == eva::DRIVER_ID::NVIDIA_PROPRIETARY &&
            iDtype == Dtype::Fp16 && wDtype == Dtype::Fp16 && oDtype == Dtype::Fp16 && accDtype == Dtype::Fp16 &&
            t.prefetch == 1u && t.wgSize == 128u && t.sgSize == 32u && t.wgM == 128u && t.wgN == 128u && t.wgK == 32u &&
            t.sgM == 64u && t.sgN == 64u && t.tM == 16u && t.tN == 16u && t.tK == 16u)
        {
            const uint32_t candidateSplits = M == 785u ? 11u : 8u;
            const auto staged = nvStageTile(
                base, M, K, ggmlSplitSize(K, candidateSplits), tiles * candidateSplits, iDtype, wDtype, false, device);
            if (staged == t)
            {
                splitCount = splits = candidateSplits;
                t.prefetch = 2u;
            }
        }
        t.rowMajor = nvWeightMajor(M, N, K, splits, t, device);
        // Keep the gate+up weights local across M when the N tile count fits the resident slots.
        if (((M == 260u && N == 32768u && K == 2048u &&
              (device.deviceID() == nvRtx4090DeviceId || device.deviceID() == nvRtx5090DeviceId)) ||
             (M == 268u && N == 20480u && K == 2560u && device.deviceID() == nvRtx4090DeviceId && splitSize == 0u)) &&
            splits == 1u && span == K && device.driverID() == eva::DRIVER_ID::NVIDIA_PROPRIETARY &&
            (iDtype == Dtype::Fp32 || iDtype == Dtype::Fp16) && iDtype == oDtype && wDtype == Dtype::Fp16 &&
            accDtype == Dtype::Fp16 && t.prefetch == 0u && t.wgSize == 128u && t.sgSize == 32u && t.wgM == 96u &&
            t.wgN == 128u && t.wgK == 64u && t.sgM == 48u && t.sgN == 64u && t.tM == 16u && t.tN == 16u && t.tK == 16u)
            t.rowMajor = 1u;

        // FP16 schedules for the RTX 4090 and RTX 5090.
        const bool rtx4090 = device.deviceID() == nvRtx4090DeviceId;
        if ((rtx4090 || device.deviceID() == nvRtx5090DeviceId) &&
            device.driverID() == eva::DRIVER_ID::NVIDIA_PROPRIETARY && splitSize == 0u && iDtype == Dtype::Fp16 &&
            wDtype == Dtype::Fp16 && oDtype == Dtype::Fp16 && accDtype == Dtype::Fp16 && t.wgSize == 128u &&
            t.sgSize == 32u && t.tM == 16u && t.tN == 16u && t.tK == 16u &&
            device.maxComputeSharedMemorySize() >= 48u * 1024u)
        {
            const uint32_t mTiles = CEIL_DIV(M, 128u);
            // Read 64 K values per stage and keep the existing split boundaries.
            if (rtx4090 && N >= 1536u && N <= 2048u && N % 128u == 0u && K == 8u * N && mTiles == 6u && t.wgM == 128u &&
                t.wgN == 128u && t.wgK == 32u && t.prefetch == 1u && splits > 1u)
            {
                t.wgK = 64u;
                t.prefetch = 0u;
            }
            // Other weight pitches can run slower with two stages.
            const bool wideGlu =
                !rtx4090 && fusedGlu && splits == 1u && t.wgM == 128u && t.wgN == 128u && t.rowMajor == 1u &&
                (K == 2048u || K == 2304u) && N == K * 16u;
            if (rtx4090 && fusedGlu && mTiles == 5u && N == 32768u && K == 2048u && splits == 1u && t.wgM == 128u &&
                t.wgN == 128u && t.wgK == 64u && t.prefetch == 0u)
            {
                auto tall = fillCandidate(base, 160u, 128u);
                tall.wgK = 64u;
                tall.rowMajor = 1u;
                if (coopmatTileUsable(tall, device) && tileLoadersFit(tall, 1u))
                    t = tall;
            }
            else if (wideGlu && mTiles == 5u && t.wgK == 64u && t.prefetch == 0u)
            {
                t.wgK = 32u;
                t.prefetch = 2u;
            }
            else if ((M == 666u && N == 32768u && K == 2048u && splits == 1u) ||
                     (wideGlu && mTiles == 6u && CEIL_DIV(M, 96u) * 96u < mTiles * 128u))
            {
                t = fillCandidate(base, rtx4090 ? 128u : 96u, 128u);
                t.wgK = rtx4090 ? 32u : 64u;
                t.prefetch = rtx4090 ? 2u : 0u;
                t.rowMajor = 1u;
            }
            else if (M == 666u && N == 2048u && K == 16384u)
            {
                t = fillCandidate(base, 128u, 128u);
                t.wgK = rtx4090 ? 64u : 32u;
                t.prefetch = rtx4090 ? 0u : 2u;
                t.rowMajor = 1u;
                splitCount = rtx4090 ? 8u : 11u;
            }
            else if (!rtx4090 && M == 50u && N == 8192u && K == 1024u && splits == 1u && t.wgM == 32u && t.wgN == 64u &&
                     t.wgK == 64u && t.sgM == 16u && t.sgN == 32u && t.prefetch == 1u)
            {
                t.wgM = 64u;
                t.wgSize = 256u;   // Four rows of two subgroups share the weights.
                t.rowMajor = 0u;
            }
        }

        // The RTX 5090's measured schedules below replace the pick where their tile fits the device. Load
        // code 1 needs the most rows per loader pass, so it covers every code prepare() may pick.
        const bool rtx5090 = device.deviceID() == nvRtx5090DeviceId &&
                             device.driverID() == eva::DRIVER_ID::NVIDIA_PROPRIETARY && splitSize == 0u &&
                             wDtype == Dtype::Fp16 && t.sgSize == 32u && t.tM == 16u && t.tN == 16u && t.tK == 16u;
        const auto take = [&](const Linear::PipeParamsTile& s, uint32_t splits)
        {
            if (coopmatTileUsable(s, device) && tileLoadersFit(s, 1u))
            {
                t = s;
                splitCount = splits;
            }
        };

        // FP32-sum schedules for the RTX 5090 with FP16 operands: pi0's Language at two and three
        // cameras (529 and 785 rows), its three-camera SigLIP FC2 and its action expert's Down (51
        // rows). Tiles in N-first order, single-stage but the Down's, each measured faster than the
        // pick above on pi0's production graph.
        if (rtx5090 && iDtype == Dtype::Fp16 && oDtype == Dtype::Fp16 && accDtype == Dtype::Fp32)
        {
            Linear::PipeParamsTile s = t;
            uint32_t sSplits = 0u;   // 0: no schedule for this shape
            uint32_t sPrefetch = 0u;
            if (K == 2048u && N == 32768u && (M == 529u || M == 785u))
            {
                // Gate/Up: bands of eight M tiles read each W tile while it is still cached.
                s = fillCandidate(base, 64u, M == 529u ? 96u : 128u);
                if (M == 529u)   // two 64x48 subgroups
                {
                    s.sgM = 64u;
                    s.wgSize = 64u;
                }
                s.wgK = 64u;
                s.groupM = 8u;
                sSplits = 1u;
            }
            else if (K == 16384u && N == 2048u && M == 529u)   // Down
            {
                s = fillCandidate(base, 64u, 96u);
                s.wgK = 64u;
                sSplits = 4u;
            }
            else if (K == 16384u && N == 2048u && M == 785u)
            {
                s = fillCandidate(base, 128u, 128u);
                s.wgK = 32u;
                sSplits = 3u;
            }
            else if (K == 2048u && N == 2048u && M == 785u)   // Q, O
            {
                s = fillCandidate(base, 64u, 64u);
                s.wgK = 64u;
                sSplits = 1u;
            }
            else if (K == 4304u && N == 1152u && M == 768u)   // SigLIP FC2
            {
                s = fillCandidate(base, 128u, 128u);
                s.wgK = 32u;
                sSplits = 6u;
            }
            else if (K == 4096u && N == 1024u && M == 51u)   // the action Down: a narrower tile, two stages
            {
                s = fillCandidate(base, 32u, 32u);
                s.wgK = 64u;
                sPrefetch = 2u;
                sSplits = 8u;
            }
            s.prefetch = sPrefetch;
            s.rowMajor = 0u;
            s.singleKBlock = false;
            if (sSplits != 0u)
                take(s, sSplits);
        }

        // FP16-sum schedules for the RTX 5090 with FP32 activations (the experimental pi0.5, which sets
        // FP16 sums): its action expert (10 rows), SigLIP's FC1 and FC2 (512 rows) and its Language at 17
        // and 154 prompt tokens (529 and 666 rows), each measured faster than the pick above on that graph.
        if (rtx5090 && iDtype == Dtype::Fp32 && oDtype == Dtype::Fp32 && accDtype == Dtype::Fp16)
        {
            Linear::PipeParamsTile s = t;
            uint32_t sSplits = 0u;   // 0: no schedule for this shape
            uint32_t sPrefetch = 0u, sRowMajor = 0u;
            if (M == 10u && K == 4096u && N == 1024u)   // action Down: 16-row tiles for the 10 rows
            {
                s = fillCandidate(base, 16u, 64u);
                s.wgK = 128u;
                sSplits = 8u;
            }
            else if (M == 10u && K == 1024u && N == 8192u)   // action Gate/Up: deeper k-blocks
            {
                s = fillCandidate(base, 32u, 64u);
                s.wgK = 128u;
                sSplits = 1u;
            }
            else if (M == 512u && K == 4304u && N == 1152u)   // SigLIP FC2: Fill's tile, N first
            {
                s = fillCandidate(base, 128u, 128u);
                s.wgK = 64u;
                sSplits = 6u;
            }
            else if (M == 512u && K == 1152u && N == 4304u)   // SigLIP FC1: two stages at the halved k-block
            {
                // Unsplit: two splits measured faster still, but less accurate on the FP32 reference.
                s = fillCandidate(base, 64u, 128u);
                s.wgK = 32u;
                sPrefetch = 1u;
                sSplits = 1u;
            }
            else if ((M == 529u || M == 666u) && K == 2048u && (N == 2048u || N == 32768u))
            {
                // Q, O and Gate/Up: two stages at the halved k-block, M first.
                s = fillCandidate(base, 128u, 128u);
                s.wgK = 32u;
                sPrefetch = 1u;
                sRowMajor = 1u;
                sSplits = N == 2048u ? 3u : 1u;
            }
            else if (M == 529u && K == 2048u && N == 256u)   // K, V
            {
                s = fillCandidate(base, 64u, 64u);
                s.wgK = 64u;
                sSplits = 8u;
            }
            else if (M == 666u && K == 2048u && N == 256u)
            {
                s = fillCandidate(base, 32u, 128u);
                s.wgK = 64u;
                sRowMajor = 1u;
                sSplits = 8u;
            }
            s.prefetch = sPrefetch;
            s.rowMajor = sRowMajor;
            s.singleKBlock = false;
            s.groupM = 0u;
            if (sSplits != 0u)
                take(s, sSplits);
        }
    }
    return t;
}

// linear-cm-nv's K tail: the selector works on Kp and the kernel masks the tail per k-block, so K
// need not be a multiple of wgK. Load-width code = the widest vector dividing both K and the split
// span (1: 8-wide, 2: 4-wide, 3: 2-wide), else 0 = the scalar masked path (odd K).
inline uint32_t nvCmLoadCode(uint32_t K, uint32_t splitSize)
{
    if (K % 8u == 0u && splitSize % 8u == 0u)
        return 1u;
    if (K % 4u == 0u && splitSize % 4u == 0u)
        return 2u;
    if (K % 2u == 0u && splitSize % 2u == 0u)
        return 3u;
    return 0u;
}


/////////////////////////////////////////////////////////////////////////////////////////
// AMD
/////////////////////////////////////////////////////////////////////////////////////////

// A vendor's refinement of ggml's coopmat pick is geometry-recognizable:
// ggml's coopmat tiles are all square k32, refined ones never are. The split
// rule below tells the two apart by it.
inline bool cmRefinedTile(const Linear::PipeParamsTile& t)
{
    return t.tK != 0u && (t.wgK != 32u || t.wgM != t.wgN);
}

// A vendor rule's geometry over ggml's coopmat pick `t`: it stands where the
// device runs it, ggml's pick otherwise.
inline Linear::PipeParamsTile refineCoopmatTile(const Linear::PipeParamsTile& t, uint32_t wgSize, uint32_t wgM,
                                                uint32_t wgN, uint32_t wgK, uint32_t sgM, uint32_t sgN,
                                                eva::Device device)
{
    Linear::PipeParamsTile tuned = t;
    tuned.wgSize = wgSize;
    tuned.wgM = wgM;
    tuned.wgN = wgN;
    tuned.wgK = wgK;
    tuned.sgM = sgM;
    tuned.sgN = sgN;
    // The split rule recognizes these picks by geometry: no rule may land on
    // a square k32 tile, which is what ggml's own picks all are.
    VAI_ASSERT(cmRefinedTile(tuned));
    return coopmatTileUsable(tuned, device) ? tuned : t;
}

// ggml's pick, refined per shape and CU count on the coopmat kernel at wave64.
// Wherever no rule applies, ggml's pick stands. Every rule wants the CU count
// and was measured on whole k-blocks (the picks step k32 / k64).
inline Linear::PipeParamsTile amdRefinedTileParams(
    uint32_t M, uint32_t N, uint32_t K, Dtype iDtype, Dtype wDtype, eva::Device device)
{
    const Linear::PipeParamsTile t = ggmlMulmmTileParams(M, N, iDtype, wDtype, device);
    const uint32_t cores = device.computeBlockCount();
    if (t.tK == 0 || t.sgSize != 64 || cores == 0 || K % 64 != 0)
        return t;

    uint32_t wgM, wgN, wgK, sgM, sgN;
    uint32_t wgSize = 128;

    // UMA iGPUs: the weight stream dominates, so tiles go M-fat with
    // k64 blocks and never split. Discrete parts price weight re-reads
    // with VRAM + caches instead and stay on ggml's pick, as do low CU
    // counts.
    if (device.deviceType() != eva::DEVICE_TYPE::INTEGRATED_GPU || cores < 16u)
        return t;

    if (N <= 512u && M <= 256u)   // narrow layers, small M: at any CU count
    {
        wgM = 32;
        wgN = 32;
        wgK = 64;
        sgM = 32;
        sgN = 32;
        wgSize = 64;
    }
    else if (cores >= 32u)   // >= 32 CUs: one tile per layer width
    {
        if (N >= 8192u)   // widest layers: one fat M band of 32-wide
        {                 // columns, so the weight streams once per band
            wgK = (M >= 1024u) ? 32u : 64u;
            if (M <= 192u)
            {
                wgM = 192;
                wgN = 32;
                sgM = 96;
                sgN = 16;
                wgSize = 256;
            }
            else
            {
                wgM = 256;
                wgN = 32;
                sgM = 256;
                sgN = 16;
            }
        }
        else if (N <= 512u)   // narrow layers, bigger M
        {
            wgM = 128;
            wgN = 128;
            wgK = 64;
            sgM = 128;
            sgN = 16;
            wgSize = 512;
        }
        else   // mid widths (q/o, down-proj class)
        {
            // One M band pays only while the grid stays wide and deep;
            // narrow or shallow layers keep the small square.
            if (M <= 256u)
            {
                if (K >= 2048u && N >= 2048u)
                {
                    wgM = 192;
                    wgN = 64;
                    wgK = 64;
                    sgM = 96;
                    sgN = 16;
                    wgSize = 512;
                }
                else
                {
                    wgM = 64;
                    wgN = 64;
                    wgK = 64;
                    sgM = 64;
                    sgN = 16;
                    wgSize = 256;
                }
            }
            else if (M < 1024u)
            {
                wgM = 256;
                wgN = 128;
                wgK = 64;
                sgM = 256;
                sgN = 16;
                wgSize = 512;
            }
            else
            {
                wgM = 96;
                wgN = 128;
                wgK = 64;
                sgM = 96;
                sgN = 32;
                wgSize = 256;
            }
        }
    }
    else                 // < 32 CUs: one general tile, plus a
    {                    // narrow-N and a mid-M case
        if (N <= 512u)   // narrow layers, bigger M
        {
            wgM = 64;
            wgN = 128;
            wgK = 64;
            sgM = 32;
            sgN = 128;
        }
        else if (M > 256u && M < 2048u && (M < 1024u || K >= 8192u))
        {   // mid M rides a taller-N tile
            wgM = 128;
            wgN = 256;
            wgK = 64;
            sgM = 32;
            sgN = 256;
            wgSize = 256;
        }
        else   // the general tile
        {
            wgM = 192;
            wgN = 128;
            wgK = 64;
            sgM = 48;
            sgN = 128;
            wgSize = 256;
        }
    }

    return refineCoopmatTile(t, wgSize, wgM, wgN, wgK, sgM, sgN, device);
}

// The parts with tiles of their own on RADV, by PCI device id.
constexpr uint32_t amdStrixPointDeviceId = 0x150eu;   // Strix Point (Radeon 890M)
constexpr uint32_t amdStrixHaloDeviceId = 0x1586u;    // Strix Halo (Radeon 8060S)
constexpr uint32_t amdNavi48DeviceId = 0x7550u;       // Navi 48 (RX 9070 XT)

// The chips whose RADV wave32 matrix fragments linear-cm-amd's lane schedule
// indexes directly, by id alone: a part outside the Strix tables' CU counts
// (amdLinearDevice) still takes the lane picks.
inline bool amdLinearChip(uint32_t id)
{
    return id == amdNavi48DeviceId || id == amdStrixHaloDeviceId || id == amdStrixPointDeviceId;
}

// A wide and large weight grid: several M tiles, at least 8 N tiles per M tile,
// 16M+ weight elements. M-first order then gives consecutive workgroups the
// same W tile. A single M or N tile has only one order.
inline bool amdWideWeightGrid(const Linear::TileGrid& grid, uint32_t N, uint32_t K)
{
    return grid.tilesM > 1 && grid.tilesN >= 8ull * grid.tilesM && uint64_t(N) * K >= (16u << 20);
}

// Whether linear-cm visits its tiles M-first (rowMajor) for this tile: the lane
// chips' 16x16x16 coopmat at wave64, over a wide weight grid; Strix Point also
// from 2 N tiles per M tile on an N-fat tile over 4M+ weight elements. The
// caller gates the rest (fp16 operands and output, fp32 accumulation, no split).
inline bool useAmdMFirst(uint32_t M, uint32_t N, uint32_t K, const Linear::PipeParamsTile& t, eva::Device device)
{
    if (device.vendorID() != eva::VENDOR_ID::AMD || !amdLinearChip(device.deviceID()) || t.sgSize != 64 || t.tM != 16 ||
        t.tN != 16 || t.tK != 16)
        return false;
    const Linear::TileGrid grid(M, N, t.wgM, t.wgN);
    return amdWideWeightGrid(grid, N, K) ||
           (device.deviceID() == amdStrixPointDeviceId && grid.tilesM > 1 && grid.tilesN >= 2ull * grid.tilesM &&
            t.wgN > t.wgM && uint64_t(N) * K >= (4u << 20));
}

// The RADV pick for one shape on the lane chips, for fp16 operands and output
// with fp32 accumulation (the caller's gate): a tile of linear-cm-amd's lane
// schedule, or a linear-cm geometry (RadvPick::cm) where that kernel wins. No
// pick: the cm tile already selected stands. `splits` is the resolved split
// count; `fullResidual` an unsplit layer whose whole activation is a residual
// covering O, which the lane kernel can fuse.
inline std::optional<Linear::RadvPick> amdLinearLaneTile(
    uint32_t M, uint32_t N, uint32_t K, uint32_t splits, eva::Device device, bool fullResidual = false)
{
    using Pick = Linear::RadvPick;
    using Order = Linear::LaneOrder;
    const uint32_t id = device.deviceID(), cu = device.computeBlockCount();
    // linear-cm-amd directly indexes the RADV wave32 matrix fragments on these chips.
    if (device.driverID() != eva::DRIVER_ID::MESA_RADV || !amdLinearChip(id) || !cu || device.minSubgroupSize() > 32 ||
        device.maxSubgroupSize() < 32)
        return {};
    // Use the ordinary CM loaders for narrow outputs and incomplete K fragments.
    if (N < 64 || K % 16u != 0)
        return {};

    const bool uma = device.deviceType() == eva::DEVICE_TYPE::INTEGRATED_GPU;
    const bool smallUma = uma && cu < 32;
    const bool deep = K >= 8192 && K >= 4ull * N;
    const bool fits160 = CEIL_DIV(uint64_t(M), 160u) * 160u - M <= 16u;
    const Linear::TileGrid base(M, N, 64, 128);
    const uint32_t cmTiles = CEIL_DIV(base.tilesM, 2u) * base.tilesN;
    if (!uma && N > 64u && N == K && K <= 2048u && cmTiles > cu && cmTiles < 2u * cu)
        return Pick::cm(256, 128, 128, 32, 64, 64);
    const uint64_t groups = uint64_t(base.tilesM) * base.tilesN * splits;
    const uint64_t target = 2ull * cu;
    // ( wgSize, wgM, wgN, wgK, sgN, stages, order, packed, fuseResidual )
    Pick t{ 128, 64, 128, 64, 32, 1, Order::Blocks, true };

    if (smallUma && splits == 1 && deep && 3ull * base.tilesM >= 2ull * base.tilesN && M >= 512)
    {
        // The raw prefetch loop reads whole N and K tiles. It clamps the last M tile.
        if (id != amdStrixPointDeviceId || N % 128 || K % 64 || !fits160)
            return {};
        t = Pick::cm(256, 160, 128, 64, 32, 32, true, true);
    }
    else if (smallUma && fullResidual && M <= 64 && K >= 2ull * N && K % 128 == 0)
    {
        t = K >= 4ull * N ? Pick::cm(128, 64, 32, 64, 32, 32) : Pick::cm(128, 64, 64, 128, 32, 32);
    }
    else if (smallUma && N >= 3ull * K && 2ull * M >= K && K >= 1024 && !amdWideWeightGrid(base, N, K) &&
             device.maxSubgroupSize() >= 64)
    {
        t = Pick::cm(128, 128, 128, 32, 64, 64, true);
    }
    else if (!uma && M <= 64 && groups < target && K >= 2ull * N && K >= 1024)
    {
        // Split a narrow output into more groups before increasing the K depth.
        if (fullResidual || K < 2048)
            t = { 64, 16, 32, 128, 16, 0, Order::Blocks, true, fullResidual };
        else if (K >= 4ull * N)
            t = { 64, 32, 16, 256, 16, 0, Order::Blocks, true };
        else
            t = { 32, 16, 16, 256, 16, 0, Order::Blocks, true };
    }
    else
    {
        if (smallUma && amdWideWeightGrid(base, N, K))
        {
            // A tall M tile reloads W fewer times. Prefer 160 rows when at most one fragment is padding.
            if (M >= 256 && fits160)
                t = { 128, 160, 128, 32, 32, 1, Order::Blocks, true };
            else if (3ull * M >= 2ull * CEIL_DIV(M, 256u) * 256u)
                t = { 256, 256, 128, 64, 32, 1, Order::Blocks, true };
            else
                t.packed = false;
        }
        else
        {
            // Aim for two groups per CU. Trim M padding before reducing the tile width.
            for (uint32_t rows : { 64u, 32u, 16u })
            {
                t.wgM = rows;
                const Linear::TileGrid grid(M, N, rows, t.wgN);
                if (!grid.smallM && uint64_t(grid.tilesM) * grid.tilesN * splits >= target)
                    break;
            }
            if (t.wgM == 16 && K >= 128)
            {
                const uint64_t mGroups = uint64_t(CEIL_DIV(M, 16u)) * splits;
                for (uint32_t width : { 64u, 32u, 16u })
                {
                    if (mGroups * CEIL_DIV(N, t.wgN) >= target)
                        break;
                    t = { width * 2, 16, width, 128, 16, 0, Order::Blocks, true };
                }
            }
            if (K <= 64 && smallUma)
                t.packed = false;
        }
        const Linear::TileGrid grid(M, N, t.wgM, t.wgN);
        if (grid.tilesM > 1 && grid.tilesN > 1)
        {
            if (splits > 1 || (amdWideWeightGrid(grid, N, K) && (!uma || smallUma || grid.tilesM >= 8)) ||
                (smallUma && (deep || (grid.tilesM >= 6 && N >= 1024))) ||
                (!uma && !deep && uint64_t(N) * K >= (4u << 20)))
                t.order = Order::MFirst;
            else if (!uma && deep)
                t.order = Order::NFirst;
        }
        if (smallUma && splits == 1 && t.packed)
        {
            // Two N waves share the same A rows.
            if (t.wgM == 16 && t.wgN == 2 * t.sgN && !grid.smallM)
                t.stages = 1;

            // Keep the visit order and M padding. Skip a partial third round of workgroups.
            if (t.wgM == 64 && N >= 2 * t.wgN && grid.tilesM % 2 == 0)
            {
                const uint64_t groups128 = uint64_t(grid.tilesM / 2) * grid.tilesN;
                if (groups128 == target || groups128 >= target + cu)
                    t.wgM = 128;
            }
        }
    }
    const auto limit = device.maxComputeWorkGroupCount();
    if (CEIL_DIV(N, t.wgN) > limit[0] || CEIL_DIV(M, t.wgM) > limit[1] ||
        (t.packed && (CEIL_DIV(K, 16u) > limit[0] || CEIL_DIV(N, 128u) * 8ull > limit[1])))
        return {};
    return t;
}

// RX 9070 XT / RADV, the cm tile where no lane pick applies: keep K64, and
// spread each tile's cooperative loads over more waves when the dispatch
// underfills the device. Split-K is already fixed; counting its workgroups
// avoids exchanging useful occupancy for larger groups. Every other device
// keeps its tile.
inline Linear::PipeParamsTile amdNavi48CmTile(
    uint32_t M, uint32_t N, uint32_t K, uint32_t splitSize, Linear::PipeParamsTile t, eva::Device device)
{
    const uint32_t cores = device.computeBlockCount();
    if (t.tK == 0 || t.sgSize != 64 || device.vendorID() != eva::VENDOR_ID::AMD ||
        device.driverID() != eva::DRIVER_ID::MESA_RADV || device.deviceID() != amdNavi48DeviceId || cores != 64u)
        return t;

    const auto original = t;
    if (K <= t.wgK)
        return t;
    const Linear::TileGrid grid(M, N, t.wgM, t.wgN);
    // Keep K32 for deep K when the second wave does not fill the GPU.
    if (t.iDtype == Dtype::Fp32 && K >= 8192u && K >= 4ull * N && grid.tiles() > cores && grid.tiles() < 2u * cores)
        return t;
    t.wgK = 64;
    if (t.wgM >= 64 && t.wgN >= 64 && Linear::TileGrid(M, N, t.wgM, t.wgN).tiles() <= cores / CEIL_DIV(K, splitSize))
    {
        const bool aligned = K % t.wgK == 0 && splitSize % t.wgK == 0;
        t.wgSize = aligned ? 256u : 512u;
        t.sgM = t.wgM / 2;
        t.sgN = t.wgN / (aligned ? 2u : 4u);
    }
    return coopmatTileUsable(t, device) ? t : original;
}

// The Strix part whose table a device takes. The tables were measured per
// part, so the CU count is part of the match: the 12-CU 880M shares Point's id
// and Halo's 16-CU part needs different tiles, so both are Other and take the
// general rules.
enum class AmdLinearDevice { Other, StrixPoint, StrixHalo };

inline AmdLinearDevice amdLinearDevice(eva::Device device)
{
    if (device.vendorID() != eva::VENDOR_ID::AMD || device.driverID() != eva::DRIVER_ID::MESA_RADV)
        return AmdLinearDevice::Other;
    switch (device.deviceID())
    {
    case amdStrixPointDeviceId:
        if (device.computeBlockCount() == 16u)
            return AmdLinearDevice::StrixPoint;
        break;
    case amdStrixHaloDeviceId:
        if (device.computeBlockCount() >= 32u)
            return AmdLinearDevice::StrixHalo;
        break;
    default:
        break;
    }
    return AmdLinearDevice::Other;
}

// linear-cm-amd's cooperative loaders for a tile (its `aligned`): 1 whole
// k-blocks (K and the split span multiples of wgK), 2 masked 8-wide loads,
// 3 masked 4-wide loads, 0 scalar masked loads.
inline uint32_t amdStrixLoadWidth(uint32_t K, uint32_t wgK, uint32_t splitSize)
{
    if (K % wgK == 0u && splitSize % wgK == 0u)
        return 1u;
    if (K % 8u == 0u && splitSize % 8u == 0u)
        return 2u;
    return (K % 4u == 0u && splitSize % 4u == 0u) ? 3u : 0u;
}

// The largest count up to splitCount whose 256-rounded span (ggmlSplitSize)
// leaves the last split non-empty.
inline uint32_t amdShrinkSplitCount(uint32_t K, uint32_t splitCount)
{
    while (splitCount > 1u && ggmlSplitSize(K, splitCount) * (splitCount - 1u) >= K)
        splitCount--;
    return splitCount;
}

// The deep down-projection grid amdHaloStagedTile runs as 128x128 tiles split
// in two (amdHaloStagedSplitCount): K >= 8192, 16 N tiles of 128, and M in
// 513..640 (4 bands of 160 rows, or 5 of 128).
inline bool amdHaloDeepDown(uint32_t M, uint32_t N, uint32_t K)
{
    return K >= 8192u && CEIL_DIV(N, 128u) == 16u && CEIL_DIV(M, 160u) == 4u && CEIL_DIV(M, 128u) == 5u;
}

// The cooperative schedule's dispatch order for a tile without a measured pick
// (StrixTile::groupM; 0: N tiles first): groups of up to 8 M tiles first on the
// wide-layer square tile, and on K >= 2048 grids of 16..32 N tiles that have
// at least 4 M tiles (5 for 32-row tiles).
inline uint32_t amdHaloGroupM(uint32_t M, uint32_t N, uint32_t K, const Linear::PipeParamsTile& t)
{
    if (t.tK == 0u)
        return 0;
    const Linear::TileGrid g(M, N, t.wgM, t.wgN);
    if (N >= 8192u && t.wgM == 128u && t.wgN == 128u)   // the wide-layer square tile (amdHaloStagedTile)
        return std::min(g.tilesM, 8u);
    if (K < 2048u)
        return 0;
    const uint32_t minTilesM = t.wgM > 32u ? 4u : 5u;
    if (g.tilesM < minTilesM || g.tilesN < 16u || g.tilesN > 32u)
        return 0;
    return std::min(g.tilesM, 8u);
}

// A measured Halo tile. wgM == 0: no pick.
struct AmdHaloPick
{
    // ( wgM, wgN, wgK, sgM, sgN, wgSize, split, groupM, sgSize, schedule )
    uint32_t wgM = 0, wgN = 0, wgK = 0, sgM = 0, sgN = 0, wgSize = 0;
    uint32_t split = 1, groupM = 0;
    uint32_t sgSize = 0;     // 0 keeps the device default
    uint32_t schedule = 0;   // Linear::StrixSchedule bits
};

// Strix Halo's measured picks: tiles of linear-cm-amd's cooperative schedule on
// Fragments weights, first by the layers they were measured on (the action
// expert at M 32..64, the vision tower, the prefix), then by shape range.
// `io16` is fp16 input and output. No pick (wgM == 0) leaves the shape to
// amdHaloStagedTile. The picks need the 16x16x16 coopmat at wave64,
// K % 8 == 0 and pipeline robustness.
inline AmdHaloPick amdHaloPick(
    uint32_t M, uint32_t N, uint32_t K, bool accF16, bool io16, const Linear::PipeParamsTile& t, eva::Device device)
{
    constexpr AmdHaloPick none{};
    constexpr uint32_t prefetch = Linear::SchedulePrefetch;
    constexpr uint32_t prefetchVec = prefetch | Linear::ScheduleVectorInput;
    constexpr uint32_t prefetchVec2 = prefetchVec | Linear::ScheduleDoubleInput;
    constexpr uint32_t stream = Linear::ScheduleInputStream;
    constexpr uint32_t streamCursor = stream | Linear::ScheduleRowCursor;
    constexpr uint32_t interleave = Linear::ScheduleInterleave;
    if (amdLinearDevice(device) != AmdLinearDevice::StrixHalo || t.tK != 16u || t.tN != 16u || t.tM != 16u ||
        t.sgSize != 64u || K % 8u != 0u || !device.supportsPipelineRobustness())
        return none;

    // The four general tiles, by ( split, groupM ).
    const auto t32 = [](uint32_t s, uint32_t g = 0) { return AmdHaloPick{ 32, 128, 64, 32, 64, 128, s, g }; };
    const auto t64 = [](uint32_t s, uint32_t g = 0) { return AmdHaloPick{ 64, 64, 64, 32, 64, 128, s, g }; };
    const auto t6432 = [](uint32_t s) { return AmdHaloPick{ 64, 32, 64, 64, 32, 64, s, 0 }; };
    const auto t48 = [](uint32_t s) { return AmdHaloPick{ 48, 128, 64, 48, 64, 128, s, 0 }; };

    if (!accF16 && io16 && M == 666u && K == 16384u && N == 2048u)
        return AmdHaloPick{ 48, 128, 64, 48, 64, 128, 1, 0, 64, interleave };

    // ACT (one 3x480x640 camera: 302 encoder tokens, 100-action chunk) on fp32 activations,
    // measured in the full forward: unsplit tiles that fuse the epilogue, except the K 3200
    // down projections, which keep a split.
    if (!accF16 && !io16 && (M == 100u || M == 300u || M == 302u) && (K == 512u || K == 3200u))
    {
        if (M == 302u && K == 512u && N == 1536u)
            return AmdHaloPick{ 48, 128, 128, 48, 16, 256, 1, 0, 32, stream };   // encoder q, k, v
        if ((M == 302u || M == 300u) && K == 512u && N == 512u)
            return AmdHaloPick{ 16, 128, 128, 16, 16, 256, 1, 0, 32, stream };   // encoder o, image projection
        if (M == 302u && K == 512u && N == 3200u)
            return AmdHaloPick{ 32, 64, 32, 32, 32, 64, 1, 0, 32, stream };   // encoder FFN up
        if (M == 302u && K == 3200u && N == 512u)
            return AmdHaloPick{ 16, 128, 128, 16, 32, 128, 2, 0, 32, stream };   // encoder FFN down
        if (M == 302u && K == 512u && N == 1024u)
            return AmdHaloPick{ 48, 32, 32, 48, 32, 64, 1, 0, 64, prefetch };   // decoder k, v
        if (M == 100u && K == 512u && N == 512u)
            return AmdHaloPick{ 16, 16, 128, 16, 16, 64, 1, 0, 64, prefetchVec };   // decoder o
        if (M == 100u && K == 512u && N == 3200u)
            return AmdHaloPick{ 64, 128, 64, 32, 32, 256, 1, 8, 32, prefetch };   // decoder FFN up
        if (M == 100u && K == 3200u && N == 512u)
            return AmdHaloPick{ 16, 64, 128, 16, 32, 64, 4, 0, 32, stream };   // decoder FFN down
    }
    // The same layers on fp16 activations, measured in the full forward: smaller tiles at
    // wave32, mostly streaming the input. The Linear layers take 0.84 -> 0.60 ms.
    if (!accF16 && io16 && (M == 100u || M == 300u || M == 302u) && (K == 512u || K == 3200u))
    {
        if (M == 302u && K == 512u && N == 1536u)
            return AmdHaloPick{ 32, 64, 64, 32, 16, 128, 1, 0, 32, stream };   // encoder q, k, v
        if (M == 302u && K == 512u && N == 512u)
            return AmdHaloPick{ 16, 32, 64, 16, 32, 32, 1, 0, 32, stream };   // encoder o
        if (M == 300u && K == 512u && N == 512u)
            return AmdHaloPick{ 16, 32, 128, 16, 32, 64, 1, 0, 64, stream };   // image projection
        if (M == 302u && K == 512u && N == 3200u)
            return AmdHaloPick{ 32, 64, 32, 32, 32, 64, 1, 0, 32, stream };   // encoder FFN up
        if (M == 302u && K == 3200u && N == 512u)
            return AmdHaloPick{ 16, 64, 64, 16, 64, 32, 4, 0, 32, stream };   // encoder FFN down
        if (M == 302u && K == 512u && N == 1024u)
            return AmdHaloPick{ 16, 32, 64, 16, 32, 64, 1, 0, 64, stream };   // decoder k, v
        if (M == 100u && K == 512u && N == 512u)
            return AmdHaloPick{ 16, 16, 64, 16, 16, 32, 1, 8, 32, prefetch };   // decoder o
        if (M == 100u && K == 512u && N == 3200u)
            return AmdHaloPick{ 64, 32, 32, 16, 32, 128, 1, 8, 32, prefetchVec };   // decoder FFN up
        if (M == 100u && K == 3200u && N == 512u)
            return AmdHaloPick{ 16, 32, 128, 16, 16, 64, 1, 0, 32, prefetchVec2 };   // decoder FFN down
    }

    if (M >= 32u && M <= 64u)
    {
        if (K == 1024u && N == 8192u)
            return AmdHaloPick{ 64, 32, 128, 32, 16, 128, 1, 0, 32, prefetchVec2 };   // gate+up
        if (K == 1024u && N == 2048u)
            return AmdHaloPick{ 16, 64, 128, 16, 16, 128, 1, 0, 32, prefetchVec };   // q
        // k, v
        if (K == 1024u && N == 256u)
        {
            if (!accF16 && io16 && (M == 50u || M == 51u))
                return AmdHaloPick{ 16, 16, 256, 16, 16, 32, 1, 0, 32, streamCursor };
            return AmdHaloPick{ 16, 16, 128, 16, 16, 32, 1, 0, 32, prefetch };
        }
        if (K == 2048u && N == 1024u)
            return AmdHaloPick{ 16, 32, 128, 16, 16, 128, 1, 0, 64, prefetchVec };   // o
        if (K == 4096u && N == 1024u)
            return AmdHaloPick{ 16, 64, 128, 16, 16, 128, 1, 0, 32, prefetchVec };   // down
    }
    else if (M >= 256u && M <= 576u && K == 1152u)   // vision tower, two 256-patch views
    {
        if (N == 1152u)
            return AmdHaloPick{ 48, 64, 64, 48, 32, 64, 1, 8, 32, stream };   // q, k, v, o
        if (N == 4304u && io16)
            return AmdHaloPick{ 128, 96, 32, 128, 48, 128, 1, 8, 64 };
    }
    else if (M >= 512u && M < 1024u && K == 2048u && N == 32768u)   // prefix gate+up
    {
        if (!io16)
            return AmdHaloPick{ 96, 256, 64, 96, 32, 256, 1, 8, 32 };
        if (!accF16 && (M == 529u || M == 666u))
            return AmdHaloPick{ 112, 128, 64, 112, 32, 128, 1, 8, 32, stream };
        return M <= 600u ? AmdHaloPick{ 96, 128, 64, 96, 32, 128, 1, 8, 32, stream }
                         : AmdHaloPick{ 96, 128, 64, 48, 64, 128, 1, 8, 32, stream };
    }
    else if (io16 && M >= 512u && M < 1024u && K == 2048u && N == 256u)   // prefix k, v
        return AmdHaloPick{ 16, 128, 64, 16, 32, 128, 4, 8, 32, stream };
    else if (io16 && M >= 512u && M <= 600u && K == 2048u && N == 2048u)   // prefix q, o
        return AmdHaloPick{ 96, 128, 64, 48, 32, 256, 1, 8, 32, stream };
    else if (io16 && M >= 512u && M <= 600u && K == 16384u && N == 2048u)   // prefix down
        return AmdHaloPick{ 32, 128, 64, 32, 64, 64, 1, 8, 32, stream };

    if (N >= 8192u)
    {
        if (io16 && M >= 512u && M < 1024u && K >= 1024u)
            return AmdHaloPick{ 96, 128, 64, 48, 64, 256, 1, 8 };
        if (M >= 256u)
            return K >= 1024u ? AmdHaloPick{ 128, 128, 32, 64, 64, 256, 1, 8 } : none;
        if (M <= 64u)
            return t64(1);
        return M <= 100u ? AmdHaloPick{ 128, 128, 64, 64, 64, 256, 1, 0 } : none;
    }

    if (N == 256u && K >= 2048u && M >= 512u && M < 1024u)
    {
        const Linear::TileGrid grid(M, N, 48u, 128u);
        return AmdHaloPick{ 48, 128, 64, 48, 64, 128, grid.tiles() >= device.computeBlockCount() ? 1u : 4u, 8 };
    }
    if (N <= 512u)
        return M > 50u && (K >= 2048u || N == 512u) ? t6432(4) : none;
    if (K < 2048u)
    {
        if (M <= 50u)
            return (N >= 2048u && K == 1024u) ? t6432(2) : none;
        if (K < 1024u && M < 100u)
            return none;
        if (M < 256u)
            return N > 2048u ? t64(1) : (N == 2048u ? t6432(1) : none);
        if (K >= 768u && M <= 512u)
            return none;
        return t64(M <= 512u ? 2 : 1, 8);
    }
    if (M <= 50u)
        return t6432(N >= 2048u ? 2 : 4);
    if (M < 256u)
        return t64(N >= 2048u ? 2 : 4);
    if (N >= 2048u)
    {
        const uint32_t wgs32 = CEIL_DIV(M, 32u) * CEIL_DIV(N, 128u);
        if (accF16 && wgs32 > 320u && wgs32 <= 360u)
            return t48(1);
        if (!accF16 && wgs32 > 320u)
            return t48(M >= 900u && K >= 8192u ? 4 : 1);
        return t32(M < 512u ? 2 : (M >= 785u && K >= 8192u ? 4 : 1));
    }
    return t32(M < 785u ? 2 : 1);
}

// Strix Halo shapes without a measured pick (K % 64 == 0): the counterpart of
// amdRefinedTileParams's >= 32-CU rules for the cooperative schedule on Rows weights,
// by the same layer classes. ggml's pick `t` stands at other subgroup sizes
// and where the device cannot run the tile.
inline Linear::PipeParamsTile amdHaloStagedTile(
    uint32_t M, uint32_t N, uint32_t K, const Linear::PipeParamsTile& t, uint32_t cores, bool stageF32,
    eva::Device device)
{
    if (t.sgSize != 64)
        return t;   // other subgroup sizes: ggml's pick stands

    uint32_t wgM, wgN, wgK, sgM, sgN;
    uint32_t wgSize = 128;

    if (N <= 512u && M <= 256u)   // narrow layers, small M
    {
        // A half-width tile while the grid stays under three workgroups per CU.
        const bool half =
            !stageF32 && K >= 1024u && K % 128u == 0u && Linear::TileGrid(M, N, 32u, 16u).tiles() < cores * 3u;
        if (half)
        {
            wgM = 32;
            wgN = 16;
            wgK = K < 2048u && N >= 256u ? 64 : 128;
            sgM = 32;
            sgN = 16;
            wgSize = 64;
        }
        else
        {
            wgM = 32;
            wgN = 32;
            wgK = 64;
            sgM = 32;
            sgN = 32;
            wgSize = 64;
        }
    }
    else if (N >= 8192u)   // widest layers: fat M bands of 32-wide columns,
    {                      // so the weight streams once per band
        // The band height of least cost over M (cost per band of wgM rows).
        struct Band
        {
            uint32_t wgM, cost;
        };
        constexpr Band bands[] = { { 64, 84 }, { 128, 140 }, { 160, 159 }, { 192, 187 }, { 224, 207 }, { 256, 252 } };
        Band best = bands[std::size(bands) - 1];
        if (M < 1024u)
            for (const Band& b : bands)
                if ((b.wgM != 64u || CEIL_DIV(N, 128u) <= cores * 2u) &&
                    CEIL_DIV(M, b.wgM) * b.cost < CEIL_DIV(M, best.wgM) * best.cost)
                    best = b;

        wgM = best.wgM;
        wgN = 32;
        sgN = 16;
        if (M >= 384u)
        {
            wgM = 128;
            wgN = 128;
            wgK = 64;
            sgM = 64;
            sgN = 64;
            wgSize = 256;
        }
        else if (wgM == 256u)
        {
            wgK = 32;
            sgM = 256;
        }
        else if (wgM == 64u)
        {
            wgN = 16;
            wgK = K % 128u == 0u ? 128 : 64;
            sgM = 64;
            sgN = 16;
            wgSize = 64;
        }
        else
        {
            wgK = 64;
            sgM = wgM / 2;
            wgSize = 256;
        }
    }
    else if (N <= 512u)   // narrow layers, bigger M
    {
        wgM = 128;
        wgN = 128;
        wgK = 64;
        sgM = 32;
        sgN = 64;
        wgSize = 512;
    }
    else   // mid widths (q/o, down-proj class)
    {
        if (M <= 256u)
        {
            if (K >= 2048u && N >= 2048u)
            {
                wgM = 192;
                wgN = 64;
                wgK = 64;
                sgM = 96;
                sgN = 16;
                wgSize = 512;
            }
            else
            {
                wgM = 64;
                wgN = 64;
                wgK = 64;
                sgM = 64;
                sgN = 16;
                wgSize = 256;
            }
        }
        else if (M < 1024u && K >= 2048u)
        {
            // cost[bands - 1]: the cost of covering M in that many bands of
            // wgM rows (0: no entry). The cheapest band height wins.
            struct Steps
            {
                uint32_t wgM;
                uint32_t cost[8];
            };
            constexpr Steps steps[] = {
                { 128, { 125, 179, 280, 416, 474, 514, 551, 706 } }, { 160, { 137, 206, 414, 460, 498, 656, 677, 0 } },
                { 192, { 150, 235, 467, 533, 572, 740, 0, 0 } },     { 224, { 160, 263, 577, 616, 647, 0, 0, 0 } },
                { 256, { 0, 280, 651, 705, 0, 0, 0, 0 } },
            };
            uint32_t bestCost = UINT32_MAX;
            wgM = 256;
            for (const Steps& s : steps)
            {
                const uint32_t cost = s.cost[CEIL_DIV(M, s.wgM) - 1];
                if (cost != 0u && cost < bestCost)
                {
                    bestCost = cost;
                    wgM = s.wgM;
                }
            }
            wgN = 128;
            wgK = 64;
            if (wgM == 256u)
            {
                sgM = 64;
                sgN = 64;
                wgSize = 512;
            }
            else
            {
                sgM = wgM;
                sgN = 32;
                wgSize = 256;
            }
            if (wgM == 160u && amdHaloDeepDown(M, N, K))   // split in two (amdHaloStagedSplitCount)
            {
                wgM = 128;
                sgM = 64;
                sgN = 64;
                wgSize = 256;
            }
        }
        else if (M < 1024u)
        {
            wgM = 256;
            wgN = 128;
            wgK = 64;
            sgM = 64;
            sgN = 64;
            wgSize = 512;
        }
        else
        {
            wgM = 96;
            wgN = 128;
            wgK = 64;
            sgM = 96;
            sgN = 32;
            wgSize = 256;
        }
    }

    return refineCoopmatTile(t, wgSize, wgM, wgN, wgK, sgM, sgN, device);
}

// The split count of a Halo tile without a measured pick. A refined tile: the
// deep down-projection splits in two; small-M layers on tiles up to 64 rows
// (M <= 256, N < 8192, K >= 1024) split toward 1.2 workgroups per CU, 6 per CU
// on the 32x16 k64 tile; the rest never split. ggml's cm tile with a K tail
// (K % 64 != 0, K % 8 == 0, K >= 4096) splits toward 2 workgroups per CU.
// Everything else takes ggml's guess.
inline uint32_t amdHaloStagedSplitCount(
    uint32_t M, uint32_t N, uint32_t K, const Linear::PipeParamsTile& t, uint32_t cores, eva::Device device)
{
    const uint32_t tiles = Linear::TileGrid(M, N, t.wgM, t.wgN).tiles();
    const auto shrink = [&](uint32_t splits) { return amdShrinkSplitCount(K, std::min(std::max(splits, 1u), 8u)); };

    if (cmRefinedTile(t))
    {
        if (t.wgM == 128u && t.wgN == 128u && t.wgK == 64u && t.sgM == 64u && amdHaloDeepDown(M, N, K))
            return 2;
        if (t.wgM > 64u || M > 256u || N >= 8192u || K < 1024u)
            return 1;
        const bool halfK64 = t.wgM == 32u && t.wgN == 16u && t.wgK == 64u;
        const uint32_t target = halfK64 ? cores * 6u : cores * 6u / 5u;
        return shrink((target + tiles / 2u) / tiles);
    }
    if (t.tK != 0u && K % 64u != 0u && K % 8u == 0u && K >= 4096u)
        return shrink((2u * cores + tiles / 2u) / tiles);
    return ggmlGuessSplitCount(M, N, K, t, device);
}

// Strix Halo's tile for one shape, on linear-cm-amd's cooperative schedule: the
// measured pick, else the staged tile with its split and dispatch order. The
// plan (t.strix) carries the split count. Without the cm kernel, ggml's scalar
// pick and split stand.
inline Linear::PipeParamsTile amdHaloLinearTile(
    uint32_t M, uint32_t N, uint32_t K, Dtype iDtype, Dtype wDtype, Dtype oDtype, bool accF16, eva::Device device)
{
    Linear::PipeParamsTile t = ggmlMulmmTileParams(M, N, iDtype, wDtype, device);
    if (t.tK == 0u)
        return t;   // the scalar kernel

    Linear::StrixTile plan;
    const uint32_t cores = device.computeBlockCount();
    const bool io16 = iDtype == Dtype::Fp16 && oDtype == Dtype::Fp16;
    const AmdHaloPick pick = amdHaloPick(M, N, K, accF16, io16, t, device);
    if (pick.wgM != 0u)
    {
        t.wgM = pick.wgM;
        t.wgN = pick.wgN;
        t.wgK = pick.wgK;
        t.sgM = pick.sgM;
        t.sgN = pick.sgN;
        t.wgSize = pick.wgSize;
        if (pick.sgSize != 0u)
            t.sgSize = pick.sgSize;
        plan.schedule = pick.schedule;
        if (wDtype != Dtype::Fp16)   // these two run on fp16 weights only
            plan.schedule &= ~uint32_t(Linear::ScheduleRowCursor | Linear::ScheduleInterleave);
        plan.splits = amdShrinkSplitCount(K, pick.split);
        plan.groupM = pick.groupM;
        plan.weights = Linear::WeightLayout::Fragments;
        t.strix = plan;
        return t;
    }

    const bool stageF32 = iDtype == Dtype::Fp32 && wDtype == Dtype::Fp32;
    if (K % 64u == 0u)
        t = amdHaloStagedTile(M, N, K, t, cores, stageF32, device);
    plan.splits = amdHaloStagedSplitCount(M, N, K, t, cores, device);
    plan.groupM = amdHaloGroupM(M, N, K, t);
    t.strix = plan;
    return t;
}

// Strix Halo, a plain fp16 layer (no bias / activation / residual / scale, fp32
// accumulation, K not split): two layers leave the cooperative schedule's
// Fragments tiles. The prefix gate+up runs the lane schedule on PermuteN
// weights (the returned pick); the action expert's gate+up runs the KN
// schedule on a 64x64 k16 wave32 tile, taken only while `weight` starts at
// offset 0 of its buffer. Every other shape keeps `t` and its `plan`
// (t.strix).
inline std::optional<Linear::RadvPick> amdHaloPlainTile(
    uint32_t M, uint32_t N, uint32_t K, const Tensor& weight, Linear::PipeParamsTile& t, Linear::StrixTile& plan,
    eva::Device device)
{
    if (M >= 768 && M < 1024 && K == 2048 && N == 32768)
    {
        plan.weights = Linear::WeightLayout::PermuteN;
        return amdLinearLaneTile(M, N, K, 1, device);
    }
    if ((M == 50 || M == 51) && K == 1024 && N == 8192 && weight.buffer().offset == 0)
    {
        t.wgM = 64;
        t.wgN = 64;
        t.wgK = 16;
        t.sgM = M == 50 ? 32 : 16;
        t.sgN = M == 50 ? 32 : 64;
        t.wgSize = 128;
        t.sgSize = 32;
        plan.weights = Linear::WeightLayout::Kn;
        plan.groupM = 0;
        plan.schedule = 0;
    }
    return {};
}

// Strix Point's tile for one shape: amdRefinedTileParams's rule, then the measured
// picks for linear-cm-amd's cooperative schedule, by the layers they were
// measured on. A pick never splits and carries its weight layout, dispatch
// order and schedule options (t.strix). The picks need fp32 accumulation, the
// 16x16x16 coopmat at wave64 and pipeline robustness.
inline Linear::PipeParamsTile amdPointLinearTile(
    uint32_t M, uint32_t N, uint32_t K, Dtype iDtype, Dtype wDtype, bool accF16, eva::Device device)
{
    Linear::PipeParamsTile t = amdRefinedTileParams(M, N, K, iDtype, wDtype, device);
    if (accF16 || t.tK != 16u || t.tN != 16u || t.tM != 16u || t.sgSize != 64u || !device.supportsPipelineRobustness())
        return t;

    struct PointTile
    {
        // ( wgM, wgN, wgK, sgM, sgN, wgSize, groupM, fragments, sgSize, schedule )
        uint32_t wgM = 0, wgN = 0, wgK = 0, sgM = 0, sgN = 0, wgSize = 0, groupM = 0;
        bool fragments = false;   // W as Fragments; false: Rows
        uint32_t sgSize = 0;      // 0 keeps the device default
        uint32_t schedule = 0;    // Linear::StrixSchedule bits (Fragments weights only)
    };
    const PointTile pick = [&]() -> PointTile {
        constexpr PointTile none{};
        constexpr uint32_t streamCursor = Linear::ScheduleInputStream | Linear::ScheduleRowCursor;
        if (wDtype == Dtype::Fp32)   // ACT (fp32 weights, multiplied in fp16), at M 100, 300 and 302
        {
            if (M >= 256u && M <= 1024u)
            {
                if (K == 512u && N == 3200u)
                    return { 64, 64, 32, 64, 32, 128, 8, true };   // ffn linear1
                if (K == 3200u && N == 512u)
                    return { 64, 64, 32, 32, 32, 256, 0, false };
                if (K == 512u && N == 1024u)
                    return { 64, 128, 32, 64, 32, 256, 0, true };   // q, k
                if (K == 512u && N == 512u)
                    return { 64, 64, 32, 32, 32, 256, 0, true };   // v, out
            }
            else if (M >= 32u && M <= 128u)
            {
                if (K == 512u && N == 3200u)
                    return { 64, 128, 32, 64, 32, 256, 8, true };
                if (K == 3200u && N == 512u)
                    return { 32, 64, 32, 32, 64, 64, 0, true };
                if (K == 512u && N == 512u)
                    return { 32, 32, 32, 32, 32, 64, 0, true };
            }
            return none;
        }
        if (wDtype != Dtype::Fp16)
            return none;

        if (M >= 256u && M <= 1024u)   // vision tower and prefix
        {
            // ACT encoder ffn linear1 (bias + ReLU), measured at M 302 in the full forward;
            // fp32 input keeps the fp32-weight pick, the fastest there too.
            if (K == 512u && N == 3200u)
                return iDtype == Dtype::Fp16
                           ? PointTile{ 64, 64, 64, 64, 16, 128, 8, true, 32, streamCursor }
                           : PointTile{ 64, 64, 32, 64, 32, 128, 8, true };
            // ACT encoder self-attention in_proj (q, k, v stacked, bias), measured at M 302 in the
            // full forward with fp16 and fp32 input. A tile with sgM 80 was 2% faster with fp16
            // input and one with sgM 160 3% faster with fp32, but linear-cm-amd's prefetch and
            // stream schedules give NaN at those sgM.
            if (K == 512u && N == 1536u)
                return { 32, 192, 64, 32, 48, 128, 8, true, 32 };
            // ACT encoder self-attention out_proj (M 302) and image feature projection (M 300),
            // measured in the full forward, the fastest with fp32 input too.
            if (K == 512u && N == 512u)
                return { 32, 64, 64, 32, 16, 128, 8, true, 32, streamCursor };
            // ACT decoder cross-attention k, v from the encoder output, measured at M 302 in the
            // full forward with fp16 and fp32 input.
            if (K == 512u && N == 1024u)
                return { 32, 128, 32, 32, 32, 128, 8, true, 32 };
            // ACT encoder ffn linear2, measured at M 302 in the full forward, the fastest with
            // fp32 input too.
            if (K == 3200u && N == 512u)
                return { 32, 64, 32, 32, 32, 64, 8, true, 32, Linear::SchedulePrefetch };
            const bool fullBands =
                iDtype == Dtype::Fp16 ? M <= 576u : (M >= 312u && M <= 384u) || (M >= 520u && M <= 576u);
            if (K == 2048u && N == 32768u && iDtype == Dtype::Fp16 && M >= 768u && CEIL_DIV(M, 160u) * 160u - M <= 16u)
                return { 160, 128, 32, 160, 32, 128, 8, true, 32 };
            if (K == 2048u && N == 32768u && iDtype == Dtype::Fp16)   // pre gate+up, fp16 input, wave32
                return { 96, 128, 64, 96, 64, 64, 8, true, 32 };
            if (K == 2048u && N == 32768u)   // pre gate+up
                return fullBands ? PointTile{ 192, 64, 32, 96, 32, 256, 8, true }
                                 : PointTile{ 256, 64, 32, 128, 32, 256, 0, true };
            if (K == 588u && N == 1152u && iDtype == Dtype::Fp32)
                return { 64, 384, 64, 64, 96, 128, 8, true, 32 };
            if (K == 1152u && N == 2048u && iDtype == Dtype::Fp32)
                return { 96, 128, 32, 96, 64, 64, 8, false, 32 };
            // no groupM past M 560
            if (K == 16384u && N == 2048u && iDtype == Dtype::Fp16 && M >= 300u)
                return (M >= 380u && M <= 560u)
                           ? PointTile{ 128, 384, 64, 64, 96, 256, 8, true, 32 }
                           : PointTile{ 192, 256, 64, 96, 64, 256, 0, true, 32 };
            if (K == 16384u && N == 2048u)   // pre down
                return { 96, 128, 32, 96, 64, 128, 0, true };
            if (K == 2048u && N == 2048u && iDtype == Dtype::Fp16)
                return (M > 600u && M <= 720u)
                           ? PointTile{ 96, 96, 32, 96, 48, 64, 8, true, 32 }
                           : PointTile{ 80, 128, 64, 80, 64, 64, 8, true, 32 };
            if (K == 2048u && N == 2048u)   // pre q, o
                return (M >= 520u && M <= 576u)
                           ? PointTile{ 96, 64, 32, 96, 32, 128, 8, true }
                           : PointTile{ 64, 64, 32, 64, 32, 128, 8, true };
            if (K == 1152u && N == 1152u && iDtype == Dtype::Fp16)
                return { 80, 128, 64, 80, 64, 64, 0, true, 32 };
            if (K == 1152u && N == 1152u)   // vit q, k, v, o
                return { 128, 64, 32, 128, 32, 128, 0, true };
            if (K == 1152u && N == 4304u && iDtype == Dtype::Fp16)
                return { 128, 96, 32, 128, 48, 64, 8, true, 32 };
            if (K == 1152u && N == 4304u)   // vit fc1
                return { 256, 64, 32, 128, 64, 128, 0, true };
            if (K == 4304u && N == 1152u)
                return { 64, 384, 64, 64, 96, 128, 0, true, 32 };
        }
        else if (M >= 32u && M <= 128u)   // action expert
        {
            // ACT decoder ffn linear1 (bias + ReLU), measured at M 100 in the full forward;
            // fp32 input keeps the fp32-weight pick.
            if (K == 512u && N == 3200u)
                return iDtype == Dtype::Fp16
                           ? PointTile{ 64, 128, 64, 64, 32, 256, 0, true }
                           : PointTile{ 64, 128, 32, 64, 32, 256, 8, true };
            // ACT decoder cross-attention out_proj, measured at M 100 in the full forward with
            // fp16 and fp32 input.
            if (K == 512u && N == 512u)
                return { 32, 32, 64, 16, 16, 128, 4, true, 32, Linear::SchedulePrefetch | Linear::ScheduleVectorInput };
            if (K == 1024u && N == 1024u && iDtype == Dtype::Fp32)
                return { 16, 64, 32, 16, 64, 64, 8, true };
            if (K == 1024u && N == 8192u)   // ex gate+up
                return { 64, 128, 32, 64, 32, 256, 0, true };
            if ((K == 4096u || K == 2048u) && N == 1024u)   // ex down, o
                return { 16, 64, 64, 16, 32, 128, 0, true };
            if (K == 1024u && N == 2048u)   // ex q
                return { 16, 128, 64, 16, 64, 128, 0, true };
            if (K == 1024u && N == 256u)
                return { 16, 32, 64, 16, 32, 64, 0, false };
        }
        return none;
    }();
    if (pick.wgM != 0u)
    {
        t.wgM = pick.wgM;
        t.wgN = pick.wgN;
        t.wgK = pick.wgK;
        t.sgM = pick.sgM;
        t.sgN = pick.sgN;
        t.wgSize = pick.wgSize;
        if (pick.sgSize != 0u)
            t.sgSize = pick.sgSize;
        Linear::StrixTile plan;
        plan.splits = 1;
        plan.groupM = pick.groupM;
        plan.weights = pick.fragments ? Linear::WeightLayout::Fragments : Linear::WeightLayout::Rows;
        plan.schedule = pick.schedule;
        t.strix = plan;
    }
    return t;
}

// Lays a RADV pick over the tile: its geometry, then either the lane
// schedule's options (t.lane, with M baked into that pipeline) or linear-cm's
// visit order and prefetch loop.
inline void amdApplyRadvPick(const Linear::RadvPick& pick, uint32_t M, Linear::PipeParamsTile& t)
{
    t.wgSize = pick.wgSize;
    t.sgSize = pick.cmSubgroup ? pick.cmSubgroup : 32u;
    t.wgM = pick.wgM;
    t.wgN = pick.wgN;
    t.wgK = pick.wgK;
    t.sgN = pick.sgN;
    const uint32_t wavesM = (t.wgSize / t.sgSize) / (t.wgN / t.sgN);
    t.sgM = t.wgM / wavesM;
    if (pick.cmSubgroup)
    {
        t.rowMajor = pick.order == Linear::LaneOrder::MFirst ? CEIL_DIV(M, pick.wgM) : 0u;
        t.prefetch = pick.prefetch;
    }
    else
    {
        t.lane = Linear::LaneTile{ pick.stages, pick.order, pick.packed, pick.fuseResidual };
        t.laneM = M;
    }
}

// AMD's tile for one shape: Strix Halo and Strix Point take their tables,
// every other part amdRefinedTileParams's rules. The vendor's entry point.
inline Linear::PipeParamsTile amdLinearTile(
    uint32_t M, uint32_t N, uint32_t K, Dtype iDtype, Dtype wDtype, Dtype oDtype, bool accF16, eva::Device device)
{
    switch (amdLinearDevice(device))
    {
    case AmdLinearDevice::StrixHalo:
        return amdHaloLinearTile(M, N, K, iDtype, wDtype, oDtype, accF16, device);
    case AmdLinearDevice::StrixPoint:
        return amdPointLinearTile(M, N, K, iDtype, wDtype, accF16, device);
    default:
        return amdRefinedTileParams(M, N, K, iDtype, wDtype, device);
    }
}

// The split count of AMD's tile. A Strix tile carries the count its table
// picked. A refined pick never splits (the picks exist only on the UMA iGPUs,
// where splits lose); ggml's own picks take ggml's guess.
inline uint32_t amdLinearSplitCount(
    uint32_t M, uint32_t N, uint32_t K, const Linear::PipeParamsTile& t, eva::Device device)
{
    if (t.strix && t.strix->splits)
        return t.strix->splits;
    if (cmRefinedTile(t))
        return 1;
    return ggmlGuessSplitCount(M, N, K, t, device);
}

// NOTE (vs llama.cpp): a deliberate deviation from ggml's slab rule — RDNA3+
// picks LARGE for K >= 1024, no N cap. Everything else is ggml's rule.
inline uint32_t amdLinearSlabWgSize(uint32_t K, uint32_t N, uint32_t sgSize, eva::Device device)
{
    if (device.architectureID() == eva::Architecture::AMD_POST_RDNA2 && 1024u <= K)
        return sgSize * 4u;   // LARGE (RDNA3+)
    return ggmlSlabWgSize(K, N, sgSize, device);
}


/////////////////////////////////////////////////////////////////////////////////////////
// Intel
/////////////////////////////////////////////////////////////////////////////////////////

// linear-tile-intel runs at subgroup 16 and broadcasts fp16 across it
// (subgroup extended types).
inline bool useIntelTile(eva::Device device)
{
    return device.vendorID() == eva::VENDOR_ID::INTEL && !ggmlCoopmatShape(device).valid() &&
           device.minSubgroupSize() <= 16u && 16u <= device.maxSubgroupSize() && device.supportsSubgroupExtendedTypes();
}

// Workgroups the GPU keeps resident on the Intel tile path (one subgroup each):
// 16 XVEs x 8 threads per Xe-core (Xe-LPG).
inline uint32_t intelTileWave(eva::Device device)
{
    return device.computeBlockCount() * 128u;
}

inline uint32_t intelTileMaxSplits(uint32_t K)
{
    uint32_t s = 1;
    while (s < 16 && K / (s * 2) >= 64)
        s *= 2;
    return s;
}

// Intel tile choice (tests/linear-tune-intel, linear-tile-21), a wave being
// intelTileWave() workgroups:
//   1. rows per subgroup, most FMAs per load first, within the registers a
//      lane holds two sets of (32 fp16 / 16 fp32 accumulators); those padding
//      M by at most 25% (failing all, the least padding);
//   2. the first of at least 8 rows that fills a whole wave without split-K;
//      failing that, the first that split-K can bring to half a wave;
//   3. order: N-first over bands of 256 rows.
inline Linear::PipeParamsIntel intelTileParams(uint32_t M, uint32_t N, uint32_t K, Dtype iDtype, bool accF32,
                                               eva::Device device)
{
    static constexpr uint32_t kRowsF16[] = { 16, 8, 4, 2, 1 };
    static constexpr uint32_t kRowsF32[] = { 8, 4, 2, 1 };
    const uint32_t* rows = accF32 ? kRowsF32 : kRowsF16;
    const uint32_t count = accF32 ? std::size(kRowsF32) : std::size(kRowsF16);
    const uint32_t wave = intelTileWave(device);

    const auto pad = [&](uint32_t b) { return float(M) / float(ROUNDUP(M, b)); };
    float bestPad = 0.0f;
    for (uint32_t i = 0; i < count; i++)
        bestPad = std::max(bestPad, pad(rows[i]));
    const auto usable = [&](uint32_t b) { return pad(b) >= std::min(0.75f, bestPad - 1e-6f); };
    const auto wgs = [&](uint32_t b) { return CEIL_DIV(M, b) * CEIL_DIV(N, 32u); };

    uint32_t tileB = 0, last = 0;
    for (uint32_t i = 0; i < count && !tileB; i++)
        if (usable(rows[i]) && rows[i] >= 8 && wgs(rows[i]) >= wave)
            tileB = rows[i];
    for (uint32_t i = 0; i < count && !tileB; i++)
        if (usable(rows[i]))
        {
            last = rows[i];
            if (wgs(rows[i]) * intelTileMaxSplits(K) >= wave / 2)
                tileB = rows[i];
        }
    if (!tileB)
        tileB = last;

    return { .tileB = tileB,
             .bandTiles = std::min(CEIL_DIV(M, tileB), std::max(1u, 256u / tileB)),
             .accDtype = accF32 ? Dtype::Fp32 : Dtype::Fp16,
             .iDtype = iDtype };
}

// Split-K for an Intel tile: the least count reaching half a wave, then doubled
// while it cuts the whole waves per unit of work, ceil(wgs s / wave) / s, and
// K / s stays >= 1024.
inline uint32_t intelTileSplitCount(uint32_t M, uint32_t N, uint32_t K, const Linear::PipeParamsIntel& t,
                                    eva::Device device)
{
    const uint32_t wave = intelTileWave(device), wgs = CEIL_DIV(M, t.tileB) * CEIL_DIV(N, 32u);
    uint32_t s = 1;
    while (wgs * s < wave / 2 && s < intelTileMaxSplits(K))
        s *= 2;
    float perWork = float(CEIL_DIV(wgs * s, wave)) / float(s);
    for (uint32_t s2 = s * 2; s2 <= 16 && K / s2 >= 1024; s2 *= 2)
    {
        const float w = float(CEIL_DIV(wgs * s2, wave)) / float(s2);
        if (w < perWork - 1e-6f)
        {
            s = s2;
            perWork = w;
        }
    }
    return s;
}


/////////////////////////////////////////////////////////////////////////////////////////
// Xe3 (Panther Lake) coopmat path: linear-cm-xe3 on the local Mesa fork
// (tests/linear-tune-intel-cm/10-cm4-heuristic.md)
/////////////////////////////////////////////////////////////////////////////////////////

// The fork's 2D block lowering of coopMatLoad (ANV_CMAT_BLOCK2D=1). The variable
// goes to the process: the loader passes it to the driver, which reads it the
// same way; vai reads it to know the fork runs the loads as 2D blocks.
inline bool intelBlock2dDriver()
{
    static const bool on = [] {
        const char* v = std::getenv("ANV_CMAT_BLOCK2D");
        return v && std::strtol(v, nullptr, 10) != 0;
    }();
    return on;
}

// Xe3 with coopmat, the fork's 2D block loads, fp16 W, K in whole 16-k steps.
// I is fp16, or fp32 that Linear casts to fp16 ahead of the product (xe3CastInput_):
// the matrix engine takes fp16 only.
inline bool useXe3Cm(eva::Device device, Dtype iDtype, Dtype wDtype, uint32_t K)
{
    return device.vendorID() == eva::VENDOR_ID::INTEL && device.architectureID() == eva::Architecture::INTEL_XE3 &&
           ggmlCoopmatShape(device).valid() && intelBlock2dDriver() &&
           (iDtype == Dtype::Fp16 || iDtype == Dtype::Fp32) && wDtype == Dtype::Fp16 && K % 16u == 0u;
}

// Pitch of W's k rows: N up to whole 32-output loads.
inline uint32_t xe3WeightPitch(uint32_t N)
{
    return ROUNDUP(N, 32u);
}

// What xe3LinearPick() decides for a shape.
struct Xe3Pick
{
    uint32_t sgM, sgN, uM, uN, kUnroll, split, order, prefetch;
    uint32_t padI;   // activation rows want a pitch of K + padI (0: K)
    uint32_t skew, smod;
};

// Register tiles uM x uN and their relative speed when nothing is wasted and
// the GPU is full (the score's eff). searched: xe3LinearPick() tries the tile,
// in this order. 1 x 4 comes only from the measured table; its eff is an
// estimate between 1 x 2 and 2 x 2, not fitted.
struct Xe3Tile
{
    uint32_t uM, uN;
    double eff;
    bool searched;
};
inline constexpr Xe3Tile xe3Tiles[] = {
    { 6, 3, 1.00, true }, { 5, 4, 0.92, true },  { 6, 2, 0.92, true },  { 3, 4, 0.94, true }, { 4, 2, 0.89, true },
    { 2, 2, 0.83, true }, { 2, 1, 0.715, true }, { 1, 2, 0.685, true }, { 1, 1, 0.60, true }, { 1, 4, 0.78, false },
};
inline constexpr double xe3ThreadsFull = 384.0;   // subgroups * split at which the GPU counts as full
inline constexpr double xe3SplitCost = 0.95;      // score factor per doubling of split

// A tile's eff, 0 for a tile the score does not know.
inline double xe3TileEff(uint32_t uM, uint32_t uN)
{
    for (const Xe3Tile& t : xe3Tiles)
        if (t.uM == uM && t.uN == uN)
            return t.eff;
    return 0.0;
}

// How well p fits an M x N output (tests/linear-tune-intel-cm/10-cm4-heuristic.md 1.2):
//   fit     = eff[tile] * fill * sqrt(min(1, threads / 384)) * 0.95 ^ log2(split)
//   fill    = M N / (rows x columns the workgroups cover)
//   threads = subgroups * split
// The shape-dependent part of xe3LinearPick()'s score, and the rerank score of
// xe3LinearChoose().
inline double xe3Fit(uint32_t M, uint32_t N, const Xe3Pick& p)
{
    const uint32_t tm = p.sgM * p.uM * 8u, tn = p.sgN * p.uN * 16u;   // workgroup tile
    const uint32_t gm = CEIL_DIV(M, tm), gn = CEIL_DIV(N, tn);        // workgroups along M and N
    const uint64_t threads = uint64_t(gm) * gn * p.sgM * p.sgN * p.split;
    const double fill = double(M) * N / (double(gm) * tm * gn * tn);
    return xe3TileEff(p.uM, p.uN) * fill * std::sqrt(std::min(1.0, double(threads) / xe3ThreadsFull)) *
           std::pow(xe3SplitCost, std::log2(double(p.split)));
}

// The heuristic configuration for M x K x N (tests/linear-tune-intel-cm/10-cm4-heuristic.md,
// cm4-heuristic.py): the searched tile and subgroup grid with the highest
//   score = xe3Fit() * grid preference
// padOk: the caller gives the activation rows a pitch of K + padI when padI
// comes back non-zero; without it the k skew stands in where it helps.
// glu: Linear's GLU in the store (Linear::xe3Glu()), which pairs B tiles j and
// j + 1 of a subgroup: a candidate with one split needs an even uN. With a
// split the reduce pass does the GLU, so those candidates stay as they are.
inline Xe3Pick xe3LinearPick(uint32_t M, uint32_t K, uint32_t N, bool padOk, bool glu = false)
{
    constexpr uint64_t threadsSplit = 256;   // split-K doubles while subgroups * split is below this ...
    constexpr uint32_t splitMinK = 512;      // ... and every split keeps at least this much K
    constexpr uint32_t splitMax = 16;
    constexpr double halfGrid = 0.95;    // score factor per axis with 2 subgroups instead of 4
    constexpr double tileMinK = 16.0;    // a tile needs uM * uN <= K / 16
    constexpr uint32_t longK = 8192;     // from here on I and W no longer fit the caches
    constexpr double long54Gain = 1.2;   // 5 x 4 in 8 x 4 subgroups when K >= longK and no split is needed

    auto ceilPow2 = [](uint32_t x) {
        uint32_t p = 1;
        while (p < x)
            p <<= 1;
        return p;
    };
    struct Grid
    {
        uint32_t sgM, sgN;
        double f;
    };

    const uint32_t m8 = ROUNDUP(M, 8u), n16 = ROUNDUP(N, 16u);
    double best = -1.0;
    uint32_t bSm = 1, bSn = 1, bUm = 1, bUn = 1, bGm = 1, bGn = 1, bSplit = 1;
    for (const Xe3Tile& t : xe3Tiles)
    {
        if (!t.searched || double(t.uM * t.uN) > std::max(1.0, K / tileMinK))
            continue;
        const bool long54 = t.uM == 5u && t.uN == 4u && K >= longK;
        const Grid grids[] = {
            { 8, 4, long54Gain }, { 4, 4, 1.0 }, { 4, 2, halfGrid }, { 2, 4, halfGrid }, { 2, 2, halfGrid * halfGrid }
        };
        uint32_t seen[5][2];
        uint32_t seenCount = 0;
        for (uint32_t g = long54 ? 0u : 1u; g < 5u; ++g)
        {
            // No more subgroups than the problem has tiles.
            const uint32_t sm = std::min(grids[g].sgM, ceilPow2(CEIL_DIV(M, 8u * t.uM)));
            const uint32_t sn = std::min(grids[g].sgN, ceilPow2(CEIL_DIV(N, 16u * t.uN)));
            bool dup = false;
            for (uint32_t i = 0; i < seenCount; ++i)
                dup = dup || (seen[i][0] == sm && seen[i][1] == sn);
            if (dup)
                continue;
            seen[seenCount][0] = sm;
            seen[seenCount++][1] = sn;

            const uint32_t tm = sm * t.uM * 8u, tn = sn * t.uN * 16u;    // workgroup tile
            const uint32_t gm = CEIL_DIV(M, tm), gn = CEIL_DIV(N, tn);   // workgroups along M and N
            if ((tm >= 2u * m8 && t.uM > 1u) || (tn >= 2u * n16 && t.uN > 1u))
                continue;   // the tile alone is twice the problem
            const uint64_t subgroups = uint64_t(gm) * gn * sm * sn;
            uint32_t split = 1;
            while (subgroups * split < threadsSplit && split < splitMax && K / (split * 2u) >= splitMinK)
                split *= 2u;
            if (grids[g].sgM == 8u && (split > 1u || sm < 8u))
                continue;
            if (glu && split == 1u && t.uN % 2u != 0u)
                continue;   // the GLU store needs gate and up tiles in pairs
            const double score =
                grids[g].f * xe3Fit(M, N, { .sgM = sm, .sgN = sn, .uM = t.uM, .uN = t.uN, .split = split });
            if (best < 0.0 || score > best * 1.0001)
            {
                best = score;
                bSm = sm;
                bSn = sn;
                bUm = t.uM;
                bUn = t.uN;
                bGm = gm;
                bGn = gn;
                bSplit = split;
            }
        }
    }

    Xe3Pick p = {
        .sgM = bSm,
        .sgN = bSn,
        .uM = bUm,
        .uN = bUn,
        .kUnroll = (K / bSplit >= 32u) ? 2u : 1u,
        .split = bSplit,
        .order = (bGm > 1u && bGn > 1u) ? 1u : 0u,
        .prefetch = 1,   // prefetch and the split barrier: always (measured in the node, weights not cached)
        .padI = 0,
        .skew = 0,
        .smod = 0
    };
    // Activation rows K apart collide in the cache when K is a large multiple
    // of 2048: pad them, or skew k as a fallback.
    if (K >= longK && K % 2048u == 0u && M >= 64u)
    {
        if (padOk)
        {
            p.padI = 64;
            if (bSm == 8u)
                p.kUnroll = 1;   // the long-K choice runs best with kUnroll 1
        }
        else if (K >= 16384u && bSm >= 2u && bSplit == 1u)
        {
            p.kUnroll = 1;
            p.skew = (bSm >= 4u) ? 2u : 1u;
            p.smod = (bSm >= 4u) ? 4u : 0u;
        }
    }
    return p;
}

// A measured configuration of a nearby shape made to run M x K x N, or none
// when the shape cannot use it (the revise step of linearTunePick()). It keeps
// what was measured (tile, grid, k unroll, order, split) and changes only what
// the new shape forces:
//   - tile: one the score knows, within K (uM * uN <= K / 16)
//   - grid: no more subgroups per axis than the shape has tiles (as xe3LinearPick())
//   - none: the workgroup tile alone is twice the problem
//   - split: halved until every split keeps 128 k (the sweeps' floor)
//   - k unroll: 1 when a split holds fewer than 32 k
//   - k skew: only where xe3LinearPick() would skew (I rows K apart alias)
inline std::optional<Xe3Pick> xe3Revise(const LinearShape& s, Xe3Pick p)
{
    constexpr uint32_t splitMinK = 128;
    constexpr uint32_t longK = 8192;   // as xe3LinearPick(): rows from here alias when K % 2048 == 0
    const uint32_t M = s.M, K = s.K, N = s.N;

    if (xe3TileEff(p.uM, p.uN) <= 0.0 || p.uM * p.uN > std::max(1u, K / 16u))
        return std::nullopt;
    p.sgM = std::min(p.sgM, std::bit_ceil(CEIL_DIV(M, 8u * p.uM)));
    p.sgN = std::min(p.sgN, std::bit_ceil(CEIL_DIV(N, 16u * p.uN)));
    const uint32_t tm = p.sgM * p.uM * 8u, tn = p.sgN * p.uN * 16u;
    if ((tm >= 2u * ROUNDUP(M, 8u) && p.uM > 1u) || (tn >= 2u * ROUNDUP(N, 16u) && p.uN > 1u))
        return std::nullopt;

    while (p.split > 1u && K / p.split < splitMinK)
        p.split /= 2u;
    if (K / p.split < 32u)
        p.kUnroll = 1;

    const bool aliasing = K >= longK && K % 2048u == 0u && M >= 64u;
    if (p.skew > 0u && !(aliasing && p.sgM >= 2u && p.split == 1u))
        p.skew = p.smod = 0;
    else if (p.skew > 0u && p.sgM < 4u)   // the grid shrank: xe3LinearPick()'s skew for 2 rows
    {
        p.skew = 1;
        p.smod = 0;
    }

    p.prefetch = 1;   // as measured for the table, and as the node always runs
    p.padI = 0;       // the Linear node keeps I rows K apart
    return p;
}

// The configuration for M x K x N on the Linear node: the measured table
// (linear-xe3-table.inc, written by tests/linear-tune-intel-cm/xe3-table.py)
// by exact shape; a shape outside it takes xe3LinearPick(), or under
// LinearTuneMiss::Neighbour (VAI_LINEAR_TUNE_MISS=neighbour) the measured
// configurations of the nearest shapes, revised (xe3Revise) and reranked by
// xe3Fit(). The reference use of LinearTuneTable (linear-tune-table.h).
// glu (Linear::xe3Glu()) goes to the heuristic; the table has no GLU key: a GLU
// shape's row is measured with the GLU, and prepare() still evens an odd uN.
inline LinearTuneResult<Xe3Pick> xe3LinearChoose(
    uint32_t M, uint32_t K, uint32_t N, bool glu = false, LinearTuneMiss miss = linearTuneMiss())
{
    static constexpr LinearTuneEntry<Xe3Pick> rows[] = {
#include "linear-xe3-table.inc"
    };
    static const LinearTuneTable<Xe3Pick> table{ rows };
    constexpr uint32_t neighbours = 4;

    return linearTunePick(
        table,
        { .M = M, .K = K, .N = N },
        miss,
        neighbours,
        xe3Revise,
        [](const LinearShape& s, const Xe3Pick& p) { return xe3Fit(s.M, s.N, p); },
        [glu](const LinearShape& s) { return xe3LinearPick(s.M, s.K, s.N, false, glu); });
}

// The pick as pipeline parameters. I rows are K apart here (no activation padding).
inline Linear::PipeParamsXe3 xe3LinearTile(
    uint32_t M, uint32_t N, uint32_t K, Dtype oDtype, uint32_t& splitCount, bool glu = false)
{
    const Xe3Pick k = xe3LinearChoose(M, K, N, glu).cfg;
    splitCount = k.split;
    return {
        .wgSgM = k.sgM,
        .wgSgN = k.sgN,
        .uM = k.uM,
        .uN = k.uN,
        .kUnroll = k.kUnroll,
        .order = k.order,
        .pf = k.prefetch,
        .skew = k.skew,
        .smod = k.smod,
        .oDtype = oDtype
    };
}


/////////////////////////////////////////////////////////////////////////////////////////
// Other vendors (Qualcomm, Apple, software, unknown): ggml's rules
/////////////////////////////////////////////////////////////////////////////////////////

// ggml's tile pick as such. Intel's parts without its own kernel (useIntelTile)
// take this pick too.
inline Linear::PipeParamsTile otherLinearTile(uint32_t M, uint32_t N, Dtype iDtype, Dtype wDtype, eva::Device device)
{
    return ggmlMulmmTileParams(M, N, iDtype, wDtype, device);
}

// ggml's split guess as such.
inline uint32_t otherLinearSplitCount(uint32_t M, uint32_t N, uint32_t K, const Linear::PipeParamsTile& t,
                                      eva::Device device)
{
    return ggmlGuessSplitCount(M, N, K, t, device);
}

// ggml's slab rule as such.
inline uint32_t otherLinearSlabWgSize(uint32_t K, uint32_t N, uint32_t sgSize, eva::Device device)
{
    return ggmlSlabWgSize(K, N, sgSize, device);
}


/////////////////////////////////////////////////////////////////////////////////////////
// Tile, split count and slab size: the vendor decides
/////////////////////////////////////////////////////////////////////////////////////////

// The tile kernel's params for one shape and their split count (Intel's own
// kernel is prepare()'s branch, see useIntelTile). NVIDIA's Fill selector picks
// the two together; AMD and the others split the picked tile by their rule.
// AMD Strix and the RTX 4090 down rule read the output and accumulator dtypes.
// NVIDIA's stage rule also reads the accumulator dtype.
// `splitSize` is Config::splitSize (0: the vendor's count), read by NVIDIA only, which
// sizes its visit order and stages for it; prepare() resolves the split itself for every vendor.
inline Linear::PipeParamsTile selectLinearTile(
    uint32_t M, uint32_t N, uint32_t K, Dtype iDtype, Dtype wDtype, Dtype oDtype, Dtype accDtype, eva::Device device,
    uint32_t& splitCount, uint32_t splitSize = 0, bool fusedGlu = false)
{
    Linear::PipeParamsTile t;
    switch (device.vendorID())
    {
    case eva::VENDOR_ID::NVIDIA:
        return nvLinearTile(M, N, K, iDtype, wDtype, oDtype, accDtype, splitSize, device, splitCount, fusedGlu);
    case eva::VENDOR_ID::AMD:
        t = amdLinearTile(M, N, K, iDtype, wDtype, oDtype, accDtype == Dtype::Fp16, device);
        splitCount = amdLinearSplitCount(M, N, K, t, device);
        return t;
    default:
        t = otherLinearTile(M, N, iDtype, wDtype, device);
        splitCount = otherLinearSplitCount(M, N, K, t, device);
        return t;
    }
}

// The slab kernel's workgroup size (M <= 8): AMD deviates, the others keep ggml's rule.
inline uint32_t selectLinearSlabWgSize(uint32_t K, uint32_t N, uint32_t sgSize, eva::Device device)
{
    switch (device.vendorID())
    {
    case eva::VENDOR_ID::AMD:
        return amdLinearSlabWgSize(K, N, sgSize, device);
    default:
        return otherLinearSlabWgSize(K, N, sgSize, device);
    }
}


inline Linear::Linear(Config config)
: config_(config)
{
    addSlot("out0", NodeSlot::output);
    addSlot("in0", NodeSlot::input);
    addSlot("weight", NodeSlot::persistent);
    addSlot("partial", NodeSlot::temporary);   // assigned only when the reduce pass runs
    addSlot("inputF16", NodeSlot::temporary);   // assigned only when Xe3 casts an fp32 I (xe3CastInput_)

    addSlot("bias", NodeSlot::persistent);
    if (config_.acceptResidual) addSlot("residual", NodeSlot::input);
    VAI_ASSERT(!config_.gatedResidual ||
               (config_.acceptResidual && config_.residualOrder == vai::ResidualOrder::AfterActivation && !config_.glu));
    if (config_.gatedResidual) addSlot("residualGate", NodeSlot::input);

    VAI_ASSERT(config_.headDim == 0u ||
               (config_.outDim % config_.headDim == 0u && config_.headDim % 2u == 0u && !config_.glu &&
                !config_.acceptResidual && config_.scalarScale == 1.0f && config_.actType == vai::ActType::None));
    // The reduce pass rotates by one position per row, the KV-cache count plus the row: a Sequential RoPE.
    VAI_ASSERT(config_.ropeHeads == 0u ||
               (config_.rope && config_.rope->posType == RopePosType::Sequential &&
                config_.ropeHeads <= config_.outDim / config_.headDim));
    if (config_.ropeHeads != 0u)
    {
        addSlot("ropeFreqs", NodeSlot::persistent);   // [headDim / 2], fp32 as a Rope node keeps them
        (*this)["ropeFreqs"] = Tensor({ config_.headDim / 2u }, Dtype::Fp32)
                                   .setFloats(ropeFrequencies(*config_.rope, config_.headDim));
    }
}

inline bool Linear::weightPackedIntel() const
{
    return (*this)["weight"].isShapeOf(CEIL_DIV(config_.outDim, 32u), CEIL_DIV(config_.inDim, 2u), 64u);
}

// W [N, K] -> W'[n / 32, k / 2, n % 16, (k % 2) * 2 + (n % 32) / 16]
// (linear-pack-intel), into a buffer from the net's pool that the slot then
// holds: the [N, K] tensor goes back to the pool, where the next weight of its
// size can take it, unless something else still holds it.
inline void Linear::packWeightIntel()
{
    const uint32_t N = config_.outDim, K = config_.inDim;
    Tensor& wTen = (*this)["weight"];
    Tensor packed({ CEIL_DIV(N, 32u), CEIL_DIV(K, 2u), 64u }, wTen.dtype());
    packed.bindBuffer(bufferPool().requestBuffer(eva::BUFFER_USAGE::STORAGE_BUFFER | eva::BUFFER_USAGE::TRANSFER_DST,
                                                 eva::MEMORY_PROPERTY::DEVICE_LOCAL,
                                                 packed.numBytes(),
                                                 packed.numBytes()));

    // clang-format off
    eva::ComputePipeline pipe = pipelinePool().request("linear-pack-intel", {
        eva::constant_id<SPEC_ID_TYPE_W>(wTen.dtype())   // typeW
    });
    // clang-format on
    eva::DescriptorSet descSet = gVaiDestSetPool(pipe.descSetLayout(0));
    descSet.write({ packed.buffer(), wTen.buffer() });   // 0 = W', 1 = W

    const uint32_t total = packed.numElements();
    const uint32_t groups = CEIL_DIV(total, 256u), maxX = device().maxComputeWorkGroupCount()[0];
    const uint32_t gy = CEIL_DIV(groups, maxX), gx = CEIL_DIV(groups, gy);
    const uint32_t constants[] = { N, K, total };

    auto cmd = device().newCommandBuffer(eva::queue_compute);
    cmd.begin(eva::COMMAND_BUFFER_USAGE::ONE_TIME_SUBMIT)
        .bindPipeline(pipe)
        .bindDescSets({ descSet })
        .setPushConstants(0, sizeof(constants), constants)
        .dispatch(gx, gy, 1)
        .end();
    device().queue() << cmd << eva::waiting;

    wTen = packed;
}

// The layout the "weight" slot holds, by its shape (see WeightLayout).
inline Linear::WeightLayout Linear::weightLayoutAmd() const
{
    const auto& weight = (*this)["weight"];
    const uint32_t N = config_.outDim, K = config_.inDim;
    if (weight.isShapeOf(N, K))
        return WeightLayout::Rows;
    if (weight.isShapeOf(CEIL_DIV(N, 16u), CEIL_DIV(K, 16u), 256u))
        return WeightLayout::Fragments;
    if (weight.isShapeOf(CEIL_DIV(N, 128u), 2u, 4u, CEIL_DIV(K, 16u), 2u, 16u, 8u))
        return WeightLayout::PermuteN;
    VAI_ASSERT(weight.isShapeOf(K, N, 1u));
    return WeightLayout::Kn;
}

// linear-preshuffle: one workgroup per 16x16 block of W (64x64 for Kn), over
// (gx, gy) = (K blocks, N blocks); PermuteN lays 8 blocks out per 128 channels.
// Run once and waited for, like packWeightIntel.
inline Tensor Linear::packWeightAmd(const Tensor& source, WeightLayout target, eva::MEMORY_PROPERTY memory)
{
    const uint32_t N = config_.outDim, K = config_.inDim;
    const uint32_t kb = CEIL_DIV(K, 16u);
    uint32_t gx = kb, gy = CEIL_DIV(N, 16u);
    std::vector<uint32_t> shape;
    switch (target)
    {
    case WeightLayout::Rows:
        shape = { N, K };
        break;
    case WeightLayout::Fragments:
        shape = { gy, kb, 256u };
        break;
    case WeightLayout::PermuteN:
        gy = CEIL_DIV(N, 128u) * 8u;
        shape = { gy / 8u, 2u, 4u, kb, 2u, 16u, 8u };
        break;
    case WeightLayout::Kn:
        VAI_ASSERT(N % 64u == 0 && K % 64u == 0);
        gx = K / 64u;
        gy = N / 64u;
        shape = { K, N, 1u };
        break;
    }
    Tensor packed(shape, Dtype::Fp16);
    packed.bindBuffer(bufferPool().requestBuffer(
        eva::BUFFER_USAGE::STORAGE_BUFFER | eva::BUFFER_USAGE::TRANSFER_DST,
        memory,
        packed.numBytes(),
        packed.numBytes()));
    const auto destination = packed.buffer();
    auto pipe = pipelinePool().request(
        "linear-preshuffle", { eva::constant_id<0>(target), eva::constant_id<SPEC_ID_TYPE_W>(source.dtype()) });
    auto set = gVaiDestSetPool(pipe.descSetLayout(0));
    set.write({ destination, source.buffer() });
    const uint32_t constants[] = { N, K, kb };
    auto cmd = device().newCommandBuffer(eva::queue_compute);
    cmd.begin(eva::COMMAND_BUFFER_USAGE::ONE_TIME_SUBMIT)
        .bindPipeline(pipe)
        .bindDescSets({ set })
        .setPushConstants(0, sizeof(constants), constants)
        .dispatch(gx, gy, 1u)
        .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / destination / eva::SYNC_SCOPE::COMPUTE_READ)
        .end();
    device().queue() << cmd << eva::waiting;
    return packed;
}

// Puts the "weight" slot into `layout`. A packed slot is repacked from the
// Rows weight kept in rowWeight_, never from another packed layout. On Strix
// Point an fp16 Rows weight is first copied into host-cached memory, and into
// a device-local buffer again when Rows itself is asked for.
inline void Linear::repackWeightAmd(WeightLayout layout)
{
    Tensor& weight = (*this)["weight"];
    const WeightLayout current = weightLayoutAmd();
    if (current == WeightLayout::Rows)
        rowWeight_ = {};
    if (current == layout)
        return;

    if (current != WeightLayout::Rows)
    {
        VAI_ASSERT(rowWeight_.validShape());
        weight = rowWeight_;
    }
    const bool point = amdLinearDevice(device()) == AmdLinearDevice::StrixPoint && weight.dtype() == Dtype::Fp16;
    if (layout == WeightLayout::Rows)
    {
        if (point)
            weight = packWeightAmd(weight, WeightLayout::Rows);
        rowWeight_ = {};
        return;
    }
    // Keep Point originals in cached memory. Keep packed weights in device local memory.
    if (point && !eva::hasFlag(weight.buffer().buffer.memoryProperties(), eva::MEMORY_PROPERTY::HOST_CACHED))
        weight = packWeightAmd(
            weight, WeightLayout::Rows, eva::MEMORY_PROPERTY::HOST_VISIBLE | eva::MEMORY_PROPERTY::HOST_CACHED);
    rowWeight_ = weight;
    weight = packWeightAmd(weight, layout);
}

// The layout the "weight" slot holds on the Xe3 path, by its shape (see WeightLayout).
inline Linear::WeightLayout Linear::weightLayoutXe3() const
{
    const auto& weight = (*this)["weight"];
    const uint32_t N = config_.outDim, K = config_.inDim;
    if (weight.isShapeOf(N, K))
        return WeightLayout::Rows;
    VAI_ASSERT(weight.isShapeOf(1u, K, xe3WeightPitch(N)));
    return WeightLayout::KnPitch32;
}

// linear-pack-xe3: W [N, K] -> W'[K, ldn], one invocation per fp16 pair of W'
// (a GLU's rows come already interleaved, permuteGluRows). Run once and waited
// for, like packWeightIntel.
inline Tensor Linear::packWeightXe3(const Tensor& source, WeightLayout target)
{
    VAI_ASSERT(target == WeightLayout::KnPitch32);
    const uint32_t N = config_.outDim, K = config_.inDim, ldn = xe3WeightPitch(N);
    Tensor packed({ 1u, K, ldn }, source.dtype());
    packed.bindBuffer(bufferPool().requestBuffer(
        eva::BUFFER_USAGE::STORAGE_BUFFER | eva::BUFFER_USAGE::TRANSFER_DST,
        eva::MEMORY_PROPERTY::DEVICE_LOCAL,
        packed.numBytes(),
        packed.numBytes()));
    const auto destination = packed.buffer();
    auto pipe = pipelinePool().request("linear-pack-xe3", {});
    auto set = gVaiDestSetPool(pipe.descSetLayout(0));
    set.write({ destination, source.buffer() });   // 0 = W', 1 = W

    const uint32_t groups = CEIL_DIV(K * (ldn / 2u), 256u), maxX = device().maxComputeWorkGroupCount()[0];
    const uint32_t gy = CEIL_DIV(groups, maxX), gx = CEIL_DIV(groups, gy);
    const uint32_t constants[] = { N, K, ldn };
    auto cmd = device().newCommandBuffer(eva::queue_compute);
    cmd.begin(eva::COMMAND_BUFFER_USAGE::ONE_TIME_SUBMIT)
        .bindPipeline(pipe)
        .bindDescSets({ set })
        .setPushConstants(0, sizeof(constants), constants)
        .dispatch(gx, gy, 1u)
        .end();
    device().queue() << cmd << eva::waiting;
    return packed;
}

// The epilogue's constants (common/linear-store.h) for a kernel whose store
// does it (storeInKernel_): bias, residual, scale and the activation, or the GLU's
// activation. Without storeInKernel_ none: the kernel stores C as it is.
inline void Linear::addStoreConstants(
    eva::SpecializationConstant& spec, Dtype bDtype, uint32_t biasElems, uint32_t residualElems) const
{
    if (!storeInKernel_)
        return;
    spec.addConstant(eva::constant_id<SPEC_ID_HAS_BIAS>(hasBias() ? 1u : 0u));
    spec.addConstant(eva::constant_id<SPEC_ID_BIAS_ELEMS>(biasElems));
    spec.addConstant(eva::constant_id<SPEC_ID_TYPE_B>(bDtype == Dtype::None ? Dtype::Fp32 : bDtype));
    spec.addConstant(eva::constant_id<SPEC_ID_HAS_RESIDUAL>(config_.acceptResidual ? 1u : 0u));
    spec.addConstant(eva::constant_id<SPEC_ID_RESIDUAL_ELEMS>(residualElems));
    spec.addConstant(eva::constant_id<SPEC_ID_RESIDUAL_ORDER>((uint32_t)config_.residualOrder));
    spec.addConstant(eva::constant_id<SPEC_ID_SCALE_BITS>(std::bit_cast<uint32_t>(config_.scalarScale)));
    spec.addConstant(eva::constant_id<SPEC_ID_ACT_TYPE>((uint32_t)config_.actType));
}

// linear-glu-rows: the GLU's [gate; up] rows into blocks of gluBlockFor() gate
// rows then as many up rows (see gluBlock_), in a buffer from the net's pool
// that the slot then holds. Run once, before any packing, and waited for.
inline void Linear::permuteGluRows()
{
    Tensor& weight = (*this)["weight"];
    const uint32_t N = config_.outDim, K = config_.inDim, G = gluBlockFor();
    VAI_ASSERT(weight.isShapeOf(N, K) && (N / 2u) % G == 0u);
    Tensor permuted({ N, K }, weight.dtype());
    permuted.bindBuffer(bufferPool().requestBuffer(
        eva::BUFFER_USAGE::STORAGE_BUFFER | eva::BUFFER_USAGE::TRANSFER_DST,
        eva::MEMORY_PROPERTY::DEVICE_LOCAL,
        permuted.numBytes(),
        permuted.numBytes()));
    auto pipe = pipelinePool().request("linear-glu-rows", { eva::constant_id<SPEC_ID_TYPE_W>(weight.dtype()) });
    auto set = gVaiDestSetPool(pipe.descSetLayout(0));
    set.write({ permuted.buffer(), weight.buffer() });   // 0 = W', 1 = W

    const uint32_t groups = CEIL_DIV(N * K, 256u), maxX = device().maxComputeWorkGroupCount()[0];
    const uint32_t gy = CEIL_DIV(groups, maxX), gx = CEIL_DIV(groups, gy);
    const uint32_t constants[] = { N, K, G };
    auto cmd = device().newCommandBuffer(eva::queue_compute);
    cmd.begin(eva::COMMAND_BUFFER_USAGE::ONE_TIME_SUBMIT)
        .bindPipeline(pipe)
        .bindDescSets({ set })
        .setPushConstants(0, sizeof(constants), constants)
        .dispatch(gx, gy, 1u)
        .end();
    device().queue() << cmd << eva::waiting;
    weight = permuted;
    gluBlock_ = G;
}

// Puts the "weight" slot into `layout`, the one linear-cm-xe3 reads. The Rows
// weight goes with the repack: nothing on this path asks for it again.
inline void Linear::repackWeightXe3(WeightLayout layout)
{
    VAI_ASSERT(layout == WeightLayout::KnPitch32);
    if (weightLayoutXe3() == layout)
        return;
    Tensor& weight = (*this)["weight"];
    weight = packWeightXe3(weight, layout);
}

inline void Linear::prepare()
{
    const Dtype oDtype = (oDtype_ == Dtype::None) ? oDefaultDtype() : oDtype_;
    // A kernel's store writes plain O: a head-major, normalized or gated one leaves its epilogue to the reduce pass.
    const bool storeAllowed = storeAllowed_ && config_.headDim == 0u && !outputNorm_ && !config_.gatedResidual;
    const Tensor& inTen = (*this)["in0"];
    const Tensor& wTen  = (*this)["weight"];

    // The packed lane copy follows its source: drop it when a net writes the
    // weight or the slot moved to another buffer range.
    if (packedWeight_.gpuBufferBound() &&
        (wTen.lastSubmission().first || wTen.buffer().buffer != packedSourceRange_.buffer ||
         wTen.byteOffset() != packedSourceRange_.offset))
    {
        packedWeight_ = {};
        packedSource_ = {};
        packedSourceRange_ = {};
    }

    uint32_t N = config_.outDim;
    uint32_t K = config_.inDim;
    VAI_ASSERT(inTen.shape().back() == K);
    VAI_ASSERT(!config_.glu || (N % 2u == 0u && !config_.acceptResidual && config_.scalarScale == 1.0f));

    const Dtype iDtype = inTen.dtype();
    const AmdLinearDevice chip = amdLinearDevice(device());
    const bool strix = chip != AmdLinearDevice::Other;
    // A packed Strix slot is fp16; the tile is still chosen by the dtype the
    // loader gave, which the Rows weight keeps.
    const Dtype wDtype =
        strix && weightLayoutAmd() != WeightLayout::Rows && rowWeight_.validShape() ? rowWeight_.dtype() : wTen.dtype();
    const bool amd = device().vendorID() == eva::VENDOR_ID::AMD;
    const Dtype accDtype = (accDtype_ == Dtype::None) ? Dtype::Fp32 : accDtype_;

    const auto& inShape = inTen.shape();
    uint32_t M = outerSize(inShape);
    xe3_ = useXe3Cm(device(), iDtype, wDtype, K);
    intel_ = !xe3_ && useIntelTile(device());
    if (config_.glu && gluBlock_ == 0u)
        permuteGluRows();   // before any packing: every layout below starts from these rows
    gluSlabOk_ = wDtype == Dtype::Fp16 && plainOutput() && gluBlock_ == 1u;   // the slab pairs adjacent rows
    storeInKernel_ = false;
    if (xe3_)
        repackWeightXe3(WeightLayout::KnPitch32);
    if (intel_ && wTen.isShapeOf(N, K))
        packWeightIntel();
    VAI_ASSERT(strix || xe3_ || (intel_ ? weightPackedIntel() : wTen.isShapeOf(N, K)));
    if (strix && useSlabPath(M))
        repackWeightAmd(WeightLayout::Rows);

    // An operand block that covers O is 0, so the shader indexes it directly;
    // a shorter one ([N], or one image's rows) is its length, read modulo.
    auto repeatOf = [&](const Tensor& t)
    {
        const uint32_t outElems = M * N, elems = t.numElements();
        VAI_ASSERT(t.shape().back() == N && elems > 0 && outElems % elems == 0);
        return (elems == outElems) ? 0u : elems;
    };

    const Dtype bDtype = hasBias() ? (*this)["bias"].dtype() : Dtype::None;
    uint32_t biasElems = 0;
    if (hasBias())
    {
        biasElems = repeatOf((*this)["bias"]);
    }

    uint32_t residualElems = 0;
    if (config_.acceptResidual)
    {
        const Tensor& rTen = (*this)["residual"];
        VAI_ASSERT(rTen.dtype() == oDtype);
        residualElems = repeatOf(rTen);
    }

    if (useSlabPath(M))
    {
        // Slab policy (device / option-derived) — recomputed per prepare like
        // the tile params below; run() only re-derives wgN.
        const uint32_t sgSize = ggmlSlabSgSize(device());
        uint32_t wgSize = selectLinearSlabWgSize(K, N, sgSize, device());
        constexpr uint32_t candidateWgSize = 128u;
        if (wgSize == 32u && sgSize == 32u && M == 1u && N == 18944u && K == 3584u && config_.splitSize == 0u &&
            !config_.glu && plainOutput() && device().vendorID() == eva::VENDOR_ID::NVIDIA &&
            device().deviceID() == nvRtx5090DeviceId && device().driverID() == eva::DRIVER_ID::NVIDIA_PROPRIETARY &&
            iDtype == Dtype::Fp16 && wDtype == Dtype::Fp16 && oDtype == Dtype::Fp16 && accDtype == Dtype::Fp16 &&
            candidateWgSize <= device().maxComputeWorkGroupSize()[0] &&
            candidateWgSize <= device().maxComputeWorkGroupInvocations())
            wgSize = candidateWgSize;
        const uint32_t wgN = (wDtype == Dtype::Fp16) ? 2u : 1u;   // fp16 W pairs N positions
        const bool     aligned = (K % 4 == 0);   // K_PER_ITER = 4 wide loads

        storeInKernel_ = true;   // the slab kernel does the whole epilogue (and only a GLU it can take reaches it)
        const PipeParamsSlab p = {
            .M = M, .wgSize = wgSize, .biasRepeat = biasElems, .residualRepeat = residualElems, .iDtype = iDtype
        };
        if (!pipeSlab || p != pipeParamsSlab)
        {
            pipeParamsSlab = p;

            // clang-format off
            pipeSlab = pipelinePool().request("linear-slab", {
                eva::constant_id<0>(wgSize),                          // wgSize (= local_size_x)
                eva::constant_id<1>(sgSize),                          // sgSize (pinned subgroup size)
                eva::constant_id<2>(M),                               // M (flattened batch)
                eva::constant_id<3>(wgN),                             // wgN
                eva::constant_id<4>(hasBias() ? 1u : 0u),             // hasBias
                eva::constant_id<5>(biasElems),                       // bias repeat (0: covers O)
                eva::constant_id<6>(config_.acceptResidual ? 1u : 0u),   // hasResidual
                eva::constant_id<7>(residualElems),                   // residual repeat (0: covers O)
                eva::constant_id<8>((uint32_t) config_.residualOrder),   // residualOrder
                eva::constant_id<9>(bDtype),                          // typeB (bias)
                eva::constant_id<10>(config_.glu ? 1u : 0u),          // glu
                eva::constant_id<SPEC_ID_TYPE_O>(oDtype),     // typeO
                eva::constant_id<SPEC_ID_TYPE_I>(iDtype),             // typeI
                eva::constant_id<SPEC_ID_TYPE_W>(wDtype),             // typeW
                eva::constant_id<SPEC_ID_ALIGNED>(aligned ? 1u : 0u), // aligned (K % 4 == 0)
                eva::constant_id<SPEC_ID_ACT_TYPE>((uint32_t) config_.actType)   // actType
            }, {
                .requiredSubgroupSize = sgSize,
            });
            // clang-format on

            if (!descSetSlab)
                descSetSlab = gVaiDestSetPool(pipeSlab.descSetLayout(0));
        }
    }
    else
    {
        PipeParamsReduce r = {
            .biasRepeat = biasElems, .residualRepeat = residualElems, .gluBlock = config_.glu ? gluBlock_ : 0u,
            .headDim = config_.headDim, .ropeHeads = config_.ropeHeads,
        };
        if (xe3_)
        {
            // The matrix engine takes fp16: an fp32 I is cast once per run, ahead of the product.
            xe3CastInput_ = iDtype == Dtype::Fp32;
            if (xe3CastInput_)
            {
                if (!pipeCast_)
                {
                    // clang-format off
                    pipeCast_ = pipelinePool().request("cast", {
                        eva::constant_id<SPEC_ID_TYPE_O>(Dtype::Fp16),   // typeO
                        eva::constant_id<SPEC_ID_TYPE_I>(Dtype::Fp32)    // typeI
                    });
                    // clang-format on
                    descSetCast_ = gVaiDestSetPool(pipeCast_.descSetLayout(0));
                }
                (*this)["inputF16"] = Tensor(inShape, Dtype::Fp16);
            }

            uint32_t pickedSplits = 1;
            PipeParamsXe3 px = xe3LinearTile(M, N, K, oDtype, pickedSplits, xe3Glu());
#ifndef VAI_NO_XE3_TUNE
            if (xe3TuneSplits_ > 0u)
            {
                px = xe3Tune_;
                px.oDtype = oDtype;
                pickedSplits = xe3TuneSplits_;
            }
#endif

            // Split-K: explicit splitSize, or the pick's count; spans of whole trips.
            const uint32_t splits = (config_.splitSize > 0) ? CEIL_DIV(K, config_.splitSize) : pickedSplits;
            splitSize = (splits > 1) ? ROUNDUP(CEIL_DIV(K, splits), 16u * px.kUnroll) : K;
            splitCount = CEIL_DIV(K, splitSize);

            // With one split the store does the epilogue. The GLU pairs B tiles j and j + 1 of
            // one subgroup: an even uN. With a split the kernel writes partials for the reduce pass.
            storeInKernel_ = storeAllowed && splitCount == 1u && (config_.glu ? xe3Glu() : !plainOutput());
            px.store = storeInKernel_ ? 1u : 0u;
            // Xe3 accumulates in fp32 even when setAccDtype(Fp16) asks otherwise: under the current
            // driver (jay) fp16 accumulators get 128 GRF and loop-carried shuffles, and run slower.
            px.accF16 = 0u;
            if (storeInKernel_ && config_.glu && px.uN % 2u != 0u)
                px.uN = (px.uN == 1u) ? 2u : px.uN - 1u;

            if (!pipeTile || px != pipeParamsXe3_)
            {
                pipeParamsXe3_ = px;
                // clang-format off
                eva::SpecializationConstant spec{
                    eva::constant_id<0>(16u * px.wgSgM * px.wgSgN),         // wgSize (= local_size_x)
                    eva::constant_id<1>(px.wgSgM),                          // wgSgM
                    eva::constant_id<2>(px.wgSgN),                          // wgSgN
                    eva::constant_id<3>(px.uM),                             // uM
                    eva::constant_id<4>(px.uN),                             // uN
                    eva::constant_id<5>(px.kUnroll),                        // kUnroll
                    eva::constant_id<6>(px.order),                          // order
                    eva::constant_id<7>(px.pf),                             // pf
                    eva::constant_id<8>(px.pf),                             // bar (with pf)
                    eva::constant_id<9>(px.skew),                           // skew
                    eva::constant_id<10>(px.smod),                          // smod
                    eva::constant_id<15>(px.store && config_.glu ? 1u : 0u),   // glu
                    eva::constant_id<16>(px.accF16),                        // accF16
                    eva::constant_id<SPEC_ID_TYPE_O>(oDtype)                // typeO
                };
                // clang-format on
                addStoreConstants(spec, bDtype, biasElems, residualElems);
                pipeTile = pipelinePool().request("linear-cm-xe3", std::move(spec), { .requiredSubgroupSize = 16 });

                if (!descSetTile)
                    descSetTile = gVaiDestSetPool(pipeTile.descSetLayout(0));
            }
        }
        else if (intel_)
        {
            const bool accF32 = (iDtype == Dtype::Fp32 && wDtype == Dtype::Fp32) || accDtype == Dtype::Fp32;
            PipeParamsIntel pi = intelTileParams(M, N, K, iDtype, accF32, device());

            // Split-K: explicit splitSize, or the Intel rule; spans of whole 16-k trips.
            const uint32_t splits =
                (config_.splitSize > 0) ? CEIL_DIV(K, config_.splitSize) : intelTileSplitCount(M, N, K, pi, device());
            splitSize = (splits > 1) ? ROUNDUP(CEIL_DIV(K, splits), 16u) : K;
            splitCount = CEIL_DIV(K, splitSize);
            // With one split the store does the epilogue (the GLU: a lane's columns l, l + 16).
            storeInKernel_ = pi.store =
                storeAllowed && splitCount == 1u && (config_.glu ? gluBlock_ == 16u : !plainOutput());

            if (!pipeTile || pi != pipeParamsIntel)
            {
                pipeParamsIntel = pi;
                // clang-format off
                eva::SpecializationConstant spec{
                    eva::constant_id<7>(pi.tileB),                          // tileB
                    eva::constant_id<10>(pi.bandTiles),                     // bandTiles
                    eva::constant_id<11>(pi.accDtype),                      // accType
                    eva::constant_id<12>(pi.store && config_.glu ? 1u : 0u),   // glu
                    eva::constant_id<SPEC_ID_TYPE_O>(oDtype),       // typeO
                    eva::constant_id<SPEC_ID_TYPE_I>(iDtype),               // typeI
                    eva::constant_id<SPEC_ID_TYPE_W>(wDtype)        // typeW
                };
                addStoreConstants(spec, bDtype, biasElems, residualElems);
                pipeTile = pipelinePool().request("linear-tile-intel", std::move(spec), { .requiredSubgroupSize = 16 });
                // clang-format on

                if (!descSetTile)
                    descSetTile = gVaiDestSetPool(pipeTile.descSetLayout(0));
            }
        }
        else
        {
            // fp32 x fp32 on the scalar tile kernel stages and accumulates fp32;
            // coopmat (like llama.cpp) and any fp16 operand keep fp16 staging.
            const bool stageF32 = iDtype == Dtype::Fp32 && wDtype == Dtype::Fp32;
            uint32_t pickedSplits = 1;
            const Dtype cmAccDtype =
                accDtype == Dtype::Fp16 && !ggmlCoopmatShape(device()).accF16 ? Dtype::Fp32 : accDtype;
            const bool fuseGlu = config_.glu && plainOutput() && storeAllowed;
            PipeParamsTile t = selectLinearTile(
                M, N, K, iDtype, wDtype, oDtype, cmAccDtype, device(), pickedSplits, config_.splitSize, fuseGlu);

            // Resolve split-K for this shape: explicit splitSize, or the
            // vendor's count when 0.
            if (config_.splitSize > 0)
            {
                VAI_ASSERT(config_.splitSize >= 32);
                splitSize = config_.splitSize;
                splitCount = CEIL_DIV(K, splitSize);
            }
            else
            {
                splitCount = pickedSplits;
                splitSize = (splitCount > 1) ? ggmlSplitSize(K, splitCount) : K;
            }

            // AMD: fp16 operands and output, what the lane tiles and the Strix
            // plain-layer tiles are written for.
            const bool fp16Io = iDtype == Dtype::Fp16 && wDtype == Dtype::Fp16 && oDtype == Dtype::Fp16;
            std::optional<RadvPick> radv;   // a lane tile or a linear-cm geometry to lay over t

            if (t.strix)
            {
                StrixTile& a = *t.strix;
                a.accType = cmAccDtype;
                if (chip == AmdLinearDevice::StrixHalo && plainOutput() && fp16Io && a.accType == Dtype::Fp32 &&
                    !config_.splitSize && splitCount == 1)
                    radv = amdHaloPlainTile(M, N, K, wTen, t, a, device());
                // An unsplit cooperative tile applies the activation itself.
                a.fused = !radv && splitCount == 1 && !plainOutput() && !config_.glu &&   // the GLU goes to the reduce pass
                          config_.headDim == 0u && !outputNorm_ && !config_.gatedResidual;   // and these epilogues
                a.hasBias = hasBias();
                a.hasResidual = config_.acceptResidual;
                a.biasDtype = bDtype;
                a.biasRepeat = biasElems;
                a.residualRepeat = residualElems;
                a.scaleBits = std::bit_cast<uint32_t>(config_.scalarScale);
                a.actType = config_.actType;
                a.residualOrder = config_.residualOrder;
                a.loadWidth = amdStrixLoadWidth(K, t.wgK, splitSize);
                // The schedule options need Fragments weights and whole k-blocks.
                if (a.weights != WeightLayout::Fragments || a.loadWidth != 1)
                    a.schedule = 0;
                repackWeightAmd(a.weights);
            }
            else if (strix)
                repackWeightAmd(WeightLayout::Rows);

            // The locked cooperative matrix shape may only support FP32 accumulation.
            const Dtype acc = t.tK && amd ? Dtype::Fp32 : cmAccDtype;
            const bool fullResidual =
                splitCount == 1 && config_.acceptResidual && residualElems == 0 && !hasBias() &&
                config_.actType == vai::ActType::None && config_.scalarScale == 1.0f && !outputNorm_ &&
                !config_.gatedResidual;
            if (amd && !strix && t.tM == 16 && t.tN == 16 && t.tK == 16 && !config_.splitSize && acc == Dtype::Fp32 &&
                fp16Io)
                radv = amdLinearLaneTile(M, N, K, splitCount, device(), fullResidual);
            // A packed lane tile reads a copy of W made once, which a weight a
            // net writes would leave behind.
            if (radv && radv->packed && wTen.lastSubmission().first)
                radv.reset();
            if (radv)
            {
                amdApplyRadvPick(*radv, M, t);
                if (t.lane && t.lane->packed && !t.strix && !packedWeight_.gpuBufferBound())
                {
                    packedWeight_ = packWeightAmd(wTen, WeightLayout::PermuteN);
                    packedSource_ = wTen;
                    packedSourceRange_ = wTen.buffer();
                }
            }
            else if (!strix && splitSize == K && acc == Dtype::Fp32 && fp16Io && useAmdMFirst(M, N, K, t, device()))
                t.rowMajor = CEIL_DIV(M, t.wgM);
            else
                t = amdNavi48CmTile(M, N, K, splitSize, t, device());

            const bool rtx4090 = device().deviceID() == nvRtx4090DeviceId;
            const bool rtx5090 = device().deviceID() == nvRtx5090DeviceId;
            const bool nvShortSplit =
                config_.splitSize == 0u && K == 1024u && device().vendorID() == eva::VENDOR_ID::NVIDIA &&
                (rtx4090 || rtx5090) && device().driverID() == eva::DRIVER_ID::NVIDIA_PROPRIETARY && fp16Io &&
                accDtype == Dtype::Fp16 && acc == Dtype::Fp16 && !config_.glu && plainOutput() && t.kTailMasked &&
                t.prefetch == 0u && t.wgSize == 128u && t.sgSize == 32u && t.wgM == 32u && t.wgN == 64u &&
                t.wgK == 128u && t.sgM == 16u && t.sgN == 32u && t.tM == 16u && t.tN == 16u && t.tK == 16u &&
                splitCount == 4u && splitSize == 256u && device().supportsPipelineRobustness();
            // Narrow the N tile to launch more workgroups with the same K splits.
            if (nvShortSplit && M <= (rtx5090 ? 2u : 1u) * t.wgM && N >= 256u && N <= 512u && N % 32u == 0u)
            {
                t = fillCandidate(t, 32u, 32u);
                t.rowMajor = 0u;
            }
            t.singleKBlock = nvShortSplit && rtx4090 && M == 50u && N == 256u && t.rowMajor == 1u;
            if (t.singleKBlock)
            {
                splitSize = t.wgK;
                splitCount = K / splitSize;
                r.wgM = 64u;
            }

            // Balance the K64 blocks across the seven Pali down splits.
            if (config_.splitSize == 0u && M == 260u && N == 2048u && K == 16384u && splitCount == 7u &&
                splitSize == 2560u && device().vendorID() == eva::VENDOR_ID::NVIDIA &&
                device().deviceID() == nvRtx5090DeviceId && device().driverID() == eva::DRIVER_ID::NVIDIA_PROPRIETARY &&
                fp16Io && acc == Dtype::Fp16 && !config_.glu && plainOutput() && t.kTailMasked && t.prefetch == 0u &&
                t.rowMajor == 1u && t.wgSize == 128u && t.sgSize == 32u && t.wgM == 96u && t.wgN == 128u &&
                t.wgK == 64u && t.sgM == 48u && t.sgN == 64u && t.tM == 16u && t.tN == 16u && t.tK == 16u)
                splitSize = 2368u;

            // With one split the store does the epilogue. linear-tile and linear-cm: all of it (the
            // GLU: a thread's adjacent columns, G = 1). linear-cm-nv: bias, residual and scale, and a
            // plain GLU from a subgroup's gate and up accumulator tiles (G = tN); an activation
            // stays in the reduce pass, whose vector stores measured faster with it. linear-cm-amd's
            // go to the reduce pass.
            const bool nvGlu = fuseGlu && t.kTailMasked && gluBlock_ == t.tN && t.sgN % (2u * t.tN) == 0u;
            t.store =
                storeAllowed && splitCount == 1u && !t.lane && !t.strix &&
                (t.kTailMasked ? (config_.glu ? nvGlu : !plainOutput() && config_.actType == vai::ActType::None)
                 : config_.glu
                     ? gluBlock_ == 1u
                     : !plainOutput());
            storeInKernel_ = t.store;

            if (!pipeTile || t != pipeParamsTile)
            {
                pipeParamsTile = t;

                // Whole k-blocks need K % wgK == 0 (and each split starting on a
                // k-block boundary); otherwise the kernel's scalar masked-load path
                // is selected. Heuristic splits are multiples of 256, so only wgK
                // among the key moves this. linear-cm-nv masks the K tail per
                // k-block instead and takes a load-width code (nvCmLoadCode).
                const bool aligned = (K % t.wgK == 0) && (splitSize % t.wgK == 0);
                const uint32_t loadCode = t.kTailMasked ? nvCmLoadCode(K, splitSize) : (aligned ? 1u : 0u);

                // Robustness folds the loaders' row-tail guards away (spec 12):
                // garbage from a robust OOB tail read only feeds outputs the
                // stores mask off (the K-tail masks stay — that axis is summed).
                // Guarded loads stall staging: 17-33% measured with device-local
                // input (pinned inputs invert that — see tests/linear-cm).
                // NOTE (vs llama.cpp): ggml relies on core robustBufferAccess,
                // always on; vai needs VK_EXT_pipeline_robustness, else guards stay.
                const bool robust = device().supportsPipelineRobustness();

                // Loader constraints, common to both tile kernels (they share
                // the cooperative loaders).
                if (!t.lane && !t.strix)
                    VAI_ASSERT(tileLoadersFit(t, loadCode));

                if (t.lane || t.strix)   // linear-cm-amd
                {
                    const WeightLayout layout =
                        t.lane ? (t.lane->packed ? WeightLayout::PermuteN : WeightLayout::Rows) : t.strix->weights;
                    // clang-format off
                    eva::SpecializationConstant spec{
                        eva::constant_id<0>(t.wgSize),            // wgSize (= local_size_x)
                        eva::constant_id<1>(t.sgSize),            // sgSize
                        eva::constant_id<2>(t.wgM),               // wgM
                        eva::constant_id<3>(t.wgN),               // wgN
                        eva::constant_id<4>(t.wgK),               // wgK
                        eva::constant_id<5>(t.sgM),               // sgM
                        eva::constant_id<6>(t.sgN),               // sgN
                        eva::constant_id<7>(t.tM),                // tM
                        eva::constant_id<8>(t.tN),                // tN
                        eva::constant_id<9>(t.tK),                // tK
                        eva::constant_id<12>(uint32_t(robust)),   // robustBufferAccess
                        eva::constant_id<14>(layout)              // weightLayout
                    };
                    // clang-format on
                    if (t.lane)
                    {
                        // The lane schedule bakes the whole shape into the pipeline.
                        spec.addConstant(eva::constant_id<15>(uint32_t(t.lane->fuseResidual)));   // fused
                        spec.addConstant(eva::constant_id<23>(t.lane->stages));                   // stages
                        spec.addConstant(eva::constant_id<24>(t.lane->order));                    // tileOrder
                        spec.addConstant(eva::constant_id<25>(M));                                // specM
                        spec.addConstant(eva::constant_id<26>(N));                                // specN
                        spec.addConstant(eva::constant_id<27>(K));                                // specK
                        spec.addConstant(eva::constant_id<28>(splitSize));                        // specSplit
                    }
                    else
                    {
                        const StrixTile& a = *t.strix;
                        spec.addConstant(eva::constant_id<10>(a.biasDtype));                 // typeB (bias)
                        spec.addConstant(eva::constant_id<11>(a.accType));                   // accType
                        spec.addConstant(eva::constant_id<13>(a.groupM));                    // groupM
                        spec.addConstant(eva::constant_id<15>(uint32_t(a.fused)));           // fused
                        spec.addConstant(eva::constant_id<16>(uint32_t(a.hasBias)));         // hasBias
                        spec.addConstant(eva::constant_id<17>(a.biasRepeat));                // biasElems
                        spec.addConstant(eva::constant_id<18>(uint32_t(a.hasResidual)));     // hasResidual
                        spec.addConstant(eva::constant_id<19>(a.residualRepeat));            // residualElems
                        spec.addConstant(eva::constant_id<20>(uint32_t(a.residualOrder)));   // residualOrder
                        spec.addConstant(eva::constant_id<21>(a.scaleBits));                 // scaleBits
                        spec.addConstant(eva::constant_id<22>(a.schedule));                  // schedule
                        // The KN schedule bakes N and K.
                        if (a.weights == WeightLayout::Kn)
                        {
                            spec.addConstant(eva::constant_id<26>(N));   // specN
                            spec.addConstant(eva::constant_id<27>(K));   // specK
                        }
                        spec.addConstant(eva::constant_id<SPEC_ID_ACT_TYPE>(a.actType));    // actType
                        spec.addConstant(eva::constant_id<SPEC_ID_TYPE_O>(oDtype));         // typeO
                        spec.addConstant(eva::constant_id<SPEC_ID_TYPE_I>(iDtype));         // typeI
                        spec.addConstant(eva::constant_id<SPEC_ID_TYPE_W>(wDtype));         // typeW
                        spec.addConstant(eva::constant_id<SPEC_ID_ALIGNED>(a.loadWidth));   // aligned (load width)
                    }
                    // The lane schedule is written for wave32 and always pins it.
                    pipeTile = pipelinePool().request(
                        "linear-cm-amd",
                        std::move(spec),
                        { .requiredSubgroupSize = t.lane || t.sgSize != device().subgroupSize() ? t.sgSize : 0u,
                          .robustBufferAccess = robust });
                }
                else if (t.tK != 0)   // coopmat kernel
                {
                    // NOTE (vs llama.cpp): ggml passes REQUIRE_FULL_SUBGROUPS_BIT
                    // here; eva doesn't expose it (see ggmlCoopmatShape).
                    // clang-format off
                    eva::SpecializationConstant spec{
                        eva::constant_id<0>(t.wgSize),                       // wgSize (= local_size_x)
                        eva::constant_id<1>(t.sgSize),                       // sgSize (= device subgroup size)
                        eva::constant_id<2>(t.wgM),                          // wgM
                        eva::constant_id<3>(t.wgN),                          // wgN
                        eva::constant_id<4>(t.wgK),                          // wgK
                        eva::constant_id<5>(t.sgM),                          // sgM
                        eva::constant_id<6>(t.sgN),                          // sgN
                        eva::constant_id<7>(t.tM),                           // tM
                        eva::constant_id<8>(t.tN),                           // tN
                        eva::constant_id<9>(t.tK),                           // tK
                        eva::constant_id<11>(acc),                           // accType
                        eva::constant_id<12>(robust ? 1u : 0u),              // robustBufferAccess
                        eva::constant_id<13>(t.store && config_.glu ? 1u : 0u),   // glu (linear-cm, linear-cm-nv)
                        eva::constant_id<14>(t.rowMajor),                    // rowMajor (M-first order)
                        eva::constant_id<15>(t.prefetch),                    // prefetch
                        eva::constant_id<SPEC_ID_TYPE_O>(oDtype),    // typeO
                        eva::constant_id<SPEC_ID_TYPE_I>(iDtype),            // typeI
                        eva::constant_id<SPEC_ID_TYPE_W>(wDtype),    // typeW
                        eva::constant_id<SPEC_ID_ALIGNED>(loadCode)          // aligned (linear-cm-nv: load-width code)
                    };
                    // clang-format on
                    if (t.kTailMasked)
                    {
                        spec.addConstant(eva::constant_id<16>(uint32_t(t.singleKBlock)));   // singleKBlock
                        spec.addConstant(eva::constant_id<17>(t.groupM));                   // groupM
                    }
                    addStoreConstants(spec, bDtype, biasElems, residualElems);
                    pipeTile = pipelinePool().request(
                        t.kTailMasked ? "linear-cm-nv" : "linear-cm",
                        std::move(spec),
                        { .requiredSubgroupSize = t.sgSize != device().subgroupSize() ? t.sgSize : 0u,
                          .robustBufferAccess = robust });
                }
                else   // scalar tile kernel
                {
                    // Force the tile's assumed subgroup size onto the pipeline when the
                    // device supports that size; otherwise leave the driver's choice.
                    // (measured on Intel Arc iGPU: forcing 32 doubles the kernel time —
                    //  the driver prefers a narrower SIMD width for this kernel)
                    const bool forceSg =
                        t.sgSize >= device().minSubgroupSize() && t.sgSize <= device().maxSubgroupSize() && false;

                    // tN even: the kernel accumulates W-row pairs.
                    VAI_ASSERT(t.tN % 2 == 0);

                    // clang-format off
                    eva::SpecializationConstant spec{
                        eva::constant_id<0>(t.wgSize),                                     // wgSize (= local_size_x)
                        eva::constant_id<1>(t.sgSize),                                     // sgSize
                        eva::constant_id<2>(t.wgM),                                        // wgM
                        eva::constant_id<3>(t.wgN),                                        // wgN
                        eva::constant_id<4>(t.wgK),                                        // wgK
                        eva::constant_id<5>(t.sgM),                                        // sgM
                        eva::constant_id<6>(t.sgN),                                        // sgN
                        eva::constant_id<7>(t.tM),                                         // tM
                        eva::constant_id<8>(t.tN),                                         // tN
                        eva::constant_id<9>(t.sgpMIter),                                   // sgpMIter
                        eva::constant_id<10>(t.sgpNIter),                                  // sgpNIter
                        eva::constant_id<11>(stageF32 ? Dtype::Fp32 : accDtype),   // accType (fp32 over fp32 staging)
                        eva::constant_id<12>(robust ? 1u : 0u),                            // robustBufferAccess
                        eva::constant_id<13>(t.store && config_.glu ? 1u : 0u),            // glu
                        eva::constant_id<SPEC_ID_TYPE_O>(oDtype),                  // typeO
                        eva::constant_id<SPEC_ID_TYPE_I>(iDtype),                          // typeI
                        eva::constant_id<SPEC_ID_TYPE_W>(wDtype),                  // typeW
                        eva::constant_id<SPEC_ID_ALIGNED>(aligned ? 1u : 0u)               // aligned
                    };
                    // clang-format on
                    addStoreConstants(spec, bDtype, biasElems, residualElems);
                    pipeTile = pipelinePool().request(
                        "linear-tile",
                        std::move(spec),
                        { .requiredSubgroupSize = forceSg ? t.sgSize : 0u, .robustBufferAccess = robust });
                }

                auto& set = (t.lane || t.strix) ? descSetAmd_ : descSetTile;
                if (!set)
                    set = gVaiDestSetPool(pipeTile.descSetLayout(0));
            }
        }

        // normalizeOutput(): the norm's own geometry and reduction, so its statistics come out as its pass would
        // compute them; a workgroup per row of N <= 16 wgM.
        if (outputNorm_)
        {
            const Tensor& scale = outputNormCoeff("scale");
            const Tensor& shift = outputNormCoeff("shift");
            const bool hasScale = scale.validShape(), hasShift = shift.validShape();
            const Dtype normDtype = hasScale ? scale.dtype() : hasShift ? shift.dtype() : Dtype::None;
            for (const Tensor* t : { &scale, &shift })
                VAI_ASSERT(!t->validShape() || (t->numElements() == N && t->dtype() == normDtype));
            const auto tuning = rmsTuning(N, oDtype, normDtype, oDtype, device());
            VAI_ASSERT(N <= 16u * tuning.wgSize);
            r.wgM = tuning.wgSize;
            r.norm = 1u;
            r.normReduce = tuning.sgReduce;
            r.normScale = hasScale;
            r.normShift = hasShift;
            r.normAligned = tuning.aligned;
            r.normSubgroup = tuning.sgSize;
            r.normDtype = normDtype;
        }
        if (config_.gatedResidual)
        {
            const Tensor& gate = (*this)["residualGate"];
            VAI_ASSERT(gate.numElements() == N && gate.shape().back() == N);
            r.gateDtype = gate.dtype();
        }

        if (needReducePass() && (!pipeReduce || r != pipeParamsReduce))
        {
            pipeParamsReduce = r;
            // clang-format off
            pipeReduce = pipelinePool().request("linear-reduce", {
                eva::constant_id<0>(r.wgM),                              // wgM (= local_size_x)
                eva::constant_id<1>(hasBias() ? 1u : 0u),                 // hasBias
                eva::constant_id<2>(biasElems),                          // bias repeat (0: covers O)
                eva::constant_id<3>(config_.acceptResidual ? 1u : 0u),    // hasResidual
                eva::constant_id<4>(residualElems),                      // residual repeat (0: covers O)
                eva::constant_id<5>((uint32_t) config_.residualOrder),    // residualOrder
                eva::constant_id<6>(bDtype),                             // typeB (bias)
                eva::constant_id<7>(r.gluBlock),                         // gluBlock
                eva::constant_id<8>(r.headDim),                          // headDim (head-major O)
                eva::constant_id<9>(r.ropeHeads),                        // ropeHeads
                eva::constant_id<10>(r.norm),                            // norm (normalized O)
                eva::constant_id<11>(uint32_t(r.normReduce)),            // normReduce
                eva::constant_id<12>(uint32_t(r.normScale)),             // normScale
                eva::constant_id<13>(uint32_t(r.normShift)),             // normShift
                eva::constant_id<14>(uint32_t(r.normAligned)),           // normAligned
                eva::constant_id<15>(r.normDtype == Dtype::None ? Dtype::Fp32 : r.normDtype),   // normTypeW
                eva::constant_id<16>(uint32_t(config_.gatedResidual)),   // gated (residual)
                eva::constant_id<17>(r.gateDtype == Dtype::None ? Dtype::Fp32 : r.gateDtype),   // typeGate
                eva::constant_id<SPEC_ID_TYPE_O>(oDtype),        // typeO (O, P & residual)
                eva::constant_id<SPEC_ID_ACT_TYPE>((uint32_t) config_.actType)   // actType
            }, { .requiredSubgroupSize = r.normSubgroup });
            // clang-format on

            if (!descSetReduce)
                descSetReduce = gVaiDestSetPool(pipeReduce.descSetLayout(0));
        }

        // The partial buffer stays inside the tile branch: on the slab path
        // splitCount keeps the previous shape's value and must not be read.
        if (needReducePass())
            (*this)["partial"] = Tensor({ splitCount, M, N }, oDtype);
    }

    auto outShape = inShape;
    outShape.back() = N;
    if (config_.glu)
        outShape.back() = N / 2u;
    if (config_.headDim != 0u)   // [N / headDim, M, headDim]: the rows are one sequence's tokens
    {
        VAI_ASSERT(inShape.size() == 2 && "Linear: a head-major O takes in0 [M, K], no axis ahead of the rows");
        outShape = { N / config_.headDim, M, config_.headDim };
    }
    (*this)["out0"] = Tensor(outShape, oDtype);
    if (outputNorm_)
        (*this)["normalized"] = Tensor(outShape, oDtype);
}

inline void Linear::run(eva::CommandBuffer cmdBuff)
{
    auto outBuf = (*this)["out0"].buffer();
    auto inBuf  = (*this)["in0"].buffer();
    auto wBuf   = (*this)["weight"].buffer();

    uint32_t M = outerSize((*this)["in0"].shape());

    uint32_t N = config_.outDim;
    uint32_t K = config_.inDim;

    auto rBuf = config_.acceptResidual ? (*this)["residual"].buffer() : eva::Buffer();

    // Slab path: bias / activation / the residual are fused in the kernel, so
    // neither the split-K partial buffer nor the reduce pass runs. M is baked
    // into the pipeline as a spec constant, so the push constants are just
    // {K, N} (the tile kernel below uses {M, N, K, splitSize}).
    if (useSlabPath(M))
    {
        const uint32_t wgN = ((*this)["weight"].dtype() == Dtype::Fp16) ? 2u : 1u;   // fp16 W pairs N positions
        auto bBuf = hasBias() ? (*this)["bias"].buffer() : eva::Buffer();
        struct { uint32_t K, N; float scalarScale; } slabConstants = { K, N, config_.scalarScale };

        // 1 workgroup = wgN N positions. An N past the device's X-grid limit folds
        // into z (ggml's groups_z split — the kernel re-linearizes with the z
        // term); only lmhead-sized N reaches it in practice.
        uint32_t gx = CEIL_DIV(N, wgN);
        uint32_t gz = 1;
        if (gx > device().maxComputeWorkGroupCount()[0])
        {
            gz = 64;   // = ggml groups_z
            gx = CEIL_DIV(gx, gz);
        }

        descSetSlab.write({ outBuf, inBuf, wBuf, bBuf, rBuf });   // 0 = O, 1 = I, 2 = W, 3 = bias, 4 = residual
        cmdBuff
            .bindPipeline(pipeSlab)
            .bindDescSets({descSetSlab})
            .setPushConstants(0, sizeof(slabConstants), &slabConstants)
            .dispatch(gx, 1, gz)
            .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / outBuf / eva::SYNC_SCOPE::COMPUTE_READ);
        return;
    }

    // Xe3 adds the pitches of I's rows and W's k rows.
    const uint32_t constants[] = { M, N, K, splitSize, K, xe3WeightPitch(N) };
    const uint32_t constantsSize = xe3_ ? 6u * sizeof(uint32_t) : 4u * sizeof(uint32_t);
    uint32_t gx, gy;
    if (xe3_)
    {
        const uint32_t tilesM = CEIL_DIV(M, pipeParamsXe3_.tileM()), tilesN = CEIL_DIV(N, pipeParamsXe3_.tileN());
        gx = pipeParamsXe3_.order == 0u ? tilesN : tilesM;
        gy = pipeParamsXe3_.order == 0u ? tilesM : tilesN;
    }
    else if (intel_)
    {
        // One flat tile index (linear-tile-intel), folded into y past the x limit.
        const uint32_t bands = CEIL_DIV(CEIL_DIV(M, pipeParamsIntel.tileB), pipeParamsIntel.bandTiles);
        const uint32_t total = CEIL_DIV(N, 32u) * bands * pipeParamsIntel.bandTiles;
        gy = (total <= device().maxComputeWorkGroupCount()[0])
                 ? 1u
                 : CEIL_DIV(total, CEIL_DIV(total, device().maxComputeWorkGroupCount()[1]));
        gx = CEIL_DIV(total, gy);
    }
    else
    {
        const TileGrid grid(M, N, pipeParamsTile.wgM, pipeParamsTile.wgN);
        if (pipeParamsTile.lane && pipeParamsTile.lane->packed && !pipeParamsTile.strix)
            wBuf = packedWeight_.buffer();   // the PermuteN copy; a Strix slot is packed itself
        gx = grid.tilesN;
        gy = grid.tilesM;
    }

    const bool reduce = needReducePass();
    const auto dst = reduce ? (*this)["partial"].buffer() : outBuf;
    // linear-cm-amd also binds the bias (3) and the residual (4); an absent one
    // binds dst as a placeholder.
    const bool amdKernel = pipeParamsTile.lane || pipeParamsTile.strix;
    auto& set = amdKernel ? descSetAmd_ : descSetTile;
    if (xe3_)
    {
        // 3: linear-cm-xe3's row scale (Attention's Xe3 path only), 4 / 5: the epilogue's bias / residual.
        if (xe3CastInput_)
        {
            // I fp32 -> fp16 into inputF16, which the product reads (one thread an element, folded into y).
            const auto f16Buf = (*this)["inputF16"].buffer();
            const uint32_t elems = M * K, groups = CEIL_DIV(elems, 64u);   // 64 = local_size_x of cast
            const uint32_t gy = CEIL_DIV(groups, device().maxComputeWorkGroupCount()[0]), gx = CEIL_DIV(groups, gy);
            descSetCast_.write({ f16Buf, inBuf });
            cmdBuff.bindPipeline(pipeCast_)
                .setPushConstants(0, sizeof(elems), &elems)
                .bindDescSets({ descSetCast_ })
                .dispatch(gx, gy)
                .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / f16Buf / eva::SYNC_SCOPE::COMPUTE_READ);
            inBuf = f16Buf;
        }
        set.write(
            { dst, inBuf, wBuf, dst, hasBias() ? (*this)["bias"].buffer() : dst, config_.acceptResidual ? rBuf : dst });
    }
    // linear-cm-amd, linear-tile-intel, linear-tile, linear-cm, linear-cm-nv: 3 / 4 the epilogue's bias / residual.
    else
        set.write(
            { dst, inBuf, wBuf, hasBias() ? (*this)["bias"].buffer() : dst, config_.acceptResidual ? rBuf : dst });
    cmdBuff.bindPipeline(pipeTile).bindDescSets({ set }).setPushConstants(0, constantsSize, constants);
    cmdBuff.dispatch(gx, gy, splitCount).barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / dst / eva::SYNC_SCOPE::COMPUTE_READ);
    if (!reduce)
        return;

    auto bBuf = hasBias() ? (*this)["bias"].buffer() : eva::Buffer();
    // 4 / 5: a rotating head-major O's frequencies and position.
    const bool rotate = config_.ropeHeads != 0u;
    VAI_ASSERT(!rotate || kvCacheCounter_);
    // 6 - 8: normalizeOutput()'s normalized O and its norm's scale / shift.
    const auto normBuf = outputNorm_ ? (*this)["normalized"].buffer() : eva::Buffer();
    auto normParam = [&](const char* name) {
        return outputNorm_ && outputNormCoeff(name).validShape() ? outputNormCoeff(name).buffer() : eva::Buffer();
    };
    // 9: Config::gatedResidual's gate.
    const auto gateBuf = config_.gatedResidual ? (*this)["residualGate"].buffer() : eva::Buffer();
    descSetReduce.write({ outBuf, dst, bBuf, rBuf, rotate ? (*this)["ropeFreqs"].buffer() : eva::Buffer(),
                          rotate ? kvCacheCounter_ : eva::Buffer(), normBuf, normParam("scale"), normParam("shift"),
                          gateBuf });
    // Elements folded per invocation: four, or four rotation pairs of a head-major O.
    const uint32_t reduceBatch = config_.headDim != 0u ? 8u : 4u;
    const uint32_t outputs = config_.glu ? M * (N / 2u) : M * N;   // the GLU halves the output
    // normalizeOutput(): a workgroup per row, rows folded over x / y as the norm nodes fold them.
    const uint32_t limX = device().maxComputeWorkGroupCount()[0];
    const uint32_t rowsY = outputNorm_ ? std::max(1u, CEIL_DIV(M, limX)) : 1u;
    const uint32_t rowsX = outputNorm_ ? CEIL_DIV(M, rowsY) : CEIL_DIV(outputs, pipeParamsReduce.wgM * reduceBatch);
    struct
    {
        uint32_t MN, splitCount, N;
        float scalarScale, normEps;
        uint32_t gridX;
    } reduceConstants = { outputs, splitCount, N, config_.scalarScale, outputNormEps_, rowsX };

    cmdBuff.bindPipeline(pipeReduce)
        .bindDescSets({ descSetReduce })
        .setPushConstants(0, sizeof(reduceConstants), &reduceConstants)
        .dispatch(rowsX, rowsY, 1)
        .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / outBuf / eva::SYNC_SCOPE::COMPUTE_READ);
    if (outputNorm_)
        cmdBuff.barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / normBuf / eva::SYNC_SCOPE::COMPUTE_READ);
}


}   // namespace vai::node

#endif // VAI_NODES_LINEAR_H
