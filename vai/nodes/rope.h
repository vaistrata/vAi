#ifndef VAI_NODES_ROPE_H
#define VAI_NODES_ROPE_H

#include "common.h"

namespace vai {

// The angular frequency of each of the headDim / 2 rotated pairs, fp32 whatever the activations are: it
// is tiny and the angles are precision critical. Grid2D runs the frequencies of headDim / 2 once per axis;
// rope.comp splits the pairs between row and column itself. Rope and CacheManager build theirs here.
inline std::vector<float> ropeFrequencies(const RopeConfig& cfg, uint32_t headDim)
{
    const auto& section = cfg.mropeSection;
    const uint32_t halfDh = headDim / 2;
    VAI_ASSERT(headDim >= 2 && headDim % 2 == 0);
    VAI_ASSERT(cfg.posType != RopePosType::Grid2D || halfDh % 2 == 0);
    VAI_ASSERT(cfg.posType != RopePosType::MRoPE || section[0] + section[1] + section[2] == halfDh);

    const uint32_t span = (cfg.posType == RopePosType::Grid2D) ? halfDh / 2 : halfDh;
    std::vector<float> freqData(halfDh);
    const float PI = 3.14159265358979323846f;
    const float log2Base = std::log2f(cfg.base);
    for (uint32_t d = 0; d < halfDh; ++d)
    {
        float freq = std::exp2f(-(float(d % span) / float(span)) * log2Base);

        if (cfg.originalMaxPos > 0)
        {
            float wavelength = 2.0f * PI / freq;

            // 0 at the low-frequency end, 1 at the high-frequency end.
            float t = std::fmax(
                0.0f,
                std::fmin(
                    1.0f,
                    (float(cfg.originalMaxPos) / wavelength - cfg.lowFreqFactor) /
                        (cfg.highFreqFactor - cfg.lowFreqFactor)));

            freq = (freq / cfg.factor) * (1.0f - t) + freq * t;
        }
        else
        {
            freq /= cfg.factor;
        }

        freqData[d] = freq;
    }
    return freqData;
}

}   // namespace vai

namespace vai::node {

/*=============================================================================
  Rope - rotary position embedding (half-split rotation)
  Input:  in0 [..., H, Tq, Dh]   (Q or K, Dh even)
  Params: freqs [Dh/2]   per-pair angular frequency, built by the constructor
  Output: out0 [..., H, Tq, Dh]

  The rotation depends on the token position alone, so anything ahead of the head
  axis is one more sweep and folds into the head count.

  The values in cfg pick how the frequencies are scaled: factor 1 leaves them
  alone, any other divides every one, and a nonzero originalMaxPos makes it
  Llama3's, dividing only the long wavelengths and interpolating the band between
  the two frequency bounds.

  cfg.posType fixes where positions come from:
    Sequential  token tq at startPos + tq, startPos the first token's position, one
                uint setStartPos() binds, read at dispatch time
    Grid2D      tokens are a raster grid setGridWidth() wide, row and column from tq;
                a push constant, so a new width re-records, as a new image size
                does anyway. cfg.prefixTokens tokens come ahead of the grid, and
                with setGridHeight() the grids come one after another
    MRoPE       each token's (t, h, w) from the buffer setPositions() binds;
                rope.comp picks the pair's axis from the sections
=============================================================================*/
class Rope : public vai::Node
{
    eva::ComputePipeline pipe;
    eva::DescriptorSet descSet;

    eva::Buffer startPos_;
    eva::Buffer positions;
    uint32_t gridWidth_ = 0;
    uint32_t gridHeight_ = 0;

public:
    struct PipeParams {
        vai::Dtype iDtype = vai::Dtype::None;

        bool operator==(const PipeParams&) const = default;
    };

    struct Config {
        RopeConfig cfg;         // frequencies; describe the whole model
        uint32_t headDim;       // Dh, must be even
    } config_;

    Rope(Config config);
    void prepare() override;
    void run(eva::CommandBuffer cmdBuff) override;

    void setStartPos(eva::Buffer buffer) { startPos_ = buffer; }
    void setPositions(eva::Buffer buffer) { positions = buffer; }
    void setGridWidth(uint32_t width);
    void setGridHeight(uint32_t height);

private:
    PipeParams pipeParams;
};


inline Rope::Rope(Config config)
: config_(config)
{
    addSlot("out0", NodeSlot::output);
    addSlot("in0", NodeSlot::input);
    addSlot("freqs", NodeSlot::persistent);

    (*this)["freqs"] =
        Tensor({ config_.headDim / 2 }, Dtype::Fp32).setFloats(ropeFrequencies(config_.cfg, config_.headDim));
}

inline void Rope::setGridWidth(uint32_t width)
{
    if (width == gridWidth_)
        return;
    gridWidth_ = width;
    ownedNet_->invalidateCommandBuffer();
}

inline void Rope::setGridHeight(uint32_t height)
{
    if (height == gridHeight_)
        return;
    gridHeight_ = height;
    ownedNet_->invalidateCommandBuffer();
}

inline void Rope::prepare()
{
    const Dtype oDtype = (oDtype_ == Dtype::None) ? oDefaultDtype() : oDtype_;
    const Tensor& inTen = (*this)["in0"];

    const Dtype iDtype = inTen.dtype();

    const PipeParams p = { .iDtype = iDtype };
    if (!pipe || p != pipeParams)
    {
        pipeParams = p;
        const auto& section = config_.cfg.mropeSection;
        // clang-format off
        pipe = pipelinePool().request("rope", {
            eva::constant_id<SPEC_ID_TYPE_O>(oDtype),   // typeO
            eva::constant_id<SPEC_ID_TYPE_I>(iDtype),           // typeI
            eva::constant_id<SPEC_ID_ROPE_POS_TYPE>((uint32_t) config_.cfg.posType),
            eva::constant_id<SPEC_ID_ROPE_SECTION_H>(section[1]),
            eva::constant_id<SPEC_ID_ROPE_SECTION_W>(section[2]),
            eva::constant_id<SPEC_ID_ROPE_TILE_SIZE>(config_.cfg.tileSize),
            eva::constant_id<SPEC_ID_ROPE_PREFIX_TOKENS>(config_.cfg.prefixTokens),
            eva::constant_id<SPEC_ID_ROPE_SHARED_GRID_POS>(uint32_t(config_.cfg.sharedGridPos))
        });
        // clang-format on
        if (!descSet)
            descSet = gVaiDestSetPool(pipe.descSetLayout(0));
    }

    VAI_ASSERT(inTen.shape().size() >= 3);
    VAI_ASSERT(inTen.shape().back() == config_.headDim);

    const uint32_t Tq = inTen.shape()[inTen.shape().size() - 2];
    if (config_.cfg.posType == RopePosType::MRoPE)
        VAI_ASSERT(positions && positions.size() >= uint64_t(Tq) * 3 * sizeof(uint32_t));
    if (config_.cfg.posType == RopePosType::Grid2D)
    {
        const uint32_t T = config_.cfg.tileSize;
        VAI_ASSERT(gridWidth_ > 0 && "Rope: setGridWidth() was never called");
        VAI_ASSERT(gridWidth_ % T == 0 && gridHeight_ % T == 0);
        VAI_ASSERT(
            gridHeight_ ? Tq % (config_.cfg.prefixTokens + gridWidth_ * gridHeight_) == 0
                        : Tq >= config_.cfg.prefixTokens && (Tq - config_.cfg.prefixTokens) % (gridWidth_ * T) == 0);
    }

    (*this)["out0"] = Tensor(inTen.shape(), oDtype);
}

inline void Rope::run(eva::CommandBuffer cmdBuff)
{
    auto outBuf   = (*this)["out0"].buffer();
    auto inBuf    = (*this)["in0"].buffer();
    auto freqsBuf = (*this)["freqs"].buffer();

    // Single set: 0 = O(out), 1 = I(in), 2 = startPos (uniform), 3 = freqs, 4 = positions.
    // What the position type does not read stays null.
    const RopePosType posType = config_.cfg.posType;
    descSet.write({
        outBuf,
        inBuf,
        posType == RopePosType::Sequential ? startPos_ : eva::Buffer(),
        freqsBuf,
        posType == RopePosType::MRoPE ? positions : eva::Buffer(),
    });

    const auto& shape = (*this)["in0"].shape();
    uint32_t H = outerSize(shape, 2);

    struct {
        uint32_t H, Tq, Dh, gridW, gridH;
        int32_t posOffset;
    } constants = { H, shape[shape.size() - 2], shape.back(), gridWidth_, gridHeight_, 0 };

    cmdBuff
        .bindPipeline(pipe)
        .bindDescSets({descSet})
        .setPushConstants(0, sizeof(constants), &constants)
        .dispatch2(constants.Dh / 2, constants.Tq, constants.H)
        .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / outBuf / eva::SYNC_SCOPE::COMPUTE_READ);
}

}   // namespace vai::node

#endif // VAI_NODES_ROPE_H
