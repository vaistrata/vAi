#ifndef EXPERIMENTAL_LFM2VL_GROUPS_PROJECTOR_H
#define EXPERIMENTAL_LFM2VL_GROUPS_PROJECTOR_H

#include "models/experimental/lfm2vl/nodes/pixel-unshuffle.h"
#include "vai/nodes/linear.h"

namespace model::experimental::lfm2vl::group {


/////////////////////////////////////////////////////////////////////////////////////////
// Projector - vision -> LM connector
// Input : in0 [gridH * gridW, visionDim], the grid set per image (setGrid)
// Output: out0 [(gridH / f) * (gridW / f), lmDim]
//
// out0 = linear2(gelu(linear1(unshuffle(in0))))
//
// The checkpoint's projector_hidden_act is the exact (erf) gelu, where the
// SigLIP2 tower ahead of it runs the tanh approximation. Both projections carry
// a bias, which the loader fills.
/////////////////////////////////////////////////////////////////////////////////////////
struct Projector : public vai::NodeGroup
{
    struct Config
    {
        uint32_t visionDim;   // the tower's embedDim
        uint32_t hiddenDim;   // projector_hidden_size
        uint32_t lmDim;       // the decoder's embedDim
        uint32_t factor;      // downsample_factor
        uint32_t gridSide;    // the grid recorded first; setGrid() moves it
    };

    node::PixelUnshuffle unshuffle;
    vai::node::Linear linear1;   // f*f*C -> hiddenDim, exact gelu
    vai::node::Linear linear2;   // hiddenDim -> lmDim

    Projector(const Config& config)
    : unshuffle({
          .gridH = config.gridSide,
          .gridW = config.gridSide,
          .factor = config.factor,
          .channels = config.visionDim,
      })
    , linear1({
          .inDim = config.factor * config.factor * config.visionDim,
          .outDim = config.hiddenDim,
          .actType = vai::ActType::Gelu,
      })
    , linear2({ .inDim = config.hiddenDim, .outDim = config.lmDim })
    {
        unshuffle - linear1 - linear2;

        defineSlot("in0", unshuffle.slot("in0"));
        defineSlot("out0", linear2.slot("out0"));
    }

    void setGrid(uint32_t gridH, uint32_t gridW) { unshuffle.setGrid(gridH, gridW); }
};


}   // namespace model::experimental::lfm2vl::group

#endif   // EXPERIMENTAL_LFM2VL_GROUPS_PROJECTOR_H
