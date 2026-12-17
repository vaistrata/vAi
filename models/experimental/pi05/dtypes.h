#ifndef EXPERIMENTAL_PI05_DTYPES_H
#define EXPERIMENTAL_PI05_DTYPES_H

#include "net.h"

namespace model::experimental::pi05 {

// For nets whose oDefaultDtype is Fp16, as OpenVINO runs its graphs. The vision tower's and the action
// expert's residual streams stay in fp32: the cheapest dtypes that bring the actions closer to the fp32
// reference than OpenVINO's. A stream is raised whole, from the node that opens it: a residual of
// another dtype than its sum's comes out wrong.
template <>
inline void PrefillNet::tuneDtypes<"fp16">(vai::DtypeTuner& tune)
{
    const auto f32 = vai::Dtype::Fp32;

    tune(patchEmbed.project.oDtype(), f32);
    for (auto& b : visionEncoder.blocks)
    {
        tune(b.mhAttn.projOut.oDtype(), f32);
        tune(b.ffn.fc2.oDtype(), f32);
    }
    if (visionEncoder.finalNorm)   // in place: the residual's dtype
        tune(visionEncoder.finalNorm->oDtype(), f32);
}

template <>
inline void DecodeNet::tuneDtypes<"fp16">(vai::DtypeTuner& tune)
{
    const auto f32 = vai::Dtype::Fp32;

    for (auto& b : actionDecoder.blocks)
    {
        tune(b.fma1.oDtype(), f32);
        tune(b.fma2.oDtype(), f32);
    }
}

}   // namespace model::experimental::pi05

#endif   // EXPERIMENTAL_PI05_DTYPES_H
