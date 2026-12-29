#ifndef EXPERIMENTAL_DA3_GROUPS_CAMERA_DECODER_H
#define EXPERIMENTAL_DA3_GROUPS_CAMERA_DECODER_H

#include "vai/nodes/concat.h"
#include "vai/nodes/linear.h"

namespace model::experimental::da3::group {


/////////////////////////////////////////////////////////////////////////////////////////
// CameraDecoder - camera token to pose encoding
// Input: in0 [S, dim]
// Output: out0 [S, 9] = (translation 3, quaternion xyzw 4, fov_h, fov_w)
//
// The encoding is camera-to-world; decodePose() turns it into the extrinsics and
// intrinsics the original reports.
/////////////////////////////////////////////////////////////////////////////////////////
struct CameraDecoder : public vai::NodeGroup
{
    static constexpr uint32_t poseDim = 9;

    struct Config
    {
        uint32_t dim;
    };

    vai::node::Linear fc1, fc2;      // [S, dim] -> [S, dim], ReLU each
    vai::node::Linear translation;   //          -> [S, 3]
    vai::node::Linear rotation;      //          -> [S, 4]
    vai::node::Linear fov;           //          -> [S, 2], ReLU
    vai::node::Concat pose;          //          -> [S, 9]

    CameraDecoder(Config config)
    : fc1({ .inDim = config.dim, .outDim = config.dim, .actType = vai::ActType::Relu })
    , fc2({ .inDim = config.dim, .outDim = config.dim, .actType = vai::ActType::Relu })
    , translation({ .inDim = config.dim, .outDim = 3, .oDtype = vai::Dtype::Fp32 })
    , rotation({ .inDim = config.dim, .outDim = 4, .oDtype = vai::Dtype::Fp32 })
    , fov({ .inDim = config.dim, .outDim = 2, .actType = vai::ActType::Relu, .oDtype = vai::Dtype::Fp32 })
    , pose({ .axis = -1, .inputCount = 3 })
    {
        // clang-format off
        fc1 - fc2 - translation - "in0"/pose;
              fc2 - rotation    - "in1"/pose;
              fc2 - fov         - "in2"/pose;
        // clang-format on

        defineSlot("in0", fc1.slot("in0"));
        defineSlot("out0", pose.slot("out0"));
    }
};


}   // namespace model::experimental::da3::group

#endif   // EXPERIMENTAL_DA3_GROUPS_CAMERA_DECODER_H
