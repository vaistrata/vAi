/*=============================================================================
  Written by   oneway@vaistrata.com
  Embodiments of the GR00T N1.7 checkpoints, transcribed from their
  processor_config.json (modality_configs) and statistics.json (key widths).
=============================================================================*/

#ifndef PRODUCTION_GR00T17_CONFIG_H
#define PRODUCTION_GR00T17_CONFIG_H

#include <algorithm>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace model::production::gr00t17 {


enum class ActionRep {
    Absolute,   // the output is the target
    Relative,   // the output is a change from the stateKey's current state
};

enum class ActionType {
    Eef,      // a pose: a relative one composes with the current pose
    NonEef,   // a vector: a relative one adds element-wise
};

enum class ActionFormat {
    Default,
    XyzRot6d,   // position 3, then a 6D rotation
};

struct StateKey
{
    const char* name;
    uint32_t dim;
};

struct ActionKey
{
    const char* name;
    uint32_t dim;
    ActionRep rep;
    ActionType type;
    ActionFormat format;
    const char* stateKey;
};

struct ImageSize
{
    uint32_t width;
    uint32_t height;
};

// The weight slices each per-embodiment layer of the checkpoint keeps; ids index them.
inline constexpr uint32_t numEmbodiments = 32;

// The eval transform a camera frame takes after the dataset's frame size, and Qwen3-VL's
// token size the vision input rounds to.
inline constexpr uint32_t frameShortestEdge = 256;     // the shorter side, before and after the crop
inline constexpr double frameCropFraction = 0.95;      // the centre kept of each side
inline constexpr uint32_t visionPixelsPerToken = 32;   // patch 16, merged 2 x 2


struct Embodiment
{
    const char* name;
    uint32_t id;                            // embodiment_id.json, the weight slice
    std::span<const int32_t> frameDeltas;   // video.delta_indices, dataset steps from now
    std::span<const char* const> cameras;   // video.modality_keys
    ImageSize frameSize;                    // the dataset's video, what a camera frame is padded to first
    std::span<const StateKey> state;        // concatenated in this order, then padded to stateDim
    std::span<const ActionKey> action;      // the output columns in this order, the rest padding
    uint32_t actionSteps;                   // the output rows this embodiment uses

    // Frames in time order, the cameras of one moment together.
    constexpr uint32_t frameCount() const { return uint32_t(frameDeltas.size() * cameras.size()); }

    // The size a camera frame reaches the vision tower at, whatever the camera gave:
    // frameSize, its shorter side to 256, the centre 95% of each side, the shorter side
    // to 256 again, then each side to the nearest multiple of 32. Each step rounds as
    // loadFrames' ImageProcessor does, the last as std::nearbyint (ties to even).
    constexpr ImageSize visionInputSize() const
    {
        const auto shorterTo = [](ImageSize s, uint32_t size) {
            const bool wide = s.width >= s.height;
            const uint32_t shorter = wide ? s.height : s.width;
            const uint32_t longer = wide ? s.width : s.height;
            const uint32_t scaled = uint32_t(double(uint64_t(size) * longer) / shorter);
            return wide ? ImageSize{ scaled, size } : ImageSize{ size, scaled };
        };
        const auto nearestMultiple = [](uint32_t v, uint32_t f) {
            const uint32_t q = v / f;
            const uint32_t r = v % f;
            return f * (2 * r > f || (2 * r == f && q % 2 == 1) ? q + 1 : q);
        };

        ImageSize s = shorterTo(frameSize, frameShortestEdge);
        s = { uint32_t(s.width * frameCropFraction), uint32_t(s.height * frameCropFraction) };
        s = shorterTo(s, frameShortestEdge);
        return { nearestMultiple(s.width, visionPixelsPerToken), nearestMultiple(s.height, visionPixelsPerToken) };
    }

    constexpr uint32_t stateWidth() const
    {
        uint32_t width = 0;
        for (const StateKey& key : state)
            width += key.dim;
        return width;
    }

    constexpr uint32_t actionWidth() const
    {
        uint32_t width = 0;
        for (const ActionKey& key : action)
            width += key.dim;
        return width;
    }
};


namespace embodiment_tables {
using enum ActionRep;
using enum ActionType;
using enum ActionFormat;
}   // namespace embodiment_tables


/////////////////////////////////////////////////////////////////////////////////////////
// real_g1_relative_eef_relative_joints
/////////////////////////////////////////////////////////////////////////////////////////
namespace embodiment_tables::g1 {

inline constexpr int32_t frames[] = { -20, 0 };
inline constexpr const char* cameras[] = { "ego_view" };
// clang-format off
inline constexpr StateKey state[] = {
    { "left_wrist_eef_9d", 9 },
    { "right_wrist_eef_9d", 9 },
    { "left_hand", 7 },
    { "right_hand", 7 },
    { "left_arm", 7 },
    { "right_arm", 7 },
    { "waist", 3 },
};
// clang-format on
// The two commands have no state of the same name; being absolute, they never read it.
inline constexpr ActionKey action[] = {
    { "left_wrist_eef_9d", 9, Relative, Eef, XyzRot6d, "left_wrist_eef_9d" },
    { "right_wrist_eef_9d", 9, Relative, Eef, XyzRot6d, "right_wrist_eef_9d" },
    { "left_hand", 7, Absolute, NonEef, Default, "left_hand" },
    { "right_hand", 7, Absolute, NonEef, Default, "right_hand" },
    { "left_arm", 7, Relative, NonEef, Default, "left_arm" },
    { "right_arm", 7, Relative, NonEef, Default, "right_arm" },
    { "waist", 3, Absolute, NonEef, Default, "waist" },
    { "base_height_command", 1, Absolute, NonEef, Default, "base_height_command" },
    { "navigate_command", 3, Absolute, NonEef, Default, "navigate_command" },
};

}   // namespace embodiment_tables::g1

inline constexpr Embodiment g1 = {
    .name = "real_g1_relative_eef_relative_joints",
    .id = 25,
    .frameDeltas = embodiment_tables::g1::frames,
    .cameras = embodiment_tables::g1::cameras,
    .frameSize = { 640, 480 },   // not published; NVIDIA's G1 finetunes take the head camera at this size
    .state = embodiment_tables::g1::state,
    .action = embodiment_tables::g1::action,
    .actionSteps = 40,
};


/////////////////////////////////////////////////////////////////////////////////////////
// real_r1_pro_sharpa_relative_eef_mecka
/////////////////////////////////////////////////////////////////////////////////////////
namespace embodiment_tables::r1_pro_sharpa_mecka {

inline constexpr int32_t frames[] = { -30, 0 };
inline constexpr const char* cameras[] = { "ego_view_cropratio_res320x240_freq30" };
inline constexpr StateKey state[] = {
    { "left_wrist_eef", 9 },
    { "right_wrist_eef", 9 },
    { "left_hand_joints", 22 },
    { "right_hand_joints", 22 },
};
inline constexpr ActionKey action[] = {
    { "left_wrist_eef", 9, Relative, Eef, XyzRot6d, "left_wrist_eef" },
    { "right_wrist_eef", 9, Relative, Eef, XyzRot6d, "right_wrist_eef" },
    { "left_hand_joints", 22, Absolute, NonEef, Default, "left_hand_joints" },
    { "right_hand_joints", 22, Absolute, NonEef, Default, "right_hand_joints" },
};

}   // namespace embodiment_tables::r1_pro_sharpa_mecka

inline constexpr Embodiment r1ProSharpaMecka = {
    .name = "real_r1_pro_sharpa_relative_eef_mecka",
    .id = 26,
    .frameDeltas = embodiment_tables::r1_pro_sharpa_mecka::frames,
    .cameras = embodiment_tables::r1_pro_sharpa_mecka::cameras,
    .frameSize = { 320, 240 },
    .state = embodiment_tables::r1_pro_sharpa_mecka::state,
    .action = embodiment_tables::r1_pro_sharpa_mecka::action,
    .actionSteps = 40,
};


/////////////////////////////////////////////////////////////////////////////////////////
// real_r1_pro_sharpa_relative_eef_human
/////////////////////////////////////////////////////////////////////////////////////////
namespace embodiment_tables::r1_pro_sharpa_human {

inline constexpr int32_t frames[] = { -20, 0 };
inline constexpr const char* cameras[] = {
    "ego_view_res320x240_freq20",
    "left_wrist_view_res320x240_freq20",
    "right_wrist_view_res320x240_freq20",
};
inline constexpr StateKey state[] = {
    { "left_wrist_eef", 9 },
    { "right_wrist_eef", 9 },
    { "left_hand_joints", 22 },
    { "right_hand_joints", 22 },
};
inline constexpr ActionKey action[] = {
    { "left_wrist_eef", 9, Relative, Eef, XyzRot6d, "left_wrist_eef" },
    { "right_wrist_eef", 9, Relative, Eef, XyzRot6d, "right_wrist_eef" },
    { "left_hand_joints", 22, Absolute, NonEef, Default, "left_hand_joints" },
    { "right_hand_joints", 22, Absolute, NonEef, Default, "right_hand_joints" },
};

}   // namespace embodiment_tables::r1_pro_sharpa_human

inline constexpr Embodiment r1ProSharpaHuman = {
    .name = "real_r1_pro_sharpa_relative_eef_human",
    .id = 26,
    .frameDeltas = embodiment_tables::r1_pro_sharpa_human::frames,
    .cameras = embodiment_tables::r1_pro_sharpa_human::cameras,
    .frameSize = { 320, 240 },
    .state = embodiment_tables::r1_pro_sharpa_human::state,
    .action = embodiment_tables::r1_pro_sharpa_human::action,
    .actionSteps = 40,
};


/////////////////////////////////////////////////////////////////////////////////////////
// real_r1_pro_sharpa_relative_eef
/////////////////////////////////////////////////////////////////////////////////////////
namespace embodiment_tables::r1_pro_sharpa {

inline constexpr int32_t frames[] = { -20, 0 };
inline constexpr const char* cameras[] = {
    "ego_view_res320x240_freq20",
    "left_wrist_view_res320x240_freq20",
    "right_wrist_view_res320x240_freq20",
};
inline constexpr StateKey state[] = {
    { "left_wrist_eef", 9 },
    { "right_wrist_eef", 9 },
    { "left_hand_joints", 22 },
    { "right_hand_joints", 22 },
};
inline constexpr ActionKey action[] = {
    { "left_wrist_eef", 9, Relative, Eef, XyzRot6d, "left_wrist_eef" },
    { "right_wrist_eef", 9, Relative, Eef, XyzRot6d, "right_wrist_eef" },
    { "left_hand_joints", 22, Absolute, NonEef, Default, "left_hand_joints" },
    { "right_hand_joints", 22, Absolute, NonEef, Default, "right_hand_joints" },
};

}   // namespace embodiment_tables::r1_pro_sharpa

inline constexpr Embodiment r1ProSharpa = {
    .name = "real_r1_pro_sharpa_relative_eef",
    .id = 26,
    .frameDeltas = embodiment_tables::r1_pro_sharpa::frames,
    .cameras = embodiment_tables::r1_pro_sharpa::cameras,
    .frameSize = { 320, 240 },
    .state = embodiment_tables::r1_pro_sharpa::state,
    .action = embodiment_tables::r1_pro_sharpa::action,
    .actionSteps = 40,
};


/////////////////////////////////////////////////////////////////////////////////////////
// xdof_relative_eef_relative_joint
/////////////////////////////////////////////////////////////////////////////////////////
namespace embodiment_tables::xdof {

inline constexpr int32_t frames[] = { -30, 0 };
inline constexpr const char* cameras[] = {
    "top_camera-images-rgb_320_240",
    "left_camera-images-rgb_320_240",
    "right_camera-images-rgb_320_240",
};
// statistics.json leaves the wrist poses' state and action stats empty; their width
// comes from relative_action.
// clang-format off
inline constexpr StateKey state[] = {
    { "left_wrist_eef", 9 },
    { "right_wrist_eef", 9 },
    { "left_gripper_pos", 1 },
    { "right_gripper_pos", 1 },
    { "left_joint_pos", 6 },
    { "right_joint_pos", 6 },
};
// clang-format on
inline constexpr ActionKey action[] = {
    { "left_wrist_eef", 9, Relative, Eef, XyzRot6d, "left_wrist_eef" },
    { "right_wrist_eef", 9, Relative, Eef, XyzRot6d, "right_wrist_eef" },
    { "left_gripper_pos", 1, Absolute, NonEef, Default, "left_gripper_pos" },
    { "right_gripper_pos", 1, Absolute, NonEef, Default, "right_gripper_pos" },
    { "left_joint_pos", 6, Relative, NonEef, Default, "left_joint_pos" },
    { "right_joint_pos", 6, Relative, NonEef, Default, "right_joint_pos" },
};

}   // namespace embodiment_tables::xdof

inline constexpr Embodiment xdof = {
    .name = "xdof_relative_eef_relative_joint",
    .id = 27,
    .frameDeltas = embodiment_tables::xdof::frames,
    .cameras = embodiment_tables::xdof::cameras,
    .frameSize = { 320, 240 },
    .state = embodiment_tables::xdof::state,
    .action = embodiment_tables::xdof::action,
    .actionSteps = 40,
};


/////////////////////////////////////////////////////////////////////////////////////////
// real_r1_pro_sharpa_relative_eef_maxinsights
/////////////////////////////////////////////////////////////////////////////////////////
namespace embodiment_tables::r1_pro_sharpa_maxinsights {

inline constexpr int32_t frames[] = { -30, 0 };
inline constexpr const char* cameras[] = { "ego_view_cropratio_res320x240_freq30" };
inline constexpr StateKey state[] = {
    { "left_wrist_eef", 9 },
    { "right_wrist_eef", 9 },
    { "left_hand_joints", 22 },
    { "right_hand_joints", 22 },
};
inline constexpr ActionKey action[] = {
    { "left_wrist_eef", 9, Relative, Eef, XyzRot6d, "left_wrist_eef" },
    { "right_wrist_eef", 9, Relative, Eef, XyzRot6d, "right_wrist_eef" },
    { "left_hand_joints", 22, Absolute, NonEef, Default, "left_hand_joints" },
    { "right_hand_joints", 22, Absolute, NonEef, Default, "right_hand_joints" },
};

}   // namespace embodiment_tables::r1_pro_sharpa_maxinsights

inline constexpr Embodiment r1ProSharpaMaxinsights = {
    .name = "real_r1_pro_sharpa_relative_eef_maxinsights",
    .id = 26,
    .frameDeltas = embodiment_tables::r1_pro_sharpa_maxinsights::frames,
    .cameras = embodiment_tables::r1_pro_sharpa_maxinsights::cameras,
    .frameSize = { 320, 240 },
    .state = embodiment_tables::r1_pro_sharpa_maxinsights::state,
    .action = embodiment_tables::r1_pro_sharpa_maxinsights::action,
    .actionSteps = 40,
};


/////////////////////////////////////////////////////////////////////////////////////////
// xdof_relative_eef_relative_joint_subtask
/////////////////////////////////////////////////////////////////////////////////////////
namespace embodiment_tables::xdof_subtask {

inline constexpr int32_t frames[] = { -30, 0 };
inline constexpr const char* cameras[] = {
    "top_camera-images-rgb_320_240",
    "left_camera-images-rgb_320_240",
    "right_camera-images-rgb_320_240",
};
// statistics.json leaves the wrist poses' state and action stats empty; their width
// comes from relative_action.
// clang-format off
inline constexpr StateKey state[] = {
    { "left_wrist_eef", 9 },
    { "right_wrist_eef", 9 },
    { "left_gripper_pos", 1 },
    { "right_gripper_pos", 1 },
    { "left_joint_pos", 6 },
    { "right_joint_pos", 6 },
};
// clang-format on
inline constexpr ActionKey action[] = {
    { "left_wrist_eef", 9, Relative, Eef, XyzRot6d, "left_wrist_eef" },
    { "right_wrist_eef", 9, Relative, Eef, XyzRot6d, "right_wrist_eef" },
    { "left_gripper_pos", 1, Absolute, NonEef, Default, "left_gripper_pos" },
    { "right_gripper_pos", 1, Absolute, NonEef, Default, "right_gripper_pos" },
    { "left_joint_pos", 6, Relative, NonEef, Default, "left_joint_pos" },
    { "right_joint_pos", 6, Relative, NonEef, Default, "right_joint_pos" },
};

}   // namespace embodiment_tables::xdof_subtask

inline constexpr Embodiment xdofSubtask = {
    .name = "xdof_relative_eef_relative_joint_subtask",
    .id = 27,
    .frameDeltas = embodiment_tables::xdof_subtask::frames,
    .cameras = embodiment_tables::xdof_subtask::cameras,
    .frameSize = { 320, 240 },
    .state = embodiment_tables::xdof_subtask::state,
    .action = embodiment_tables::xdof_subtask::action,
    .actionSteps = 40,
};


/////////////////////////////////////////////////////////////////////////////////////////
// oxe_droid_relative_eef_relative_joint
/////////////////////////////////////////////////////////////////////////////////////////
namespace embodiment_tables::oxe_droid {

inline constexpr int32_t frames[] = { -15, 0 };
inline constexpr const char* cameras[] = {
    "exterior_image_1_left",
    "wrist_image_left",
};
inline constexpr StateKey state[] = {
    { "eef_9d", 9 },
    { "gripper_position", 1 },
    { "joint_position", 7 },
};
inline constexpr ActionKey action[] = {
    { "eef_9d", 9, Relative, Eef, XyzRot6d, "eef_9d" },
    { "gripper_position", 1, Absolute, NonEef, Default, "gripper_position" },
    { "joint_position", 7, Relative, NonEef, Default, "joint_position" },
};

}   // namespace embodiment_tables::oxe_droid

inline constexpr Embodiment oxeDroid = {
    .name = "oxe_droid_relative_eef_relative_joint",
    .id = 24,
    .frameDeltas = embodiment_tables::oxe_droid::frames,
    .cameras = embodiment_tables::oxe_droid::cameras,
    .frameSize = { 320, 180 },   // Isaac-GR00T examples/DROID resizes every camera to this
    .state = embodiment_tables::oxe_droid::state,
    .action = embodiment_tables::oxe_droid::action,
    .actionSteps = 40,
};


namespace embodiment_tables::libero {

inline constexpr int32_t frames[] = { 0 };
inline constexpr const char* cameras[] = { "image", "wrist_image" };
inline constexpr StateKey state[] = {
    { "x", 1 }, { "y", 1 }, { "z", 1 }, { "roll", 1 }, { "pitch", 1 }, { "yaw", 1 }, { "gripper", 2 },
};
inline constexpr ActionKey action[] = {
    { "x", 1, Absolute, NonEef, Default, nullptr },       { "y", 1, Absolute, NonEef, Default, nullptr },
    { "z", 1, Absolute, NonEef, Default, nullptr },       { "roll", 1, Absolute, NonEef, Default, nullptr },
    { "pitch", 1, Absolute, NonEef, Default, nullptr },   { "yaw", 1, Absolute, NonEef, Default, nullptr },
    { "gripper", 1, Absolute, NonEef, Default, nullptr },
};

}   // namespace embodiment_tables::libero

inline constexpr Embodiment liberoSim = {
    .name = "libero_sim",
    .id = 2,
    .frameDeltas = embodiment_tables::libero::frames,
    .cameras = embodiment_tables::libero::cameras,
    .frameSize = { 256, 256 },
    .state = embodiment_tables::libero::state,
    .action = embodiment_tables::libero::action,
    .actionSteps = 16,
};


// clang-format off
inline constexpr const Embodiment* embodiments[] = {
    &g1,
    &r1ProSharpaMecka,
    &r1ProSharpaHuman,
    &r1ProSharpa,
    &xdof,
    &r1ProSharpaMaxinsights,
    &xdofSubtask,
    &oxeDroid,
    &liberoSim,
};
// clang-format on

static_assert(std::ranges::all_of(embodiments, [](const Embodiment* e) { return e->id < numEmbodiments; }));


constexpr const Embodiment& findEmbodiment(std::string_view name)
{
    for (const Embodiment* e : embodiments)
        if (name == e->name)
            return *e;
    throw std::invalid_argument("GR00T N1.7 has no embodiment " + std::string(name));
}


}   // namespace model::production::gr00t17

#endif   // PRODUCTION_GR00T17_CONFIG_H
