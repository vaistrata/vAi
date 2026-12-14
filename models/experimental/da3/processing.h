#ifndef EXPERIMENTAL_DA3_PROCESSING_H
#define EXPERIMENTAL_DA3_PROCESSING_H

#include "vai/utils/image-processor.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace model::experimental::da3 {


/////////////////////////////////////////////////////////////////////////////////////////
// Preprocessing - the original's "upper_bound_resize"
//
// The longer side goes to processRes, keeping the aspect ratio, then each side snaps
// to its nearest multiple of the patch size (the encoder's, 14), and the pixels are
// standardized with ImageNet's statistics.
//
// The original resizes with OpenCV on 8-bit pixels: INTER_AREA when a step shrinks
// the image and INTER_CUBIC when it enlarges one. resizeImage() follows both filters
// in floating point, so a pixel may land one 8-bit level away from OpenCV's fixed-point
// result.
/////////////////////////////////////////////////////////////////////////////////////////

struct ImageSize
{
    uint32_t width = 0;
    uint32_t height = 0;

    bool operator==(const ImageSize&) const = default;
};

// RGB, HWC, 8 bits per channel.
struct Image
{
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<uint8_t> pixels;

    ImageSize size() const { return { width, height }; }
};

inline constexpr uint32_t defaultProcessRes = 504;

// The longer side at processRes, before the snap to the patch size.
inline ImageSize boundedSize(ImageSize source, uint32_t processRes = defaultProcessRes)
{
    const uint32_t longest = std::max(source.width, source.height);
    if (longest == processRes)
        return source;
    const double scale = double(processRes) / double(longest);
    return {
        std::max<uint32_t>(1, uint32_t(std::lrint(double(source.width) * scale))),
        std::max<uint32_t>(1, uint32_t(std::lrint(double(source.height) * scale))),
    };
}

// Each side at its nearest multiple of the patch size; a tie goes up.
inline ImageSize patchAlignedSize(ImageSize size, uint32_t patchSize)
{
    auto nearest = [patchSize](uint32_t x) {
        const uint32_t down = (x / patchSize) * patchSize;
        const uint32_t up = down + patchSize;
        return std::max<uint32_t>(patchSize, (up - x <= x - down) ? up : down);
    };
    return { nearest(size.width), nearest(size.height) };
}

inline Image loadImage(const std::string& path)
{
    vai::utils::ImageProcessor decoded(path);
    const std::vector<float>& values = decoded;   // RGB, HWC, 0~255 at the source size

    Image image;
    image.width = decoded.geometry().sourceWidth;
    image.height = decoded.geometry().sourceHeight;
    image.pixels.resize(values.size());
    for (size_t i = 0; i < values.size(); ++i)
        image.pixels[i] = uint8_t(std::clamp(std::lrint(values[i]), 0l, 255l));
    return image;
}


// One source sample feeding one output sample along an axis.
struct Tap
{
    uint32_t dst;
    uint32_t src;
    float weight;
};

// cv2.INTER_AREA: output d averages the source span [d * scale, (d + 1) * scale),
// partially covered pixels by their covered share.
inline std::vector<Tap> areaTaps(uint32_t srcSize, uint32_t dstSize)
{
    const double scale = double(srcSize) / double(dstSize);
    std::vector<Tap> taps;
    for (uint32_t d = 0; d < dstSize; ++d)
    {
        const double begin = d * scale;
        const double end = begin + scale;
        const double cell = std::min(scale, double(srcSize) - begin);

        int32_t last = std::min(int32_t(std::floor(end)), int32_t(srcSize) - 1);
        int32_t first = std::min(int32_t(std::ceil(begin)), last);

        if (first - begin > 1e-3)
            taps.push_back({ d, uint32_t(first - 1), float((first - begin) / cell) });
        for (int32_t s = first; s < last; ++s)
            taps.push_back({ d, uint32_t(s), float(1.0 / cell) });
        if (end - last > 1e-3)
            taps.push_back({ d, uint32_t(last), float(std::min(std::min(end - last, 1.0), cell) / cell) });
    }
    return taps;
}

// cv2.INTER_CUBIC: four taps of the A = -0.75 kernel around the aligned pixel
// center, borders replicated. No antialiasing, whichever way the size goes.
inline std::vector<Tap> cubicTaps(uint32_t srcSize, uint32_t dstSize)
{
    constexpr float A = -0.75f;
    const double scale = double(srcSize) / double(dstSize);
    std::vector<Tap> taps;
    taps.reserve(size_t(dstSize) * 4);
    for (uint32_t d = 0; d < dstSize; ++d)
    {
        const float real = float((d + 0.5) * scale - 0.5);
        const int32_t base = int32_t(std::floor(real));
        const float t = real - float(base);

        float weight[4];
        weight[0] = ((A * (t + 1) - 5 * A) * (t + 1) + 8 * A) * (t + 1) - 4 * A;
        weight[1] = ((A + 2) * t - (A + 3)) * t * t + 1;
        weight[2] = ((A + 2) * (1 - t) - (A + 3)) * (1 - t) * (1 - t) + 1;
        weight[3] = 1.0f - weight[0] - weight[1] - weight[2];
        for (int32_t k = 0; k < 4; ++k)
            taps.push_back({ d, uint32_t(std::clamp(base - 1 + k, 0, int32_t(srcSize) - 1)), weight[k] });
    }
    return taps;
}

// Resamples to size with the filter the original picks for the step: area when
// neither side grows, cubic otherwise. Separable, rows after columns.
inline Image resizeImage(const Image& source, ImageSize size)
{
    if (source.size() == size)
        return source;

    const bool enlarges = size.width > source.width || size.height > source.height;
    const auto taps = enlarges ? cubicTaps : areaTaps;
    const std::vector<Tap> columns = taps(source.width, size.width);
    const std::vector<Tap> rows = taps(source.height, size.height);

    constexpr uint32_t C = 3;
    std::vector<float> wide(size_t(source.height) * size.width * C, 0.0f);   // columns resampled
    for (uint32_t y = 0; y < source.height; ++y)
    {
        const uint8_t* in = &source.pixels[size_t(y) * source.width * C];
        float* out = &wide[size_t(y) * size.width * C];
        for (const Tap& tap : columns)
            for (uint32_t c = 0; c < C; ++c)
                out[tap.dst * C + c] += tap.weight * float(in[tap.src * C + c]);
    }

    std::vector<float> full(size_t(size.height) * size.width * C, 0.0f);
    for (const Tap& tap : rows)
    {
        const float* in = &wide[size_t(tap.src) * size.width * C];
        float* out = &full[size_t(tap.dst) * size.width * C];
        for (size_t i = 0; i < size_t(size.width) * C; ++i)
            out[i] += tap.weight * in[i];
    }

    Image result{ size.width, size.height, std::vector<uint8_t>(full.size()) };
    for (size_t i = 0; i < full.size(); ++i)
        result.pixels[i] = uint8_t(std::clamp(std::lrint(full[i]), 0l, 255l));
    return result;
}

// The image at its processing size: the longer side to processRes, then the snap
// to the patch size, as two 8-bit steps the way the original takes them.
inline Image resizeForModel(const Image& source, uint32_t patchSize, uint32_t processRes = defaultProcessRes)
{
    const ImageSize bounded = boundedSize(source.size(), processRes);
    return resizeImage(resizeImage(source, bounded), patchAlignedSize(bounded, patchSize));
}

// [3, H, W] of (pixel / 255 - mean) / std, the layout one view of the "inImages" input takes.
inline std::vector<float> standardize(const Image& image)
{
    // clang-format off
    return vai::utils::ImageProcessor(image.pixels.data(), image.width, image.height)
        .normalize(0.0f, 1.0f)
        .standardize({ 0.485f, 0.456f, 0.406f }, { 0.229f, 0.224f, 0.225f })
        .chw();
    // clang-format on
}


/////////////////////////////////////////////////////////////////////////////////////////
// Postprocessing
/////////////////////////////////////////////////////////////////////////////////////////

// A view's camera as the original reports it: world-to-camera extrinsics (OpenCV
// axes, [R | t] row-major) and pinhole intrinsics in pixels of the processed image.
struct Camera
{
    std::array<float, 12> worldToCamera;
    float fx, fy, cx, cy;
};

// One row of the "pose" output: translation (3), quaternion xyzw (4), fov_h, fov_w
// of the camera-to-world transform.
inline Camera decodePose(const float* pose, ImageSize size)
{
    const float tx = pose[0], ty = pose[1], tz = pose[2];
    const float i = pose[3], j = pose[4], k = pose[5], r = pose[6];
    const float twoS = 2.0f / (i * i + j * j + k * k + r * r);

    // Camera-to-world rotation, row-major.
    const float R[9] = {
        1 - twoS * (j * j + k * k), twoS * (i * j - k * r),     twoS * (i * k + j * r),
        twoS * (i * j + k * r),     1 - twoS * (i * i + k * k), twoS * (j * k - i * r),
        twoS * (i * k - j * r),     twoS * (j * k + i * r),     1 - twoS * (i * i + j * j),
    };

    // Its inverse: [R^T | -R^T t].
    Camera camera;
    for (uint32_t row = 0; row < 3; ++row)
    {
        for (uint32_t col = 0; col < 3; ++col)
            camera.worldToCamera[row * 4 + col] = R[col * 3 + row];
        camera.worldToCamera[row * 4 + 3] = -(R[0 * 3 + row] * tx + R[1 * 3 + row] * ty + R[2 * 3 + row] * tz);
    }

    camera.fy = float(size.height) / 2.0f / std::max(std::tan(pose[7] / 2.0f), 1e-6f);
    camera.fx = float(size.width) / 2.0f / std::max(std::tan(pose[8] / 2.0f), 1e-6f);
    camera.cx = float(size.width) / 2.0f;
    camera.cy = float(size.height) / 2.0f;
    return camera;
}

// Metric-Large's depth in meters, given the focal length in pixels of the
// processed image (the mean of fx and fy).
inline void scaleToMeters(std::vector<float>& depth, float focal)
{
    for (float& d : depth)
        d *= focal / 300.0f;
}

// The q-quantile of values by linear interpolation between order statistics,
// as numpy.percentile and torch.quantile.
inline float quantile(std::vector<float> values, float q)
{
    if (values.empty())
        return 0.0f;
    const float position = q * float(values.size() - 1);
    const size_t lower = size_t(position);
    const size_t upper = std::min(lower + 1, values.size() - 1);
    std::nth_element(values.begin(), values.begin() + lower, values.end());
    const float low = values[lower];
    const float high = *std::min_element(values.begin() + upper, values.end());
    return low + (position - float(lower)) * (high - low);
}

// The sky map's value from which a pixel is sky, as the original's compute_sky_mask.
inline constexpr float skyThreshold = 0.3f;

// The monocular checkpoints' sky handling: where sky is at least threshold the depth
// becomes the 99th percentile of the rest. depth and sky hold every view of the
// pass, which the original fills together. Left as it is when either side has 10
// pixels or fewer. The original samples 100000 pixels for the percentile once
// there are more; this takes all of them.
inline void fillSky(std::vector<float>& depth, const std::vector<float>& sky, float threshold = skyThreshold)
{
    std::vector<float> ground;
    ground.reserve(depth.size());
    size_t skyPixels = 0;
    for (size_t i = 0; i < depth.size(); ++i)
    {
        if (sky[i] >= threshold)
            ++skyPixels;
        else if (std::isfinite(depth[i]))   // a depth that is not a number has no place in an ordering
            ground.push_back(depth[i]);
    }
    if (ground.size() <= 10 || skyPixels <= 10)
        return;

    const float farthest = quantile(std::move(ground), 0.99f);
    for (size_t i = 0; i < depth.size(); ++i)
        if (sky[i] >= threshold)
            depth[i] = farthest;
}


}   // namespace model::experimental::da3

#endif   // EXPERIMENTAL_DA3_PROCESSING_H
