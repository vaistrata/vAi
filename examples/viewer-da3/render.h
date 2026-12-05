#ifndef EXAMPLES_VIEWER_DA3_RENDER_H
#define EXAMPLES_VIEWER_DA3_RENDER_H

#include "models/experimental/da3/processing.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <format>
#include <iterator>
#include <limits>
#include <numbers>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace viewer {

namespace da3 = model::experimental::da3;

using Vec3 = std::array<float, 3>;

inline Vec3 operator+(const Vec3& a, const Vec3& b)
{
    return { a[0] + b[0], a[1] + b[1], a[2] + b[2] };
}

inline Vec3 operator-(const Vec3& a, const Vec3& b)
{
    return { a[0] - b[0], a[1] - b[1], a[2] - b[2] };
}

inline Vec3 operator*(const Vec3& a, float s)
{
    return { a[0] * s, a[1] * s, a[2] * s };
}

inline float dot(const Vec3& a, const Vec3& b)
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

inline Vec3 cross(const Vec3& a, const Vec3& b)
{
    return { a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] };
}

inline Vec3 normalize(const Vec3& a)
{
    return a * (1.0f / std::sqrt(std::max(dot(a, a), 1e-20f)));
}


/////////////////////////////////////////////////////////////////////////////////////////
// Frame - the picture on screen
//
// A pixel is 0xAARRGGBB, the bytes of a B8G8R8A8 image on a little-endian host.
/////////////////////////////////////////////////////////////////////////////////////////
struct Frame
{
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<uint32_t> pixels;

    Frame(uint32_t width, uint32_t height)
    : width(width)
    , height(height)
    , pixels(size_t(width) * height)
    {
    }

    static constexpr uint32_t pack(uint8_t r, uint8_t g, uint8_t b)
    {
        return 0xFF000000u | (uint32_t(r) << 16) | (uint32_t(g) << 8) | uint32_t(b);
    }
};

inline constexpr uint32_t backgroundColor = Frame::pack(24, 26, 30);


// One view and what the net estimated for it.
struct View
{
    const da3::Image* image = nullptr;   // at the processing size; outlives this
    std::vector<float> depth;            // [H * W]
    std::vector<uint8_t> sky;            // [H * W], 1 where the view is sky, monocular only
    da3::Camera camera;                  // assumedCamera() for the monocular checkpoints

    // Whether pixel i gives the cloud a point: the sky and invalid depths do not.
    bool hasPoint(size_t i) const { return depth[i] > 0.0f && std::isfinite(depth[i]) && (sky.empty() || !sky[i]); }
};

// A camera at the world's origin, its principal point at the image's center.
inline da3::Camera assumedCamera(da3::ImageSize size, float focal)
{
    da3::Camera camera{};
    camera.worldToCamera = { 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0 };
    camera.fx = camera.fy = focal;
    camera.cx = float(size.width) / 2.0f;
    camera.cy = float(size.height) / 2.0f;
    return camera;
}


/////////////////////////////////////////////////////////////////////////////////////////
// Point cloud - every view's pixels lifted to the scene
/////////////////////////////////////////////////////////////////////////////////////////

// A camera's world-to-camera transform [R | t], both ways.
struct Pose
{
    std::array<float, 9> R;   // world-to-camera, row-major
    Vec3 t;

    explicit Pose(const da3::Camera& camera)
    : R{ camera.worldToCamera[0], camera.worldToCamera[1], camera.worldToCamera[2],
         camera.worldToCamera[4], camera.worldToCamera[5], camera.worldToCamera[6],
         camera.worldToCamera[8], camera.worldToCamera[9], camera.worldToCamera[10] }
    , t{ camera.worldToCamera[3], camera.worldToCamera[7], camera.worldToCamera[11] }
    {
    }

    Vec3 toWorld(const Vec3& point) const
    {
        const Vec3 p = point - t;
        return {
            R[0] * p[0] + R[3] * p[1] + R[6] * p[2],
            R[1] * p[0] + R[4] * p[1] + R[7] * p[2],
            R[2] * p[0] + R[5] * p[1] + R[8] * p[2]
        };
    }

    Vec3 toCamera(const Vec3& point) const
    {
        return {
            R[0] * point[0] + R[1] * point[1] + R[2] * point[2] + t[0],
            R[3] * point[0] + R[4] * point[1] + R[5] * point[2] + t[1],
            R[6] * point[0] + R[7] * point[1] + R[8] * point[2] + t[2]
        };
    }
};

// The point of the camera's frame that pixel position (x, y) shows at this depth.
inline Vec3 unproject(const da3::Camera& camera, float x, float y, float depth)
{
    return { (x - camera.cx) / camera.fx * depth, (y - camera.cy) / camera.fy * depth, depth };
}

struct Cloud
{
    std::vector<Vec3> positions;    // world: x right, y down, z ahead
    std::vector<uint32_t> colors;   // Frame pixels
    std::vector<float> extents;     // world width of the view pixel behind each point
};

// A point for each pixel that has one, in its view's color.
inline Cloud buildCloud(std::span<const View> views)
{
    Cloud cloud;
    size_t total = 0;
    for (const View& view : views)
        total += view.depth.size();
    cloud.positions.reserve(total);
    cloud.colors.reserve(total);
    cloud.extents.reserve(total);

    for (const View& view : views)
    {
        const uint32_t W = view.image->width, H = view.image->height;
        const da3::Camera& camera = view.camera;
        const Pose pose(camera);
        const uint8_t* rgb = view.image->pixels.data();

        for (uint32_t y = 0; y < H; ++y)
            for (uint32_t x = 0; x < W; ++x)
            {
                const size_t i = size_t(y) * W + x;
                if (!view.hasPoint(i))
                    continue;

                const float d = view.depth[i];
                cloud.positions.push_back(pose.toWorld(unproject(camera, float(x) + 0.5f, float(y) + 0.5f, d)));
                cloud.colors.push_back(Frame::pack(rgb[i * 3], rgb[i * 3 + 1], rgb[i * 3 + 2]));
                cloud.extents.push_back(d / camera.fx);
            }
    }
    return cloud;
}


// A camera that turns around a target, looking along the world's +z at yaw = pitch = 0.
struct OrbitCamera
{
    Vec3 target{ 0, 0, 1 };
    float distance = 1.0f;
    float yaw = 0.0f;     // radians; positive moves the camera left
    float pitch = 0.0f;   // radians; positive moves the camera up
    float fovY = 0.9f;    // radians

    static constexpr float maxPitch = 1.5f;

    Vec3 eye() const
    {
        const Vec3 offset = { -std::sin(yaw) * std::cos(pitch), -std::sin(pitch), -std::cos(yaw) * std::cos(pitch) };
        return target + offset * distance;
    }

    // right, down and forward in the world
    std::array<Vec3, 3> axes() const
    {
        const Vec3 forward = normalize(target - eye());
        const Vec3 right = normalize(cross(Vec3{ 0, 1, 0 }, forward));
        return { right, cross(forward, right), forward };
    }

    // Turns the scene with a drag of (dx, dy) pixels.
    void orbit(float dx, float dy)
    {
        constexpr float radiansPerPixel = 0.005f;
        yaw += dx * radiansPerPixel;
        pitch = std::clamp(pitch + dy * radiansPerPixel, -maxPitch, maxPitch);
    }

    // Slides the scene with a drag of (dx, dy) pixels, exact at the target's depth.
    void pan(float dx, float dy, uint32_t frameHeight)
    {
        const float worldPerPixel = 2.0f * distance * std::tan(fovY / 2.0f) / float(frameHeight);
        const auto [right, down, forward] = axes();
        target = target - right * (dx * worldPerPixel) - down * (dy * worldPerPixel);
    }

    // Each wheel step moves about a tenth of the way to the target.
    void zoom(float steps) { distance = std::max(distance * std::exp(-0.1f * steps), 1e-4f); }
};

// World to frame pixels through an orbit camera.
struct Projector
{
    Vec3 eye;
    std::array<Vec3, 3> axes;
    float focal;   // pixels
    float cx, cy;
    float near;

    Projector(const OrbitCamera& camera, const Frame& frame)
    : eye(camera.eye())
    , axes(camera.axes())
    , focal(float(frame.height) / 2.0f / std::tan(camera.fovY / 2.0f))
    , cx(float(frame.width) / 2.0f)
    , cy(float(frame.height) / 2.0f)
    , near(camera.distance * 1e-3f)
    {
    }

    // The point's pixel position and depth; false behind the near plane or where the
    // position is not finite.
    bool project(const Vec3& point, float& x, float& y, float& z) const
    {
        const Vec3 p = point - eye;
        z = dot(p, axes[2]);
        if (z <= near)
            return false;
        const float scale = focal / z;
        x = cx + dot(p, axes[0]) * scale;
        y = cy + dot(p, axes[1]) * scale;
        return std::isfinite(x) && std::isfinite(y);
    }
};

// Draws the points as squares, the nearest at each pixel. A square is the size its view
// pixel has from here, times scale. depths is the frame's depth buffer, which
// drawCameras() goes on with.
inline void drawCloud(Frame& frame, std::vector<float>& depths, const Cloud& cloud, const OrbitCamera& camera)
{
    constexpr float scale = 1.25f;    // above 1 closes the gaps in slanted surfaces
    constexpr int32_t maxSize = 12;   // pixels a side; bounds the work for points near the camera
    constexpr float margin = float(maxSize);

    std::fill(frame.pixels.begin(), frame.pixels.end(), backgroundColor);
    depths.assign(frame.pixels.size(), std::numeric_limits<float>::infinity());

    const Projector projector(camera, frame);
    const int32_t W = int32_t(frame.width), H = int32_t(frame.height);

    for (size_t i = 0; i < cloud.positions.size(); ++i)
    {
        float x, y, z;
        if (!projector.project(cloud.positions[i], x, y, z))
            continue;
        if (x < -margin || x > float(W) + margin || y < -margin || y > float(H) + margin)
            continue;

        const float covered = std::min(cloud.extents[i] * projector.focal / z * scale, float(maxSize));
        const int32_t size = covered > 1.0f ? int32_t(std::ceil(covered)) : 1;
        const int32_t before = size / 2, after = size - before;

        const int32_t px = int32_t(std::floor(x)), py = int32_t(std::floor(y));
        const int32_t x0 = std::max(px - before, 0), x1 = std::min(px + after, W);
        const int32_t y0 = std::max(py - before, 0), y1 = std::min(py + after, H);
        const uint32_t color = cloud.colors[i];
        for (int32_t v = y0; v < y1; ++v)
            for (int32_t u = x0; u < x1; ++u)
            {
                const size_t at = size_t(v) * frame.width + size_t(u);
                if (z < depths[at])
                {
                    depths[at] = z;
                    frame.pixels[at] = color;
                }
            }
    }
}

// Draws a line between two world points, two pixels thick, where nothing is nearer.
inline void drawSegment(
    Frame& frame, const std::vector<float>& depths, const Projector& projector, const Vec3& a, const Vec3& b,
    uint32_t color)
{
    float ax, ay, az, bx, by, bz;
    if (!projector.project(a, ax, ay, az) || !projector.project(b, bx, by, bz))
        return;

    // Clipped to the frame (Liang-Barsky), with a pixel more at the left and the top
    // for the thickness.
    const float dx = bx - ax, dy = by - ay;
    float t0 = 0.0f, t1 = 1.0f;
    auto clip = [&](float p, float q) {   // keeps the t for which p * t <= q
        if (p == 0.0f)
            return q >= 0.0f;
        const float r = q / p;
        if (p < 0.0f)
            t0 = std::max(t0, r);
        else
            t1 = std::min(t1, r);
        return t0 <= t1;
    };
    if (!clip(-dx, ax + 1.0f) || !clip(dx, float(frame.width) - ax) || !clip(-dy, ay + 1.0f) ||
        !clip(dy, float(frame.height) - ay))
        return;

    const int32_t steps = std::max(int32_t(std::ceil(std::max(std::abs(dx), std::abs(dy)) * (t1 - t0))), 1);
    for (int32_t s = 0; s <= steps; ++s)
    {
        const float t = t0 + (t1 - t0) * float(s) / float(steps);
        const int32_t x = int32_t(std::lround(ax + dx * t));
        const int32_t y = int32_t(std::lround(ay + dy * t));
        // 1 / z is linear along the line. 0.995 keeps an outline in front of the picture
        // it borders.
        const float z = 0.995f / ((1.0f - t) / az + t / bz);
        for (int32_t v = y; v <= y + 1; ++v)
            for (int32_t u = x; u <= x + 1; ++u)
            {
                if (u < 0 || v < 0 || u >= int32_t(frame.width) || v >= int32_t(frame.height))
                    continue;
                const size_t at = size_t(v) * frame.width + size_t(u);
                if (z <= depths[at])
                    frame.pixels[at] = color;
            }
    }
}

// The world corners of a view's picture, which stands `size` ahead of its camera.
inline std::array<Vec3, 4> pictureCorners(const View& view, const Pose& pose, float size)
{
    const float W = float(view.image->width), H = float(view.image->height);
    return {
        pose.toWorld(unproject(view.camera, 0, 0, size)),
        pose.toWorld(unproject(view.camera, W, 0, size)),
        pose.toWorld(unproject(view.camera, W, H, size)),
        pose.toWorld(unproject(view.camera, 0, H, size)),
    };
}

// Draws a view's picture: the ray of each frame pixel meets the picture's plane, and
// the view's intrinsics give the pixel there.
inline void drawPicture(
    Frame& frame, std::vector<float>& depths, const Projector& projector, const View& view, float size)
{
    const da3::Camera& camera = view.camera;
    const Pose pose(camera);
    const float W = float(view.image->width), H = float(view.image->height);

    // The box around the corners. A picture with a corner behind the near plane is
    // left out.
    float minX = float(frame.width), minY = float(frame.height), maxX = 0.0f, maxY = 0.0f;
    for (const Vec3& corner : pictureCorners(view, pose, size))
    {
        float x, y, z;
        if (!projector.project(corner, x, y, z))
            return;
        minX = std::min(minX, x);
        minY = std::min(minY, y);
        maxX = std::max(maxX, x);
        maxY = std::max(maxY, y);
    }
    const uint32_t x0 = uint32_t(std::clamp(std::floor(minX), 0.0f, float(frame.width)));
    const uint32_t x1 = uint32_t(std::clamp(std::ceil(maxX), 0.0f, float(frame.width)));
    const uint32_t y0 = uint32_t(std::clamp(std::floor(minY), 0.0f, float(frame.height)));
    const uint32_t y1 = uint32_t(std::clamp(std::ceil(maxY), 0.0f, float(frame.height)));

    const Vec3 center = pose.toWorld({ 0, 0, 0 });
    const Vec3 normal = pose.toWorld({ 0, 0, 1 }) - center;
    const float offset = dot(pose.toWorld({ 0, 0, size }) - projector.eye, normal);

    for (uint32_t y = y0; y < y1; ++y)
        for (uint32_t x = x0; x < x1; ++x)
        {
            // The pixel's ray, 1 deep.
            const Vec3 ray =
                projector.axes[0] * ((float(x) + 0.5f - projector.cx) / projector.focal) +
                projector.axes[1] * ((float(y) + 0.5f - projector.cy) / projector.focal) + projector.axes[2];
            const float z = offset / dot(ray, normal);   // where the ray meets the plane
            const size_t at = size_t(y) * frame.width + x;
            if (!(z > projector.near && z < depths[at]))
                continue;

            const Vec3 hit = pose.toCamera(projector.eye + ray * z);
            const float u = camera.fx * hit[0] / size + camera.cx;
            const float v = camera.fy * hit[1] / size + camera.cy;
            if (!(u >= 0.0f && u < W && v >= 0.0f && v < H))
                continue;

            const uint8_t* rgb = &view.image->pixels[(size_t(v) * view.image->width + size_t(u)) * 3];
            depths[at] = z;
            frame.pixels[at] = Frame::pack(rgb[0], rgb[1], rgb[2]);
        }
}

// Draws each view's camera:
//   - its picture, `size` ahead of it;
//   - a pyramid from its center to the picture's corners, white for the reference
//     view and one of six colors for the others;
//   - its axes, x red, y green and z blue.
inline void drawCameras(
    Frame& frame, std::vector<float>& depths, std::span<const View> views, uint32_t referenceView,
    const OrbitCamera& camera, float size)
{
    constexpr uint32_t referenceColor = Frame::pack(255, 255, 255);
    constexpr uint32_t otherColors[] = {
        Frame::pack(255, 176, 32), Frame::pack(64, 200, 255),  Frame::pack(255, 96, 208),
        Frame::pack(96, 224, 112), Frame::pack(160, 128, 255), Frame::pack(255, 112, 80),
    };
    constexpr uint32_t axisColors[3] = {
        Frame::pack(255, 64, 64),
        Frame::pack(64, 224, 64),
        Frame::pack(80, 128, 255),
    };

    const Projector projector(camera, frame);

    // The pictures go first, so they can hide the lines behind them.
    for (const View& view : views)
        drawPicture(frame, depths, projector, view, size);

    size_t others = 0;
    for (size_t s = 0; s < views.size(); ++s)
    {
        const Pose pose(views[s].camera);
        const uint32_t color = s == referenceView ? referenceColor : otherColors[others++ % std::size(otherColors)];

        const Vec3 center = pose.toWorld({ 0, 0, 0 });
        const std::array<Vec3, 4> corners = pictureCorners(views[s], pose, size);
        for (uint32_t c = 0; c < 4; ++c)
        {
            drawSegment(frame, depths, projector, center, corners[c], color);
            drawSegment(frame, depths, projector, corners[c], corners[(c + 1) % 4], color);
        }

        for (uint32_t axis = 0; axis < 3; ++axis)
        {
            Vec3 tip{ 0, 0, 0 };
            tip[axis] = 0.5f * size;
            drawSegment(frame, depths, projector, center, pose.toWorld(tip), axisColors[axis]);
        }
    }
}


/////////////////////////////////////////////////////////////////////////////////////////
// Scene - the views' cloud as the window shows it, and the camera that turns around it
/////////////////////////////////////////////////////////////////////////////////////////

// The window's frame: twice the image's width beside its height, scaled to fit 1600x900.
inline Frame makeFrame(uint32_t width, uint32_t height)
{
    const float scale = std::min(1600.0f / float(2 * width), 900.0f / float(height));
    return Frame(2 * uint32_t(std::lround(float(width) * scale)), uint32_t(std::lround(float(height) * scale)));
}

struct Scene
{
    static constexpr float cameraSize = 0.12f;   // drawCameras()'s size, over sceneDepth

    std::string name;              // the window title's first part
    std::span<const View> views;   // every view of the pass; outlives the scene
    uint32_t referenceView;        // the any-view pass's reference view
    bool sharedWorld;              // any-view: the views share one world; else each is alone

    Frame frame;
    std::vector<float> depths;   // frame's depth buffer
    uint32_t selected = 0;       // the monocular checkpoints' view in the cloud
    bool stale = true;           // frame has to be drawn again

    OrbitCamera camera;
    Cloud cloud;
    bool cloudStale = true;
    float sceneDepth = 1.0f;   // the median depth of startView()'s points

    Scene(std::string name, std::span<const View> views, uint32_t referenceView, bool sharedWorld)
    : name(std::move(name))
    , views(views)
    , referenceView(referenceView)
    , sharedWorld(sharedWorld)
    , frame(makeFrame(views.front().image->width, views.front().image->height))
    {
        measure();
        resetCamera();
    }

    // Draws the frame again if what it shows has changed.
    const Frame& render()
    {
        if (!stale)
            return frame;
        stale = false;

        const std::span<const View> shown = cloudViews();
        if (cloudStale)
        {
            cloud = buildCloud(shown);
            cloudStale = false;
        }
        drawCloud(frame, depths, cloud, camera);
        drawCameras(frame, depths, shown, referenceView, camera, cameraSize * sceneDepth);
        return frame;
    }

    // A monocular checkpoint's next (1) or previous (-1) view; the any-view cloud holds them all.
    void step(int direction)
    {
        const uint32_t count = uint32_t(views.size());
        if (sharedWorld || count == 1)
            return;
        selected = (selected + count + uint32_t(direction)) % count;

        // The cloud is another view's now, with depths of its own.
        cloudStale = true;
        measure();
        resetCamera();
    }

    void resetCamera()
    {
        const auto radians = [](float degrees) { return degrees * std::numbers::pi_v<float> / 180.0f; };

        // startView()'s own camera, turned off its axis and moved back to show the
        // scene's depth and cameras.
        camera = {
            .target = { 0.0f, 0.0f, sceneDepth },
            .distance = sceneDepth,
            .yaw = radians(15.0f),
            .pitch = radians(8.0f),
            .fovY = 2.0f * std::atan(float(views.front().image->height) / (2.0f * startView().camera.fy)),
        };
        camera.zoom(-5.0f);
        stale = true;
    }

    void orbit(float dx, float dy)
    {
        camera.orbit(dx, dy);
        stale = true;
    }

    void pan(float dx, float dy)
    {
        camera.pan(dx, dy, frame.height);
        stale = true;
    }

    void zoom(float steps)
    {
        camera.zoom(steps);
        stale = true;
    }

    std::string title() const
    {
        const da3::Image& image = *views.front().image;
        const std::string shown =
            sharedWorld ? std::format("{} view(s)", views.size())
                        : std::format("view {}/{}", selected + 1, views.size());
        return std::format("{} | {}x{} | {}", name, image.width, image.height, shown);
    }

    void measure()
    {
        const View& view = startView();
        std::vector<float> values;
        values.reserve(view.depth.size());
        for (size_t i = 0; i < view.depth.size(); ++i)
            if (view.hasPoint(i))
                values.push_back(view.depth[i]);
        sceneDepth = values.empty() ? 1.0f : da3::quantile(std::move(values), 0.5f);
    }

    // The views in the cloud. The monocular checkpoints' views share no world, so one.
    std::span<const View> cloudViews() const { return sharedWorld ? views : views.subspan(selected, 1); }

    // The view the cloud's camera starts from: the reference view, or a monocular
    // checkpoint's one view.
    const View& startView() const { return cloudViews()[referenceView]; }
};

}   // namespace viewer

#endif   // EXAMPLES_VIEWER_DA3_RENDER_H
