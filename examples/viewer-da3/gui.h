#ifndef EXAMPLES_VIEWER_DA3_GUI_H
#define EXAMPLES_VIEWER_DA3_GUI_H

#include "eva-runtime.h"
#include "render.h"
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#ifdef EVA_ENABLE_WINDOW

// GLFW's, which eva does not expose. matchSurfaceToEva() calls it.
extern "C" void glfwInitHint(int hint, int value);

namespace viewer {

/////////////////////////////////////////////////////////////////////////////////////////
// Window - shows a Scene and steers it by the keys and the mouse
/////////////////////////////////////////////////////////////////////////////////////////

// The GLFW codes eva's callbacks pass on. eva does not expose GLFW's header.
namespace glfw {
enum Action { Release = 0 };
enum Button { Left = 0, Right = 1 };
enum Key {
    R = 82,
    Escape = 256,
    ArrowRight = 262,
    ArrowLeft = 263,
};
}   // namespace glfw

// What came in since applyInput() last ran. A global, as the callbacks are plain functions.
struct Input
{
    std::vector<int> keys;   // pressed or repeating, in order
    bool held[2] = {};       // the left and right buttons
    double x = 0.0, y = 0.0;
    float drag[2][2] = {};   // per button, how far (x, y) the cursor moved while it was held
    float wheel = 0.0f;
};
inline Input input;

inline void onKey(int key, int action, int)
{
    if (action != glfw::Release)
        input.keys.push_back(key);
}

inline void onMouseButton(int button, int action, double x, double y)
{
    if (button != glfw::Left && button != glfw::Right)
        return;
    input.held[button] = action != glfw::Release;
    input.x = x;
    input.y = y;
}

inline void onCursor(double x, double y)
{
    for (int button = 0; button < 2; ++button)
        if (input.held[button])
        {
            input.drag[button][0] += float(x - input.x);
            input.drag[button][1] += float(y - input.y);
        }
    input.x = x;
    input.y = y;
}

inline void onScroll(double, double dy)
{
    input.wheel += float(dy);
}

// Applies the input to the scene; false when the viewer should close.
inline bool applyInput(Scene& scene)
{
    bool open = true;
    for (int key : input.keys)
        switch (key)
        {
        case glfw::ArrowLeft:
            scene.step(-1);
            break;
        case glfw::ArrowRight:
            scene.step(1);
            break;
        case glfw::R:
            scene.resetCamera();
            break;
        case glfw::Escape:
            open = false;
            break;
        default:
            break;
        }

    if (input.drag[glfw::Left][0] != 0.0f || input.drag[glfw::Left][1] != 0.0f)
        scene.orbit(input.drag[glfw::Left][0], input.drag[glfw::Left][1]);
    if (input.drag[glfw::Right][0] != 0.0f || input.drag[glfw::Right][1] != 0.0f)
        scene.pan(input.drag[glfw::Right][0], input.drag[glfw::Right][1]);
    if (input.wheel != 0.0f)
        scene.zoom(input.wheel);

    input.keys.clear();
    std::memset(input.drag, 0, sizeof(input.drag));
    input.wheel = 0.0f;
    return open;
}

// On Linux eva enables only Xlib surfaces, while GLFW makes XCB or Wayland ones by
// default, which the device then cannot present to. Hints switch GLFW to Xlib. They
// must come before eva's runtime, which initializes GLFW. The values are from glfw3.h.
inline void matchSurfaceToEva()
{
    #ifdef __linux__
    glfwInitHint(0x00050003 /* GLFW_PLATFORM */, 0x00060004 /* GLFW_PLATFORM_X11 */);
    glfwInitHint(0x00052001 /* GLFW_X11_XCB_VULKAN_SURFACE */, 0 /* GLFW_FALSE */);
    #endif
}

// A device the window can present from. The net shares it: ask before initVAIEngine().
inline eva::Device windowDevice()
{
    matchSurfaceToEva();
    return eva::Runtime::get().device({
        .enableGraphicsQueues = true,
        .enableComputeQueues = true,
        .enableWindow = true,
    });
}

// Shows the scene in a window on device until it closes.
inline void runWindow(eva::Device device, Scene& scene)
{
    const Frame& frame = scene.frame;

    eva::Window window = eva::Runtime::get().createWindow({
        .title = "Depth Anything 3",
        .width = frame.width,
        .height = frame.height,
        .device = device,
        .swapChainImageUsage = eva::IMAGE_USAGE::TRANSFER_DST,
        .swapChainImageFormat = eva::FORMAT::B8G8R8A8_UNORM,   // Frame's pixels
    });
    window.setKeyCallback(onKey);
    window.setMouseButtonCallback(onMouseButton);
    window.setCursorPosCallback(onCursor);
    window.setScrollCallback(onScroll);

    // Each swapchain image is copied from this buffer, which the host writes the frame to.
    const uint64_t frameBytes = uint64_t(frame.pixels.size()) * sizeof(uint32_t);
    eva::Buffer staging = device.createBuffer({
        .size = frameBytes,
        .usage = eva::BUFFER_USAGE::TRANSFER_SRC,
        .reqMemProps = eva::MEMORY_PROPERTY::HOST_VISIBLE | eva::MEMORY_PROPERTY::HOST_COHERENT,
    });
    uint8_t* mapped = staging.map();

    window.recordPrePresentCommands([&](eva::CommandBuffer cmdBuff, eva::Image swapChainImage) {
        cmdBuff.begin()
            .barrier(eva::SYNC_SCOPE::NONE / swapChainImage / eva::SYNC_SCOPE::TRANSFER_DST)
            .copyBufferToImage(staging(), swapChainImage)
            .barrier(eva::SYNC_SCOPE::TRANSFER_DST / swapChainImage / eva::SYNC_SCOPE::PRESENT_SRC)
            .end();
    });

    eva::Queue queue = device.queue(eva::queue_graphics);
    eva::Semaphore imageWritable = device.createSemaphore();
    eva::Fence copied = device.createFence(true);

    printf("Left / Right  view (monocular)      R  reset camera      Esc  quit\n"
           "left drag turns the cloud, right drag slides it, the wheel zooms\n");

    std::string title;
    while (!window.shouldClose())
    {
        const auto frameStart = std::chrono::steady_clock::now();
        window.pollEvents();
        if (!applyInput(scene))
            break;

        // The last copy has to finish before the buffer is written again.
        copied.wait(true);
        std::memcpy(mapped, scene.render().pixels.data(), frameBytes);

        auto [copyToImage, imagePresentable] = window.getNextPresentingContext(imageWritable);
        queue << imageWritable / copyToImage / imagePresentable << copied;
        window.present(queue);

        if (title != scene.title())
        {
            title = scene.title();
            window.setTitle(title.c_str());
        }

        // Keeps an idle loop off a full core when presenting does not wait for the display.
        std::this_thread::sleep_until(frameStart + std::chrono::milliseconds(4));
    }

    queue.waitIdle();
}

}   // namespace viewer

#endif   // EVA_ENABLE_WINDOW

#endif   // EXAMPLES_VIEWER_DA3_GUI_H
