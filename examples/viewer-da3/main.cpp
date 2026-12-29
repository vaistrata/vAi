/*=============================================================================
  Written by   jroot@vaistrata.com
  Task         Depth Anything 3 — shows every view's points as one cloud with
               the cameras the net estimated, to turn around in a window.
               Usage: viewer-da3 [small|base|mono-large|metric-large] [image | folder ...]
  Assets       data/images/dog.jpg (when no image is given)
                 ships with the repo
=============================================================================*/

#include "models/experimental/da3/net.h"
#include "models/experimental/da3/bytedance-weights.h"
#include "models/experimental/da3/processing.h"
#include "gui.h"
#include "render.h"
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <filesystem>
#include <format>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace vai;
namespace da3 = model::experimental::da3;


// The net takes more, but the cloud is drawn on the CPU and slows down with every image.
constexpr size_t maxImages = 5;

struct Options
{
    da3::ModelConfig modelCfg = da3::ModelConfig::base();
    std::vector<std::string> imagePaths;
};

// A variant names a folder under data/ckpts/da3/bytedance/ and picks its config with it.
constexpr da3::ModelConfig variants[] = {
    da3::ModelConfig::small(),
    da3::ModelConfig::base(),
    da3::ModelConfig::monoLarge(),
    da3::ModelConfig::metricLarge(),
};

// The model of this name, if there is one.
std::optional<da3::ModelConfig> variantNamed(const std::string& name)
{
    for (const da3::ModelConfig& variant : variants)
        if (name == variant.variant)
            return variant;
    return std::nullopt;
}

// The image files of the inputs: a file as it is, a folder as its images in name order.
std::vector<std::string> collectImages(const std::vector<std::string>& inputs)
{
    std::vector<std::string> paths;
    for (const std::string& input : inputs)
    {
        if (!std::filesystem::is_directory(input))
        {
            paths.push_back(input);
            continue;
        }

        std::vector<std::string> inFolder;
        for (const auto& entry : std::filesystem::directory_iterator(input))
        {
            std::string extension = entry.path().extension().string();
            std::transform(extension.begin(), extension.end(), extension.begin(), [](unsigned char c) {
                return char(std::tolower(c));
            });
            if (entry.is_regular_file() &&
                (extension == ".jpg" || extension == ".jpeg" || extension == ".png" || extension == ".bmp"))
                inFolder.push_back(entry.path().string());
        }
        std::sort(inFolder.begin(), inFolder.end());
        paths.insert(paths.end(), inFolder.begin(), inFolder.end());
    }
    if (paths.empty())
        throw std::runtime_error("no image to show");
    return paths;
}

Options parseOptions(int argc, char** argv)
{
    Options options;
    std::vector<std::string> inputs(argv + 1, argv + argc);

    // A variant comes before the images.
    if (!inputs.empty())
    {
        if (const auto variant = variantNamed(inputs.front()))
        {
            options.modelCfg = *variant;
            inputs.erase(inputs.begin());
        }
    }
    if (inputs.empty())
        inputs.push_back(VAI_DATA_DIR "/images/dog.jpg");
    options.imagePaths = collectImages(inputs);

    if (options.imagePaths.size() > maxImages)
        throw std::runtime_error(std::format("at most {} images, not {}", maxImages, options.imagePaths.size()));
    return options;
}

// The images at their processing size.
std::vector<da3::Image> loadImages(const Options& options)
{
    std::vector<da3::Image> images;
    images.reserve(options.imagePaths.size());
    for (const std::string& path : options.imagePaths)
    {
        images.push_back(da3::resizeForModel(da3::loadImage(path), options.modelCfg.patchSize));
        if (images.back().size() != images.front().size())
            throw std::runtime_error("every image must process to one size; " + path + " does not match the first");
    }
    printf("%zu image(s) at %ux%u\n", images.size(), images.front().width, images.front().height);
    return images;
}


/////////////////////////////////////////////////////////////////////////////////////////
// Session - the views the net estimated, in one pass
/////////////////////////////////////////////////////////////////////////////////////////
struct Session
{
    da3::Net& net;
    std::vector<da3::Image> images;
    std::vector<viewer::View> views;
    uint32_t referenceView = 0;   // the view the net picked; stays 0 for the monocular checkpoints

    Session(da3::Net& net, std::vector<da3::Image> images)
    : net(net)
    , images(std::move(images))
    {
        infer();
    }

    // Every view through the net in one pass, then each view's points and camera.
    void infer()
    {
        const bool anyView = net.modelCfg.anyViewStart.has_value();
        const uint32_t S = uint32_t(images.size());
        const da3::ImageSize size = images.front().size();
        const size_t plane = size_t(size.width) * size.height;

        Tensor inImages({ S, 3, size.height, size.width });
        std::vector<float> pixels;
        pixels.reserve(inImages.numElements());
        for (const da3::Image& image : images)
        {
            const std::vector<float> chw = da3::standardize(image);
            pixels.insert(pixels.end(), chw.begin(), chw.end());
        }
        inImages << std::move(pixels);

        Tensor depth, pose, refView, sky;
        TensorRefDict outputs = { { "depth", &depth } };
        if (anyView)
        {
            outputs["pose"] = &pose;
            outputs["refView"] = &refView;
        }
        else
            outputs["sky"] = &sky;

        net({ { "inImages", inImages } }, outputs);

        const std::vector<float> depths = depth.getData<float>();
        std::vector<float> poses, skies;
        if (anyView)
        {
            poses = pose.getData<float>();
            const std::vector<uint32_t> roles = refView.getData<uint32_t>();
            referenceView = uint32_t(std::find(roles.begin(), roles.begin() + S, 0u) - roles.begin());
        }
        else
            skies = sky.getData<float>();

        views.resize(S);
        for (uint32_t s = 0; s < S; ++s)
        {
            viewer::View& view = views[s];
            view.image = &images[s];
            view.depth.assign(depths.begin() + s * plane, depths.begin() + (s + 1) * plane);

            if (anyView)
            {
                const float* viewPose = poses.data() + size_t(s) * da3::group::CameraDecoder::poseDim;
                view.camera = da3::decodePose(viewPose, size);
            }
            else
            {
                // Without a predicted camera, one with a 60 degree horizontal field of view.
                view.camera = viewer::assumedCamera(size, 0.866f * float(size.width));

                // Sky pixels stay out of the cloud.
                const float* viewSky = skies.data() + s * plane;
                view.sky.resize(plane);
                for (size_t i = 0; i < plane; ++i)
                    view.sky[i] = viewSky[i] >= da3::skyThreshold;
            }
        }
    }
};


int main(int argc, char** argv)
{
    const Options options = parseOptions(argc, argv);

#ifndef EVA_ENABLE_WINDOW
    printf("viewer-da3 needs a window: configure with -DEVA_ENABLE_WINDOW=ON\n");
    return 1;
#else
    // The net and the window share one device, so it has to be able to present.
    eva::Device device = viewer::windowDevice();
    initVAIEngine(device);

    // Load images, whose size the net is built for
    std::vector<da3::Image> images = loadImages(options);
    const da3::ImageSize size = images.front().size();

    // Load model
    printf("Loading Depth Anything 3 %s model...\n", options.modelCfg.variant);
    // clang-format off
    da3::Net net({
        .wDefaultDtype = Dtype::Fp16,
    }, options.modelCfg, {
        .imageHeight = size.height,
        .imageWidth = size.width,
    });
    // clang-format on

    // Load weights
    printf("Loading weights...\n");
    loadWeights<"bytedance">(net);
    printf("Weights loaded successfully\n");

    // Every view in one pass, then their cloud in a window
    Session session(net, std::move(images));
    viewer::Scene scene(
        std::string("Depth Anything 3 ") + options.modelCfg.variant,
        session.views,
        session.referenceView,
        options.modelCfg.anyViewStart.has_value());
    viewer::runWindow(device, scene);

    return 0;
#endif
}
