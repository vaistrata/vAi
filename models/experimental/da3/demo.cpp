/*=============================================================================
  Written by   jroot@vaistrata.com
  Task         Depth Anything 3 Base — estimates the depth and the camera of each
               view, profiles the forward.
  Assets       data/images/dog.jpg
                 ships with the repo
=============================================================================*/

#include "net.h"
#include "profile.h"
#include "bytedance-weights.h"
#include "processing.h"
#include "vai/utils/time-checker.h"
#include <algorithm>
#include <cstdio>
#include <iterator>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

using namespace vai;
namespace da3 = model::experimental::da3;


int main()
{
    // Load model — small(), base(), monoLarge() or metricLarge()
    auto modelCfg = da3::ModelConfig::base();
    printf("Loading Depth Anything 3 %s model...\n", modelCfg.variant);
    // clang-format off
    da3::Net net({
        .wDefaultDtype = Dtype::Fp16,
    }, modelCfg, {
        .imageHeight = 504,
        .imageWidth = 504,
    });
    // clang-format on

    // Configure the per-node GPU execution-time profiler
    net.enableProfile();

    // Load weights
    printf("Loading weights...\n");
    {
        utils::TimeChecker loadTimer("Weights loaded successfully in {}ms");
        loadWeights<"bytedance">(net);
    }

    // The views of one scene, estimated together (a batch to the monocular checkpoints).
    const char* imagePaths[] = {
        VAI_DATA_DIR "/images/dog.jpg",
    };
    const uint32_t S = (uint32_t)std::size(imagePaths);
    const uint32_t C = 3;
    const uint32_t H = net.runtimeCfg.imageHeight;
    const uint32_t W = net.runtimeCfg.imageWidth;
    const size_t plane = size_t(H) * W;

    // Metric-Large: the source images' focal length in pixels, which turns its depth
    // into meters. 0 leaves the depth as the net gives it.
    const float sourceFocal = 0.0f;

    // Preprocess the views the way the original does and stack them into [S, C, H, W]
    std::vector<da3::ImageSize> sourceSizes;
    std::vector<float> pixels;
    pixels.reserve(size_t(S) * C * plane);
    for (uint32_t s = 0; s < S; ++s)
    {
        printf("Loading image %u: %s\n", s, imagePaths[s]);
        const da3::Image source = da3::loadImage(imagePaths[s]);
        sourceSizes.push_back(source.size());
        const da3::Image view = da3::resizeForModel(source, modelCfg.patchSize);
        if (view.size() != da3::ImageSize{ W, H })
            throw std::runtime_error("the view does not process to the net's imageWidth x imageHeight");

        const std::vector<float> chw = da3::standardize(view);
        pixels.insert(pixels.end(), chw.begin(), chw.end());
    }

    // Initialize the input tensor, and an output tensor for each map the checkpoint has
    Tensor inImages = Tensor({ S, C, H, W }) << std::move(pixels);
    Tensor depth, confidence, pose, sky, refView;
    TensorRefDict outputs = { { "depth", &depth } };
    if (modelCfg.anyViewStart)
    {
        outputs["confidence"] = &confidence;
        outputs["pose"] = &pose;
        outputs["refView"] = &refView;   // 0 at the reference view the net picked, 1 at the others
    }
    else
        outputs["sky"] = &sky;

    // Warm-up.
    {
        net({ { "inImages", inImages } }, outputs);
    }

    net.resetProfileRecords();

    // Forward — every view in one pass.
    {
        utils::TimeChecker totalTimer(
            "\n"
            "────────────────────────────────────────\n"
            "▶ Forward {} view(s) at {}x{} in {}ms \n"
            "────────────────────────────────────────",
            S,
            W,
            H);

        net({ { "inImages", inImages } }, outputs);

        net.sync();   // this sync is not necessary, but it is here to measure the forward time.
    }

    net.printProfile();

    // Print each view's maps and camera as the net gives them
    auto printRange = [](const char* name, const float* values, size_t count) {
        const auto [smallest, largest] = std::minmax_element(values, values + count);
        const double mean = std::accumulate(values, values + count, 0.0) / double(count);
        printf("  %-11s %.6f .. %.6f, mean %.6f\n", name, *smallest, *largest, mean);
    };

    printf("\n=== Depth (%u view(s) at %ux%u) ===\n", S, W, H);
    const std::vector<float> depths = depth.getData<float>();
    std::vector<float> confidences, poses, skies;
    if (modelCfg.anyViewStart)
    {
        confidences = confidence.getData<float>();
        poses = pose.getData<float>();
        const std::vector<uint32_t> roles = refView.getData<uint32_t>();
        printf("reference view %u\n", uint32_t(std::find(roles.begin(), roles.begin() + S, 0u) - roles.begin()));
    }
    else
        skies = sky.getData<float>();

    // Metric-Large: the sky at the far end of the scene, filled over every view together.
    std::vector<float> filled;
    if (modelCfg.metric && sourceFocal > 0.0f)
    {
        filled = depths;
        da3::fillSky(filled, skies);
    }

    for (uint32_t s = 0; s < S; ++s)
    {
        printf("[view %u] %s\n", s, imagePaths[s]);

        printRange("depth", depths.data() + s * plane, plane);

        if (modelCfg.anyViewStart)
        {
            printRange("confidence", confidences.data() + s * plane, plane);

            // translation | quaternion xyzw | fov_h, fov_w
            const float* p = poses.data() + size_t(s) * da3::group::CameraDecoder::poseDim;
            printf("  pose       ");
            for (uint32_t i = 0; i < da3::group::CameraDecoder::poseDim; ++i)
                printf("%s % .6f", (i == 3 || i == 7) ? " |" : "", p[i]);
            printf("\n");

            const da3::Camera camera = da3::decodePose(p, { W, H });
            printf("  intrinsics  fx %.2f  fy %.2f  cx %.2f  cy %.2f\n", camera.fx, camera.fy, camera.cx, camera.cy);
            printf("  world-to-camera\n");
            for (uint32_t row = 0; row < 3; ++row)
            {
                const float* m = &camera.worldToCamera[size_t(row) * 4];
                printf("    [% .4f % .4f % .4f | % .4f]\n", m[0], m[1], m[2], m[3]);
            }
        }
        else
        {
            const float* viewSky = skies.data() + s * plane;
            const size_t skyPixels = size_t(std::count_if(viewSky, viewSky + plane, [](float v) {
                return v >= da3::skyThreshold;
            }));
            printf("  sky         %.2f%% of the view\n", 100.0 * double(skyPixels) / double(plane));

            if (modelCfg.metric && sourceFocal > 0.0f)
            {
                // Meters. The focal length follows the image to its processed size.
                std::vector<float> meters(filled.begin() + s * plane, filled.begin() + (s + 1) * plane);
                const float scale =
                    0.5f * (float(W) / float(sourceSizes[s].width) + float(H) / float(sourceSizes[s].height));
                da3::scaleToMeters(meters, sourceFocal * scale);
                const auto [nearest, farthest] = std::minmax_element(meters.begin(), meters.end());
                printf("  meters      %.3f .. %.3f\n", *nearest, *farthest);
            }
        }
    }

    printf("\n--- Depth estimation complete ---\n");

    return 0;
}


/*
  !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
  !! Don't erase the following reference output, it is used to verify the model's correctness.  !!
  !!                                                                                            !!
  !! Reference for the run above: the original's modules in PyTorch, fp32 on the CPU, given     !!
  !! the view as it is preprocessed here. A run with every dtype fp32 on a device whose         !!
  !! kernels compute in fp32 (llvmpipe) agrees to about six digits, and the fp16 run on a       !!
  !! GPU to about three.                                                                        !!
  !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

  [view 0] data/images/dog.jpg, at 504x504
    depth       0.484248 .. 4.814658, mean 1.449982
    confidence  1.000000 .. 2.320148, mean 1.428716
    pose        -0.000029 -0.000110 -0.000058 |  0.000014 -0.000184 -0.000002  1.000255 |  0.835250  0.829278
*/
