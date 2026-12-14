/*=============================================================================
  Written by   jroot@vaistrata.com
  Task         Depth Anything 3 Base — estimates the depth and the camera of each
               view, profiles the forward.
  Assets       data/images/dog.jpg
                 ships with the repo
=============================================================================*/

#include "net.h"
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


/////////////////////////////////////////////////////////////////////////////////////////
// Tag nodes for profiling — group by kernel shape, so identical-shape ops across
// the encoder or the head collapse to one row per distinct kernel.
/////////////////////////////////////////////////////////////////////////////////////////
void setProfileTags(da3::Net& net)
{
    auto tagLin = [](const char* part, vai::node::Linear& linear) {
        const auto& c = linear.config_;
        linear.setProfileTag(
            std::string(part) + ".Linear.[" + std::to_string(c.inDim) + "x" + std::to_string(c.outDim) + "]");
    };

    // Encoder — DINOv2, one shape for every block. The any-view half adds the QK
    // norm and the RoPE, and its odd blocks attend across the views.
    const auto& modelCfg = net.modelCfg;
    auto& vision = net.visionEncoder;

    vision.patchEmbed.perPatches.setProfileTag("Encoder.Permute");
    tagLin("Encoder", vision.patchEmbed.project);
    vision.classToken.setProfileTag("Encoder.Expand");
    vision.withClass.setProfileTag("Encoder.Concat");
    vision.posEmbed.setProfileTag("Encoder.InterpPosEmbed");
    if (vision.refViewSelect && vision.cameraToken && vision.cameraCopy)
    {
        vision.refViewSelect->setProfileTag("Encoder.RefViewSelect");
        vision.cameraToken->setProfileTag("Encoder.Embedding");
        vision.cameraCopy->setProfileTag("Encoder.IndexCopy");
    }

    for (uint32_t i = 0; i < modelCfg.trf.nBlocks; ++i)
    {
        auto& b = vision.blocks[i];
        b.norm1.setProfileTag("Encoder.LayerNorm");
        tagLin("Encoder", b.mhAttn.projQKV);
        if (b.mhAttn.sliceQ && b.mhAttn.sliceK && b.mhAttn.sliceV)
        {
            b.mhAttn.sliceQ->setProfileTag("Encoder.Slice");
            b.mhAttn.sliceK->setProfileTag("Encoder.Slice");
            b.mhAttn.sliceV->setProfileTag("Encoder.Slice");
        }
        if (b.mhAttn.normQ && b.mhAttn.normK)
        {
            b.mhAttn.normQ->setProfileTag("Encoder.LayerNorm.QK");
            b.mhAttn.normK->setProfileTag("Encoder.LayerNorm.QK");
        }
        if (b.mhAttn.ropeQ && b.mhAttn.ropeK)
        {
            b.mhAttn.ropeQ->setProfileTag("Encoder.Rope2D");
            b.mhAttn.ropeK->setProfileTag("Encoder.Rope2D");
        }
        b.mhAttn.attn.setProfileTag(
            da3::group::isGlobalBlock(modelCfg.anyViewStart, i) ? "Encoder.Attn.global" : "Encoder.Attn.local");
        tagLin("Encoder", b.mhAttn.projOut);
        b.ls1.setProfileTag("Encoder.EleAffine");
        b.norm2.setProfileTag("Encoder.LayerNorm");
        tagLin("Encoder", b.ffn.fc1);
        tagLin("Encoder", b.ffn.fc2);
        b.ls2.setProfileTag("Encoder.EleAffine");
    }
    for (auto& norm : vision.outNorm)
        norm.setProfileTag("Encoder.LayerNorm");
    for (auto& cat : vision.catLocal)
        cat.setProfileTag("Encoder.Concat");
    for (auto& slice : vision.patchTokens)
        slice.setProfileTag("Encoder.Slice");

    // Head — DPT, a conv per kernel, stride and Ci x Co.
    auto tagConv = [](vai::node::Convolution& conv) {
        const auto& c = conv.config_;
        conv.setProfileTag(
            "Head.Conv" + std::to_string(c.kernelSize) + "x" + std::to_string(c.kernelSize) + "s" +
            std::to_string(c.stride) + ".[" + std::to_string(c.inChannels) + "x" + std::to_string(c.outChannels) + "]");
    };
    auto tagUnit = [&](da3::group::ResidualConvUnit& unit) {
        unit.act.setProfileTag("Head.Relu");
        tagConv(unit.conv1);
        tagConv(unit.conv2);
    };

    auto& head = net.head;
    for (auto& norm : head.tokenNorm)
        norm.setProfileTag("Head.LayerNorm");
    for (auto& planes : head.toPlanes)
        planes.setProfileTag("Head.Permute");
    for (auto& project : head.project)
        tagConv(project);
    for (auto& add : head.positionAdd)
        if (add)
            add->setProfileTag("Head.UvPosEmbed");
    for (auto& up : head.upsample)
    {
        const auto& c = up.config_;
        up.setProfileTag(
            "Head.ConvTranspose" + std::to_string(c.kernelSize) + "x" + std::to_string(c.kernelSize) + ".[" +
            std::to_string(c.inChannels) + "x" + std::to_string(c.outChannels) + "]");
    }
    tagConv(head.reduce);
    for (auto& conv : head.layerRn)
        tagConv(conv);
    for (auto& fusion : head.refine)
    {
        if (fusion.skipUnit && fusion.merge)
        {
            tagUnit(*fusion.skipUnit);
            fusion.merge->setProfileTag("Head.Add");
        }
        tagUnit(fusion.unit);
        fusion.resize.setProfileTag("Head.BilinearResize");
        tagConv(fusion.outConv);
    }
    tagConv(head.outputConv1);
    head.toImage.setProfileTag("Head.BilinearResize");
    if (head.positionShift)
        head.positionShift->setProfileTag("Head.UvPosEmbed");
    tagConv(head.depthConv1);
    tagConv(head.depthConv2);
    head.depth.setProfileTag("Head.Exp");
    if (head.confidence)
        head.confidence->setProfileTag("Head.Exp");
    if (head.skyConv1 && head.sky)
    {
        tagConv(*head.skyConv1);
        tagConv(*head.sky);
    }

    // Camera decoder — an MLP on the camera token (the any-view checkpoints).
    if (net.cameraDecoder)
    {
        auto& camera = *net.cameraDecoder;
        tagLin("Camera", camera.fc1);
        tagLin("Camera", camera.fc2);
        tagLin("Camera", camera.translation);
        tagLin("Camera", camera.rotation);
        tagLin("Camera", camera.fov);
        camera.pose.setProfileTag("Camera.Concat");
    }
}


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
    setProfileTags(net);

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
    Tensor inImages = Tensor({ S, C, H, W }).setFloats(std::move(pixels));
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
    if (modelCfg.anyViewStart)
    {
        const uint32_t* roles = refView.getData<uint32_t>();
        printf("reference view %u\n", uint32_t(std::find(roles, roles + S, 0u) - roles));
    }

    // Metric-Large: the sky at the far end of the scene, filled over every view together.
    std::vector<float> filled;
    if (modelCfg.metric && sourceFocal > 0.0f)
    {
        filled.assign(depth.getData<float>(), depth.getData<float>() + S * plane);
        da3::fillSky(filled, std::vector<float>(sky.getData<float>(), sky.getData<float>() + S * plane));
    }

    for (uint32_t s = 0; s < S; ++s)
    {
        printf("[view %u] %s\n", s, imagePaths[s]);

        const float* viewDepth = depth.getData<float>() + s * plane;
        printRange("depth", viewDepth, plane);

        if (modelCfg.anyViewStart)
        {
            printRange("confidence", confidence.getData<float>() + s * plane, plane);

            // translation | quaternion xyzw | fov_h, fov_w
            const float* p = pose.getData<float>() + size_t(s) * da3::group::CameraDecoder::poseDim;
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
            const float* viewSky = sky.getData<float>() + s * plane;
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
