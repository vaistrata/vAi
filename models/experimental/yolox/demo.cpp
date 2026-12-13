/*=============================================================================
  Written by   phg9296@vaistrata.com
  Task         YOLOX — detects objects in a batch of images and reports timings.
  Assets       data/images/dog.jpg
                 from  github.com/Megvii-BaseDetection/YOLOX/tree/main/assets
=============================================================================*/

#include "megvii-weights.h"
#include "net.h"
#include "profile.h"
#include "processing.h"
#include "vai/utils/image-processor.h"
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace vai;
namespace yolox = model::experimental::yolox;

int main(int argc, char** argv)
{
    constexpr yolox::Tier tier = yolox::Tier::LARGE;
    std::vector<std::string> paths(argv + 1, argv + argc);
    if (paths.empty())
        paths.emplace_back(VAI_DATA_DIR "/images/dog.jpg");

    const yolox::ModelConfig cfg = yolox::getConfigCOCO(tier);
    const yolox::RuntimeConfig runtimeCfg{
        .imageSize = 640u,
        .confThreshold = 0.25f,
        .iouThreshold = 0.45f,
    };
    yolox::Net net(
        {
            .wDefaultDtype = Dtype::Fp16,
        },
        cfg,
        runtimeCfg);

    std::printf("Loading YOLOX-%s weights...\n", yolox::tierName(tier));
    loadWeights<"megvii">(net);
    net.enableProfile();

    const uint32_t sz = runtimeCfg.imageSize, batch = static_cast<uint32_t>(paths.size());
    std::vector<float> pixels;
    pixels.reserve(size_t(batch) * 3 * sz * sz);
    std::vector<utils::ImageGeometry> geometry;
    for (const auto& path : paths)
    {
        utils::ImageProcessor image(path);
        image.letterbox(sz, utils::Resize::Bilinear, utils::Align::TopLeft, 114.0f).bgr().chw();
        const std::vector<float>& data = image;
        pixels.insert(pixels.end(), data.begin(), data.end());
        geometry.push_back(image.geometry());
    }
    Tensor input = Tensor({ batch, 3u, sz, sz }).setFloats(std::move(pixels));
    Tensor output;

    for (uint32_t i = 0; i < 5u; ++i)
        net({ { "in0", input } }, { { "out0", &output } });
    net.resetProfileRecords();

    for (uint32_t i = 0; i < 10u; ++i)
        net({ { "in0", input } }, { { "out0", &output } });
    net.printProfile();
    std::vector<float> raw(output.numElements());
    std::memcpy(raw.data(), output.getData(), raw.size() * sizeof(float));
    const auto detections =
        yolox::postprocessBatch(raw, geometry, runtimeCfg.confThreshold, runtimeCfg.iouThreshold, cfg.numClasses);
    for (uint32_t b = 0; b < batch; ++b)
    {
        std::printf("\n%s (%zu detections)\n", paths[b].c_str(), detections[b].size());
        for (const auto& d : detections[b])
            std::printf(
                "%s (%.2f%%): [%.1f, %.1f, %.1f, %.1f]\n",
                d.className.c_str(),
                d.confidence * 100.0f,
                d.x1,
                d.y1,
                d.x2,
                d.y2);
    }
    return 0;
}
