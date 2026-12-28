/*=============================================================================
  Written by   phg9296@vaistrata.com
  Task         RT-DETRv2 — detects objects in one image and reports timings.
  Assets       data/ckpts/rtdetrv2/pekingu/small/model.safetensors
                 from  huggingface.co/PekingU/rtdetr_v2_r18vd
               data/images/dog.jpg
                 ships with the repo
=============================================================================*/

#include "net.h"
#include "profile.h"
#include "pekingu-weights.h"
#include "processing.h"
#include "vai/utils/image-processor.h"
#include <cstdio>
#include <string>

namespace rtdetrv2 = model::experimental::rtdetrv2;

int main()
{
    constexpr auto modelCfg = rtdetrv2::ModelConfig::small();
    constexpr vai::Dtype dtype = vai::Dtype::Fp32;
    constexpr float threshold = 0.5f;
    const std::string imagePath = VAI_DATA_DIR "/images/dog.jpg";

    auto device = vai::getVaiDevice();
    rtdetrv2::Net net({ .device = device, .wDefaultDtype = dtype, .oDefaultDtype = dtype }, modelCfg);
    loadWeights<"pekingu">(net);
    net.enableProfile();

    // Pillow's antialias squashes the image to 640x640 in [0, 1].
    vai::utils::ImageProcessor image(imagePath);
    const vai::utils::ImageGeometry geometry = image.geometry();
    std::vector<float> pixels =
        std::move(image).resize(640, vai::utils::Resize::BilinearAntialias).normalize(0.0f, 1.0f).chw();
    vai::Tensor input = vai::Tensor({ 3, 640, 640 }, dtype) << std::move(pixels);

    vai::Tensor logits, boxes;
    for (uint32_t i = 0; i < 5u; ++i)
        net({ { "in0", input } }, { { "pred_logits", &logits }, { "pred_boxes", &boxes } });
    net.resetProfileRecords();

    for (uint32_t i = 0; i < 10u; ++i)
        net({ { "in0", input } }, { { "pred_logits", &logits }, { "pred_boxes", &boxes } });
    net.printProfile();

    auto detections = rtdetrv2::postprocess(
        logits.getData<float>().data(),
        boxes.getData<float>().data(),
        geometry.sourceWidth,
        geometry.sourceHeight,
        threshold);

    std::printf("\n=== Detections (%zu) ===\n", detections.size());
    for (size_t i = 0; i < detections.size(); ++i)
    {
        const auto& detection = detections[i];
        std::printf(
            "[%zu] %s (%.2f%%): [%.1f, %.1f, %.1f, %.1f]\n",
            i,
            rtdetrv2::cocoClasses[detection.label],
            detection.score * 100.0f,
            detection.x1,
            detection.y1,
            detection.x2,
            detection.y2);
    }
    return 0;
}
