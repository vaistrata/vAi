#ifndef BENCHMARKS_COMMON_VULKAN_TIMER_H
#define BENCHMARKS_COMMON_VULKAN_TIMER_H

#include "bench-utils.h"
#include "vai/engine/neural-net.h"
#include <stdexcept>

namespace bench {

class VulkanTimer
{
    eva::QueryPool queries_;
    std::vector<eva::CommandBuffer> marks_;
    bool warmed_ = false;

public:
    explicit VulkanTimer(eva::Device device)
    : queries_(device.createTimestampQueryPool(3))
    , marks_(device.newCommandBuffers(3, eva::queue_compute))
    {
        for (uint32_t i = 0; i < marks_.size(); ++i)
        {
            auto mark = marks_[i];
            mark.begin();
            if (i == 0)
                mark.resetQueryPool(queries_, 0, 3);
            mark.writeTimestamp(eva::PIPELINE_STAGE::ALL_COMMANDS, queries_, i).end();
        }
    }

    template <class Net, class... Inputs>
    void predict(Net& net, vai::Tensor& action, const float* noise, const Inputs&... inputs)
    {
        action.setData(noise);
        if (!warmed_)
        {
            net.predict(inputs..., &action);
            action.downloadToHost();
            warmed_ = true;
            return;
        }

        net.decodeNet.prepareInputs();
        if (!action.hostUploaded() || !(inputs.hostUploaded() && ...))
            throw std::runtime_error("VLA input upload incomplete before GPU timing");

        auto queue = net.prefillNet.device().queue();
        queue << marks_[0];
        net.prefill(inputs...);
        queue << marks_[1];
        net.decode(&action);
        queue << marks_[2];
        action.downloadToHost();
    }

    VLAStageTimes elapsed()
    {
        const auto ticks = queries_.getResults(0, 3);
        const double ms = queries_.timestampPeriod() / 1e6;
        return { (ticks[1] - ticks[0]) * ms, (ticks[2] - ticks[1]) * ms };
    }
};

}   // namespace bench

#endif   // BENCHMARKS_COMMON_VULKAN_TIMER_H
