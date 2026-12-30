#include "neural-net.h"
#include "graph-controller.h"
#include "node-profiler.h"
#include <algorithm>
#include <stdexcept>
#include <queue>
#include <optional>
#include <unordered_set>
#include <unordered_map>


namespace vai {

// Process-wide device used when a net does not provide its own.
static eva::Device gVaiDevice;

eva::DescriptorPool gVaiDestSetPool;


void initVAIEngine(eva::Device device)
{
    static bool initialized = false;
    if (initialized)
        return;
    initialized = true;

    gVaiDevice = device ? device : eva::Runtime::get().device({.enableComputeQueues = true});

    gVaiDestSetPool = gVaiDevice.createDescriptorPool({
        .maxTypes = {
            eva::DESCRIPTOR_TYPE::STORAGE_BUFFER <= 10000,
            eva::DESCRIPTOR_TYPE::UNIFORM_BUFFER <= 1000
        },
        .maxSets = 5000
    });
}


eva::Device getVaiDevice()
{
    if (!gVaiDevice) 
        initVAIEngine();
    return gVaiDevice;
}


// TensorUploader
TensorUploader::TensorUploader(eva::Device& device)
: TensorUploader(device, Config{})
{}

TensorUploader::TensorUploader(eva::Device& device, Config config)
: device_(device)
, config_(config)
{
    chunkSizeBytes_ = detail::alignUp(config.chunkSizeMiB * detail::kMiBToBytes, config.alignment);

    uploadBuffer_ = device_.createBuffer({
        .size = chunkSizeBytes_,
        .usage = eva::BUFFER_USAGE::TRANSFER_SRC,
        .reqMemProps = eva::MEMORY_PROPERTY::HOST_VISIBLE | eva::MEMORY_PROPERTY::HOST_COHERENT
    });

    uploadCmds_ = device_.newCommandBuffer(
        eva::queue_compute,
        eva::COMMAND_POOL_CREATE::RESET_COMMAND_BUFFER);

    // Keep the staging buffer mapped for the uploader lifetime.
    mappedPtr_ = uploadBuffer_.map();
    if (!mappedPtr_) {
        uploadBuffer_.destroy();
        throw std::runtime_error("TensorUploader: Failed to map upload buffer");
    }
}

TensorUploader::~TensorUploader() noexcept
{
    try {
        flush();
    } catch (...) {
        // Destruction must not propagate upload errors.
    }
    uploadBuffer_.destroy();
}

void TensorUploader::upload(const void* hostData, size_t byteSize, vai::PooledBuffer& dstBuffer)
{
    const uint8_t* srcPtr = static_cast<const uint8_t*>(hostData);
    size_t remaining = byteSize;
    size_t dstOffset = 0;

    while (remaining > 0)
    {
        size_t available = chunkSizeBytes_ - currentOffset_;

        // Flush when the remaining space cannot satisfy the next aligned copy.
        if (available < config_.alignment)
        {
            flushAndReset();
            available = chunkSizeBytes_;
        }

        // chunkSizeBytes_ is aligned, so aligning copySize cannot cross the buffer end.
        size_t copySize = std::min(remaining, available);

        VAI_ASSERT(copySize > 0);
        VAI_ASSERT(currentOffset_ + copySize <= chunkSizeBytes_);

        std::memcpy(mappedPtr_ + currentOffset_, srcPtr, copySize);

        if (!hasPendingCopies_)
            uploadCmds_.begin(eva::COMMAND_BUFFER_USAGE::ONE_TIME_SUBMIT)
                .barrier(eva::PIPELINE_STAGE::COMPUTE_SHADER / eva::PIPELINE_STAGE::TRANSFER);

        uploadCmds_.copyBuffer(
            uploadBuffer_(currentOffset_, copySize),
            dstBuffer.buffer(dstOffset, copySize));

        currentOffset_ += detail::alignUp(copySize, config_.alignment);
        srcPtr += copySize;
        dstOffset += copySize;
        remaining -= copySize;
        hasPendingCopies_ = true;
    }
}

void TensorUploader::flush()
{
    if (hasPendingCopies_) 
    {
        uploadCmds_.end().submit().wait();
        currentOffset_ = 0;
        hasPendingCopies_ = false;
    }
}

void TensorUploader::flushAndReset()
{
    flush();
    currentOffset_ = 0;
}


// NeuralNet
// The GPU may still be reading buffers this net owns, so the last submit has to
// land before any of them is released.
NeuralNet::~NeuralNet()
{
    if (syncedCount_ != submitCount_)
        timeline_.wait(submitCount_);
}

NeuralNet::NeuralNet(const NeuralNetConfig& config)
: device_(config.device ? config.device : getVaiDevice())
, config_(config)
{
    NeuralNet::currentNet_ = this;

    controller_ = std::make_unique<GraphController>();
    profiler_ = std::make_unique<NodeProfiler>(device_);

    if (config.bufferPool)
        bufferPool_ = config.bufferPool;
    else
        bufferPool_ = std::make_shared<vai::BufferPool>(
            vai::BufferPoolConfig{device_, config.bufferPoolLogLevel});

    if (config.pipelinePool)
        pipelinePool_ = config.pipelinePool;
    else
        pipelinePool_ = std::make_shared<vai::PipelinePool>(device_);

    graphCmds_ = device_.newCommandBuffer(
        eva::queue_compute,
        eva::COMMAND_POOL_CREATE::RESET_COMMAND_BUFFER);
    
    prepareCmds_ = device_.newCommandBuffer(
        eva::queue_compute, 
        eva::COMMAND_POOL_CREATE::RESET_COMMAND_BUFFER);

    for (auto& inputCmd : inputCmds_)
        inputCmd = device_.newCommandBuffer(
            eva::queue_compute,
            eva::COMMAND_POOL_CREATE::RESET_COMMAND_BUFFER);

    timeline_ = device_.createTimelineSemaphore();

    VAI_ASSERT(config_.wDefaultDtype != Dtype::None && !isQuantized(config_.wDefaultDtype));
    VAI_ASSERT(config_.oDefaultDtype != Dtype::None && !isQuantized(config_.oDefaultDtype));
}

const std::string& NeuralNet::profileTagOf(const Node* node) const
{
    return profiler_->tagOf(node);
}

void NeuralNet::resetProfileTags(std::map<const Node*, std::string> tags)
{
    if (profiler_->resetTags(std::move(tags)))
        invalidateCommandBuffer();
}

void NeuralNet::disableProfile()
{
    if (profiler_->resetTags())
        invalidateCommandBuffer();
}

void NeuralNet::sync()
{
    if (syncedCount_ == submitCount_)
        return;

    // NOTE: a device lost during a submit may still signal the timeline
    // successfully. In that case the loss crashes the runtime at the next submit.
    timeline_.wait(submitCount_);
    syncedCount_ = submitCount_;

    profiler_->collect();   // the timestamps are valid only now
}

// Leaves each InputNode holding what this call gives it, on the device, or nothing.
void NeuralNet::prepareInputs(const TensorDict& inputs)
{
    // The GPU may still be reading a buffer let go here: an upload into it waits by its barrier,
    // and a recording that takes it waits by sync().
    for (auto& [name, node] : inputs_)
        node["in0"] = Tensor();
    for (const auto& [name, tensor] : inputs)
    {
        VAI_ASSERT(tensor.validShape());
        inputs_.at(name)["in0"] = tensor;
    }

    const uint64_t gen = submitCount_ + 1;

    const uint64_t completed = timeline_.value();
    std::erase_if(pendingStaging_, [completed](const auto& e) { return e.first <= completed; });

    eva::CommandBuffer inputCmd = inputCmds_[gen % detail::kInputUploadRing];
    std::vector<PooledBuffer> staging;

    for (auto& [name, node] : inputs_)
    {
        Tensor& in = node["in0"];
        if (!in.validShape())
            continue;

        const bool bound = in.gpuBufferBound();
        const bool data  = in.hasHostData() && !in.hostUploaded() && !in.lastSubmission().second;

        VAI_ASSERT((bound || data) && "graph input has neither host data nor a device buffer");

        if (!data)
            continue;

        const size_t bytes = in.numBytes();

        if (!bound)
            in.bindBuffer(bufferPool_->requestBuffer(
                eva::BUFFER_USAGE::STORAGE_BUFFER
                    | eva::BUFFER_USAGE::TRANSFER_SRC
                    | eva::BUFFER_USAGE::TRANSFER_DST,
                eva::MEMORY_PROPERTY::DEVICE_LOCAL,
                bytes, nextPow2(bytes)));

        if (staging.empty())
        {
            if (gen > detail::kInputUploadRing)
                timeline_.wait(gen - detail::kInputUploadRing);
            inputCmd.begin(eva::COMMAND_BUFFER_USAGE::ONE_TIME_SUBMIT);
        }

        PooledBuffer src = bufferPool_->requestBuffer(
            eva::BUFFER_USAGE::TRANSFER_SRC,
            eva::MEMORY_PROPERTY::HOST_VISIBLE | eva::MEMORY_PROPERTY::HOST_COHERENT,
            bytes, nextPow2(bytes));

        std::memcpy(src.buffer.map(), in.hostData(), bytes);
        inputCmd
            .barrier(eva::PIPELINE_STAGE::COMPUTE_SHADER / eva::PIPELINE_STAGE::TRANSFER)
            // .barrier(eva::SYNC_SCOPE::COMPUTE_READ / in.buffer() / eva::SYNC_SCOPE::TRANSFER_DST)
            .copyBuffer(src.buffer, in.buffer().buffer, 0, in.byteOffset(), bytes)
            .barrier(eva::SYNC_SCOPE::TRANSFER_DST / in.buffer() / eva::SYNC_SCOPE::COMPUTE_READ);
        staging.push_back(std::move(src));

        // The host copy stays readable; only a setter makes it new again.
        in.markHostUploaded();
    }

    if (!staging.empty())
    {
        inputCmd.end().submit();
        pendingStaging_.emplace(gen, std::move(staging));
    }

    for (auto& [name, node] : inputs_)
    {
        const Tensor& in = node["in0"];
        const eva::Buffer buffer = in.validShape() ? in.buffer().buffer : eva::Buffer();
        if (node.recordedShape_ != in.shape() || node.recordedInputBuffer_ != buffer ||
            node.recordedInputBaseOffset_ != in.baseOffset())
        {
            node.recordedShape_ = in.shape();
            node.recordedInputBuffer_ = buffer;
            node.recordedInputBaseOffset_ = in.baseOffset();
            needToRerecordCommands_ = true;
        }
    }
}

// Re-records if the call asks for other outputs, or other tensors for them, than the last one.
void NeuralNet::prepareOutputs(const TensorRefDict& outputs)
{
    std::vector<OutputNode*> requested;
    for (auto& [name, dst] : outputs)
    {
        VAI_ASSERT(dst);
        requested.push_back(&outputs_.at(name));
        const Tensor& cached = requested.back()->cachedOutput_;
        if (dst->data_ != cached.data_ || dst->baseOffset() != cached.baseOffset())
            needToRerecordCommands_ = true;
    }

    if (requested != requestedOutputs_)
    {
        requestedOutputs_ = std::move(requested);
        needToRerecordCommands_ = true;
    }

    if (needToRerecordCommands_)
        for (auto& [name, node] : outputs_)
            node.cachedOutput_ = Tensor();
}

void NeuralNet::sortNodes()
{
    std::unordered_map<Node*, std::vector<Node*>> outNodes;
    std::unordered_map<Node*, std::vector<Node*>> inNodes;
    std::unordered_map<Node*, uint32_t> inDegree;
    std::unordered_set<Node*> visited;

    auto dfs = [&](auto& self, Node& node) -> void
    {
        if (!visited.insert(&node).second)
            return;

        for (auto& [name, slot] : node.slots_)
        {
            VAI_ASSERT(
                (!slot.wire_->from || !slot.wire_->tensor.validShape()) && "a connected slot was given a tensor");
            for (NodeSlot* connected : slot.toSlots())
            {
                Node& nextNode = connected->parent_;
                outNodes[&node].push_back(&nextNode);
                inNodes[&nextNode].push_back(&node);
                inDegree[&nextNode]++;
                self(self, nextNode);
            }
        }
    };

    for (auto& [name, inputNode] : inputs_)
    {
        inDegree[&inputNode] = 0; // Explicitly seed graph roots.
        inNodes[&inputNode] = {}; 
        dfs(dfs, inputNode);
    }

    sortedNodes_.clear();

    // Topologically order the reachable graph with Kahn's algorithm.
    std::queue<Node*> q;

    for (const auto& [node, deg] : inDegree)
    {
        if (deg == 0)
            q.push(node);
    }

    while (!q.empty())
    {
        Node* curr = q.front(); q.pop();
        sortedNodes_.push_back(curr);

        for (Node* next : outNodes[curr])
        {
            if (--inDegree[next] == 0)
                q.push(next);
        }
    }

    if (sortedNodes_.size() != visited.size())
        throw std::runtime_error("Cycle detected in graph!");

    std::vector<const Node*> totalInputs;
    totalInputs.reserve(inputs_.size());
    for (auto& [name, inputNode] : inputs_)
        totalInputs.push_back(&inputNode);

    controller_->build(sortedNodes_, totalInputs);
}

void NeuralNet::uploadModelParams()
{
    // Built on the first tensor that needs it: a graph whose weights are already
    // up must not allocate a chunkSizeMiB staging buffer for nothing.
    std::optional<TensorUploader> uploader;

    for (Node* node : sortedNodes_)
    {
        for (auto& [name, slot] : node->slots_)
        {
            // Only values set from outside (the loader's, a setter's) have a shape and no buffer
            // here: a recording empties what it fills, and prepareInputs has bound the net inputs.
            // A slot the weight loader left empty (e.g. Linear's "bias") stays off.
            Tensor& tensor = slot.getValueRef();
            if (tensor.gpuBufferBound() || !tensor.validShape())
                continue;

            // The whole host data, not this handle's part: a view of it may sit in the
            // slot, and a longer view of the same data must fit the buffer later.
            const size_t byteSize = std::max(tensor.numBytes(), tensor.data_->hostData_.size());

            vai::PooledBuffer pooledBuffer = bufferPool_->requestBuffer(
                eva::BUFFER_USAGE::STORAGE_BUFFER
                | eva::BUFFER_USAGE::TRANSFER_DST,
                eva::MEMORY_PROPERTY::DEVICE_LOCAL,
                byteSize,
                byteSize
            );

            if (tensor.hasHostData())
            {
                // clang-format off
                if (!uploader)
                    uploader.emplace(device_, TensorUploader::Config{
                        .chunkSizeMiB = config_.uploadChunkSizeMiB,
                        .alignment = detail::kBufferCopyAlignment
                    });
                // clang-format on

                uploader->upload(tensor.hostData(), tensor.data_->hostData_.size(), pooledBuffer);

                tensor.clearHostData();
            }

            tensor.bindBuffer(std::move(pooledBuffer));
        }
    }
}

// For prepare(): what is recorded here runs once, ahead of the recording being made.
eva::CommandBuffer NeuralNet::prepareCmds() const
{
    if (!prepareCmdsOpen_)
        prepareCmds_.begin(eva::COMMAND_BUFFER_USAGE::ONE_TIME_SUBMIT);
    prepareCmdsOpen_ = true;
    return prepareCmds_;
}

void NeuralNet::submitPrepareCmds()
{
    if (!prepareCmdsOpen_)
        return;
    prepareCmdsOpen_ = false;
    device_.queue(eva::queue_compute) << prepareCmds_.end();
}

void NeuralNet::recordCommands(const TensorRefDict& outputs)
{
    sync();

    controller_->beginRecord();

    // Every shape before any buffer: a node further on may hand a result on to a net output.
    for (size_t nodeIdx = 0; nodeIdx < sortedNodes_.size(); ++nodeIdx)
    {
        Node* node = sortedNodes_[nodeIdx];

        // Later nodes overwrite, so each wire is left with the last node that uses it.
        for (auto& [name, slot] : node->slots_)
            slot.wire_->lastUser = (!slot.wire_->from && slot.wire_->tensor.validShape()) ? nullptr : node;

        // prepare() validates inputs and determines tensors needed by this recording.
        if (controller_->hasNeedsFed(nodeIdx))
            node->prepare();
    }
    
    submitPrepareCmds();   // the GPU starts on this while the CPU records the graph

    // Every wire that shares a net output's result borrows the caller's buffer with it.
    for (auto& [name, dst] : outputs)
    {
        Tensor& result = outputs_.at(name)["in0"];
        if (!result.gpuBufferBound() && dst->gpuBufferBound() && dst->baseOffset() == 0 &&
            dst->dtype() == result.dtype())
            result.data_->buffer_ = PooledBuffer(dst->data_->buffer_.buffer, nullptr);
    }

    graphCmds_.begin(eva::COMMAND_BUFFER_USAGE::SIMULTANEOUS_USE);
    profiler_->beginRecord(graphCmds_);

    for (size_t nodeIdx = 0; nodeIdx < sortedNodes_.size(); ++nodeIdx)
    {
        Node* node = sortedNodes_[nodeIdx];

        if (controller_->hasNeedsFed(nodeIdx))
        {
            for (auto& [name, slot] : node->slots_)
            {
                Tensor& tensor = slot.wire_->tensor;
                if (tensor.validShape() &&
                    (!tensor.gpuBufferBound() ||
                     tensor.byteOffset() + tensor.numBytes() > tensor.buffer().buffer.size()))
                {
                    const size_t byteSize = tensor.numBytes();

                    // TODO: TRANSFER_SRC is only needed for final output tensors, so we should remove for general case.
                    // TRANSFER_DST keeps this allocation in the same buffer-pool cache group as transfer destinations.
                    tensor.bindBuffer(bufferPool_->requestBuffer(
                        eva::BUFFER_USAGE::STORAGE_BUFFER | eva::BUFFER_USAGE::TRANSFER_SRC |
                            eva::BUFFER_USAGE::TRANSFER_DST,
                        eva::MEMORY_PROPERTY::DEVICE_LOCAL,
                        byteSize,
                        byteSize * 2.5f));
                }
            }

            const bool profileTarget = profiler_->isTagged(node);
            if (profileTarget)
                profiler_->beginNode(graphCmds_, node);

            node->run(graphCmds_);

            if (profileTarget)
                profiler_->endNode(graphCmds_);
        }

        // Buffers this node no longer needs go back here.
        for (auto& [name, slot] : node->slots_)
            if (slot.wire_->lastUser == node)
                slot.wire_->tensor = Tensor();
    }

    // The borrowing ends here: a result in a caller's buffer is the caller's tensor.
    for (auto& [name, dst] : outputs)
        for (OutputNode* node : requestedOutputs_)
        {
            Tensor& result = node->cachedOutput_;
            if (result.gpuBufferBound() && dst->gpuBufferBound() && result.buffer().buffer == dst->buffer().buffer)
                result.data_ = dst->data_;
        }

    profiler_->endRecord(graphCmds_);
    graphCmds_.end();
}


void NeuralNet::resetProfileRecords()
{
    // Flush any in-flight forward (e.g. the last warm-up) first, so its timestamps
    // are consumed here instead of leaking into the post-reset accumulation.
    sync();
    profiler_->reset();
}

double NeuralNet::getGpuTimeMs(const std::string& tag)
{
    sync();
    return profiler_->ms(tag);
}

void NeuralNet::printProfile(bool withResetRecords)
{
    sync();  // Include timestamps from the latest in-flight forward.
    profiler_->print(withResetRecords);
}


InputNode::InputNode()
{
    addSlot("in0");
    addSlot("out0");
}

void InputNode::prepare()
{
    (*this)["out0"] = (*this)["in0"];   // Consumers read directly from the input buffer.
}


OutputNode::OutputNode()
{
    addSlot("in0");
    // addSlot("out0");
}

void OutputNode::prepare()
{
    VAI_ASSERT((*this)["in0"].validShape());
    cachedOutput_ = (*this)["in0"];   // in0 is emptied before the recording ends
}


} // namespace vai
