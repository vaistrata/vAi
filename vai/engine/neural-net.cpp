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

    cmdBuffer_ = device_.newCommandBuffer(
        eva::queue_compute,
        eva::COMMAND_POOL_CREATE::RESET_COMMAND_BUFFER);

    // Keep the staging buffer mapped for the uploader lifetime.
    mappedPtr_ = uploadBuffer_.map();
    if (!mappedPtr_) {
        uploadBuffer_.destroy();
        throw std::runtime_error("TensorUploader: Failed to map upload buffer");
    }

    cmdBuffer_.begin(eva::COMMAND_BUFFER_USAGE::ONE_TIME_SUBMIT);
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

        
        cmdBuffer_.copyBuffer(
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
        cmdBuffer_.end().submit().wait();
        cmdBuffer_.begin(eva::COMMAND_BUFFER_USAGE::ONE_TIME_SUBMIT);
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

    cmdBuffer_ = device_.newCommandBuffer(
        eva::queue_compute,
        eva::COMMAND_POOL_CREATE::RESET_COMMAND_BUFFER);

    for (auto& uploadCmd : uploadCmds_)
        uploadCmd = device_.newCommandBuffer(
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

    eva::CommandBuffer uploadCmd = uploadCmds_[gen % detail::kInputUploadRing];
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
            uploadCmd.begin(eva::COMMAND_BUFFER_USAGE::ONE_TIME_SUBMIT);
        }

        PooledBuffer src = bufferPool_->requestBuffer(
            eva::BUFFER_USAGE::TRANSFER_SRC,
            eva::MEMORY_PROPERTY::HOST_VISIBLE | eva::MEMORY_PROPERTY::HOST_COHERENT,
            bytes, nextPow2(bytes));

        std::memcpy(src.buffer.map(), in.hostData(), bytes);
        uploadCmd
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
        uploadCmd.end().submit();
        pendingStaging_.emplace(gen, std::move(staging));
    }

    for (auto& [name, node] : inputs_)
    {
        const Tensor& in = node["in0"];
        const eva::Buffer buffer = in.validShape() ? in.buffer().buffer : eva::Buffer();
        if (node.recordedShape_ != in.shape() ||
            node.recordedInputBuffer_ != buffer ||
            node.recordedInputBaseOffset_ != in.baseOffset())
        {
            node.recordedShape_ = in.shape();
            node.recordedInputBuffer_ = buffer;
            node.recordedInputBaseOffset_ = in.baseOffset();
            needToRerecordCommands_ = true;
        }
    }
}

// Leaves each slot a net output reads holding the caller's buffer, or nothing.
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

    if (!needToRerecordCommands_)
        return;

    for (auto& [name, node] : outputs_)
    {
        node.reached_ = false;
        for (NodeSlot* producer : node.slot("in0").fromSlots())
            producer->value_ = Tensor();
    }

    for (auto& [name, dst] : outputs)
        if (dst->gpuBufferBound())
            for (NodeSlot* producer : outputs_.at(name).slot("in0").fromSlots())
                producer->value_ = *dst;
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
            VAI_ASSERT((slot.toSlots().empty() || !slot.value_.validShape()) && "an output slot was given a tensor");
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

    for (auto& [name, outputNode] : outputs_)
        for (NodeSlot* producer : outputNode.slots_.at("in0").fromSlots())
            producer->parent_.oDtype_.dtype_ = outputNode.oDtype_;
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

                tensor.clearHostData(true);
            }

            tensor.bindBuffer(std::move(pooledBuffer));
        }
    }
}

// Whether a result shaped as want can be written where buf starts.
static bool fitsBuffer(const Tensor& buf, const Tensor& want, size_t alignment)
{
    return buf.gpuBufferBound() && buf.dtype() == want.dtype() &&
           (buf.baseOffset() == 0 || !isQuantized(buf.dtype())) && buf.byteOffset() % alignment == 0 &&
           buf.byteOffset() + want.numBytes() <= buf.buffer().buffer.size();
}

void Node::reserve(const std::string& name, const std::vector<uint32_t>& shape, Dtype dtype)
{
    NodeSlot& slot = slots_.at(name);
    Tensor want(shape, dtype);
    // A net output's slot already holds the caller's buffer.
    if (fitsBuffer(slot.value_, want, device().minStorageBufferOffsetAlignment()))
    {
        want.data_ = slot.value_.data_;
        want.baseOffset_ = slot.value_.baseOffset_;
    }
    slot.value_ = std::move(want);
    slot.transient_ = true;
}

void NeuralNet::recordCommands()
{
    sync();

    controller_->beginRecord();

    cmdBuffer_.begin(eva::COMMAND_BUFFER_USAGE::SIMULTANEOUS_USE);
    profiler_->beginRecord(cmdBuffer_);

    for (size_t nodeIdx = 0; nodeIdx < sortedNodes_.size(); ++nodeIdx)
    {
        Node* node = sortedNodes_[nodeIdx];

        if (controller_->hasNeedsFed(nodeIdx))
        {
            // prepare() validates inputs and determines tensors needed by this recording.
            node->prepare();

            for (auto& [name, slot] : node->slots_)
            {
                // A slot the node put nothing in passes nothing on.
                if (!slot.transient_)
                    continue;

                Tensor& tensor = slot.value_;

                if (tensor.validShape() && !tensor.gpuBufferBound())
                {
                    const size_t byteSize = tensor.numBytes();

                    tensor.bindBuffer(bufferPool_->requestBuffer(
                        eva::BUFFER_USAGE::STORAGE_BUFFER
                        | eva::BUFFER_USAGE::TRANSFER_SRC // TODO: only needed for final output tensors, so we should remove for general case.
                        | eva::BUFFER_USAGE::TRANSFER_DST // Keep this allocation in the same buffer-pool cache group as transfer destinations.
                        ,
                        eva::MEMORY_PROPERTY::DEVICE_LOCAL,
                        byteSize,
                        byteSize * 2.5f
                    ));
                }

                for (NodeSlot* connected : slot.toSlots())
                {
                    connected->value_ = tensor;
                    connected->transient_ = true;
                }
            }

            const bool profileTarget = profiler_->isTagged(node);
            if (profileTarget)
                profiler_->beginNode(cmdBuffer_, node);

            node->run(cmdBuffer_);

            if (profileTarget)
                profiler_->endNode(cmdBuffer_);
        }

        // Buffers this node no longer needs go back here, a caller's that it left unused included.
        for (auto& [name, slot] : node->slots_)
            if (std::exchange(slot.transient_, false) || !slot.toSlots().empty())
                slot.value_ = Tensor();
    }

    profiler_->endRecord(cmdBuffer_);
    cmdBuffer_.end();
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
    forward("out0", (*this)["in0"]);   // Consumers read directly from the input buffer.
}


OutputNode::OutputNode()
{
    addSlot("in0");
    // addSlot("out0");
}

void OutputNode::prepare()
{
    VAI_ASSERT((*this)["in0"].validShape());
}

void OutputNode::run(eva::CommandBuffer)
{
    // Preserve the graph output before slot tensors are cleared after recording.
    cachedOutput_ = std::move((*this)["in0"]);
    reached_ = true;
}


} // namespace vai
