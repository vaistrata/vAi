#ifndef VAI_ENGINE_NEURAL_NET_H
#define VAI_ENGINE_NEURAL_NET_H

#include "tensor.h"
#include "pipeline-pool.h"
#include "fixed-string.h"
#include <map>
#include <memory>
#include <ranges>

namespace vai {

namespace detail {

inline constexpr size_t kMiBToBytes = 1024 * 1024;
inline constexpr size_t kDefaultUploadChunkMiB = 256;
inline constexpr size_t kBufferCopyAlignment = 4;

inline constexpr uint64_t kInputUploadRing = 3;

template<typename T>
[[nodiscard]] constexpr T alignUp(T value, T alignment) noexcept {
    static_assert(std::is_unsigned_v<T>, "alignUp requires unsigned type");
    return (value + alignment - 1) & ~(alignment - 1);
}

template<typename T>
[[nodiscard]] constexpr T alignDown(T value, T alignment) noexcept {
    static_assert(std::is_unsigned_v<T>, "alignDown requires unsigned type");
    return value & ~(alignment - 1);
}

}

class TensorUploader
{
public:
    struct Config {
        size_t chunkSizeMiB = detail::kDefaultUploadChunkMiB;
        size_t alignment = detail::kBufferCopyAlignment;
    };

    explicit TensorUploader(eva::Device& device, Config config);
    explicit TensorUploader(eva::Device& device);
    ~TensorUploader() noexcept;

    TensorUploader(const TensorUploader&) = delete;
    TensorUploader& operator=(const TensorUploader&) = delete;
    TensorUploader(TensorUploader&&) = delete;
    TensorUploader& operator=(TensorUploader&&) = delete;

    void upload(const void* hostData, size_t byteSize, vai::PooledBuffer& dstBuffer);

    void flush();

    [[nodiscard]] bool hasPending() const noexcept { return hasPendingCopies_; }

private:
    void flushAndReset();

    eva::Device& device_;
    Config config_;
    size_t chunkSizeBytes_;

    eva::Buffer uploadBuffer_;
    uint8_t* mappedPtr_ = nullptr;
    eva::CommandBuffer cmdBuffer_;

    size_t currentOffset_ = 0;
    bool hasPendingCopies_ = false;
};


class Node;
class NodeSlot;
class NeuralNet;
struct NodeFlow;

using TensorDict = std::map<std::string, Tensor>;

using TensorRefDict = std::map<std::string, Tensor*>;


class NodeSlot
{
    friend class NeuralNet;

    // from's value goes into to. Both end slots hold the edge.
    struct Edge
    {
        NodeSlot& from;
        NodeSlot& to;
    };

    Node& parent_;
    std::vector<std::shared_ptr<const Edge>> edges_;

    Tensor value_;

public:
    explicit NodeSlot(Node* parent)
    : parent_(*parent)
    {
    }

    const Node& parent() const
    {
        return parent_;
    }

    // A partner slot gone first already took the edge out of this list.
    ~NodeSlot()
    {
        for (const auto& e : edges_)
            std::erase(&e->from == this ? e->to.edges_ : e->from.edges_, e);
    }

    Tensor& getValueRef()
    {
        return value_;
    }

    const Tensor& getValueRef() const
    {
        return value_;
    }

    // The slots this one takes its value from.
    auto fromSlots() const
    {
        return edges_ | std::views::filter([this](const auto& e) { return &e->to == this; }) |
               std::views::transform([](const auto& e) { return &e->from; });
    }

    // The slots this one gives its value to.
    auto toSlots() const
    {
        return edges_ | std::views::filter([this](const auto& e) { return &e->from == this; }) |
               std::views::transform([](const auto& e) { return &e->to; });
    }

    static void connect(NodeSlot& a, NodeSlot& b)
    {
        for (NodeSlot* s : a.toSlots())
            if (s == &b) return;
        std::shared_ptr<const Edge> e = std::make_shared<Edge>(Edge{ a, b });
        a.edges_.push_back(e);
        b.edges_.push_back(e);
    }

    static void disconnect(NodeSlot& a, NodeSlot& b)
    {
        auto matches = [&](const auto& e) { return &e->from == &a && &e->to == &b; };
        std::erase_if(a.edges_, matches);
        std::erase_if(b.edges_, matches);
    }
};


// A node's tunable dtype. Anyone reads it; only DtypeTuner and NeuralNet write it.
class DtypeKnob
{
    friend class DtypeTuner;
    friend class NeuralNet;

    vai::Dtype dtype_;

public:
    explicit constexpr DtypeKnob(vai::Dtype dtype)
    : dtype_(dtype)
    {
    }
    DtypeKnob& operator=(const DtypeKnob&) = delete;
    operator vai::Dtype() const { return dtype_; }
};


// Only NeuralNet makes one, only for a net's tuneDtypes<Name>(), and no one can keep a
// copy, so the nodes' dtype knobs are set there and nowhere else.
class DtypeTuner
{
    friend class NeuralNet;

    DtypeTuner() = default;
    DtypeTuner(const DtypeTuner&) = delete;
    DtypeTuner& operator=(const DtypeTuner&) = delete;

public:
    void operator()(DtypeKnob& knob, vai::Dtype dtype) { knob.dtype_ = dtype; }
};


class Node
{
    friend class NeuralNet;
    std::map<std::string, NodeSlot> slots_;

public:
    enum Flag : uint32_t {
        gate = 1u << 0,

        partialInputs = 1u << 1,
    };

protected:
    const NeuralNet* ownedNet_ = nullptr;
    uint32_t flags_ = 0;
    vai::DtypeKnob oDtype_{ vai::Dtype::None };   // None: the net's oDefaultDtype

    void addSlot(const std::string& name) { slots_.try_emplace(name, this); }

public:
    Node();

    eva::Device device() const;
    vai::Dtype wDefaultDtype() const;
    vai::Dtype oDefaultDtype() const;
    PipelinePool& pipelinePool() const;
    BufferPool& bufferPool() const;

    const std::string& getProfileTag() const;

    DtypeKnob& oDtype() { return oDtype_; }

    uint32_t flags() const
    {
        return flags_;
    }

    const std::map<std::string, NodeSlot>& slots() const
    {
        return slots_;
    }

    NodeSlot& slot(const std::string& name)
    {
        return slots_.at(name);
    }

    Tensor& operator[](const std::string& name)
    {
        return slots_.at(name).getValueRef();
    }

    const Tensor& operator[](const std::string& name) const
    {
        return slots_.at(name).getValueRef();
    }

    operator NodeFlow();

    virtual void prepare() = 0;
    virtual void run(eva::CommandBuffer cmdBuff) = 0;
    virtual ~Node() = default;

    const NodeSlot* findSlot(const std::string& slotName) const
    {
        auto it = slots_.find(slotName);
        if (it == slots_.end())
            return nullptr;
        return &it->second;
    }

};


class InputNode : public Node
{
    friend class NeuralNet;
    std::vector<uint32_t> recordedShape_;
    eva::Buffer recordedInputBuffer_;
    uint32_t recordedInputBaseOffset_ = 0;

public:
    InputNode();
    void prepare() override;
    void run(eva::CommandBuffer) override {}
};


class OutputNode : public Node
{
    friend class NeuralNet;
    Tensor cachedOutput_;
    bool reached_ = false;

public:
    OutputNode();
    void prepare() override;
    void run(eva::CommandBuffer) override;
};


void initVAIEngine(eva::Device device=eva::Device{});

eva::Device getVaiDevice();


struct NeuralNetConfig
{
    // Device that owns this net's buffers, pipelines, and command buffer.
    // Uses the process-wide getVaiDevice() when left null.
    eva::Device device = {};

    // Weight-upload chunk size in MiB. Chunking avoids large HOST_VISIBLE allocations
    // that may exceed driver or system limits; full chunks are flushed and reused.
    size_t uploadChunkSizeMiB = detail::kDefaultUploadChunkMiB;

    std::shared_ptr<vai::BufferPool> bufferPool = nullptr;
    uint32_t bufferPoolLogLevel = 0;  // 0: off, 1: basic, 2: verbose.

    // Shared pipeline cache. When null, the net creates its own pool.
    std::shared_ptr<vai::PipelinePool> pipelinePool = nullptr;

    // Fallback dtype for parameters such as weights.
    // Layers may override it; Dtype::None is not allowed.
    Dtype wDefaultDtype = Dtype::Fp16;

    // Fallback dtype for layer outputs. A layer's input dtype is whatever its
    // producer wrote; Dtype::None is not allowed.
    Dtype oDefaultDtype = Dtype::Fp16;
};


// Only NeuralNet makes one, and only for a net's defineProfileTags<Name>(), so
// those are the one place a net's nodes get their profile tags.
class ProfileTagger
{
    friend class NeuralNet;

    std::map<const Node*, std::string> tags_;

    ProfileTagger() = default;
    ProfileTagger(const ProfileTagger&) = delete;
    ProfileTagger& operator=(const ProfileTagger&) = delete;

public:
    // Nodes sharing a tag add up into one row, and a `.` in the tag nests the rows.
    void operator()(const Node& node, const std::string& tag)
    {
        VAI_ASSERT(!tag.empty());
        tags_[&node] = tag;
    }
};


class NeuralNet
{
    friend class Node;
    friend class InputNode;
    friend class OutputNode;

    thread_local inline static NeuralNet* currentNet_ = nullptr;
    eva::Device device_;
    eva::CommandBuffer cmdBuffer_;

    std::array<eva::CommandBuffer, detail::kInputUploadRing> uploadCmds_;
    std::map<uint64_t, std::vector<PooledBuffer>> pendingStaging_;

    NeuralNetConfig config_;
    std::vector<Node*> sortedNodes_;

    std::map<std::string, InputNode> inputs_;
    std::map<std::string, OutputNode> outputs_;

    std::vector<InputNode*> activeInputs_;

    bool needToRebuildGraph_ = true;
    bool needToUploadParams_ = true;
    mutable bool needToRerecordCommands_ = true;

    std::unique_ptr<class GraphController> controller_;

    eva::TimelineSemaphore timeline_;
    uint64_t submitCount_ = 0;
    uint64_t syncedCount_ = 0;

    std::shared_ptr<vai::BufferPool> bufferPool_;
    std::shared_ptr<vai::PipelinePool> pipelinePool_;

    std::unique_ptr<class NodeProfiler> profiler_;

    void resetProfileTags(std::map<const Node*, std::string> tags);

    void (*selectedDtypes_)(NeuralNet&, DtypeTuner&) = nullptr;

public:
    static NeuralNet* current() { return currentNet_; }

    NeuralNet(const NeuralNetConfig& config = {});

    ~NeuralNet();

    void sync();

    const NeuralNetConfig& config() const { return config_; }

    eva::Device device() const { return device_; }

    PipelinePool& pipelinePool() const { return *pipelinePool_; }

    BufferPool& bufferPool() const { return *bufferPool_; }

    InputNode& input(const std::string& name)
    {
        return inputs_.try_emplace(name).first->second;
    }

    // The node feeding this output writes at dtype, for its other readers too.
    OutputNode& output(const std::string& name, vai::Dtype dtype = vai::Dtype::Fp32)
    {
        OutputNode& node = outputs_.try_emplace(name).first->second;
        node.oDtype_.dtype_ = dtype;
        return node;
    }

    void invalidateCommandBuffer() const
    {
        needToRerecordCommands_ = true;
    }

    const std::string& profileTagOf(const Node* node) const;

    void sortNodes();

    void prepareInputs();

    void recordCommands(const TensorRefDict& outputs);

    void uploadModelParams();

    // Tags the nodes as the net's defineProfileTags<Name>() says. Tagging any node
    // is what turns profiling on.
    template <FixedString Name = "profile0", typename Self>
    void enableProfile(this Self& self)
    {
        ProfileTagger tagger;
        self.template defineProfileTags<Name>(tagger);

        NeuralNet& net = self;
        net.resetProfileTags(std::move(tagger.tags_));
    }
    void disableProfile();

    // Picks the net's tuneDtypes<Name>(), which runs on the first forward before the weights upload.
    template <FixedString Name = "base", typename Self>
    void selectDtypes(this Self& self)
    {
        NeuralNet& net = self;
        VAI_ASSERT(net.needToUploadParams_);   // only before the first forward
        net.selectedDtypes_ = [](NeuralNet& n, DtypeTuner& tune) {
            static_cast<Self&>(n).template tuneDtypes<Name>(tune);
        };
    }

    void resetProfileRecords();
    void printProfile(bool withResetRecords = true);
    double getGpuTimeMs(const std::string& tag);

    void operator()(TensorDict inputs, TensorRefDict outputs, bool syncPrev = true)
    {
        VAI_ASSERT(!inputs.empty());

        std::vector<InputNode*> active;
        active.reserve(inputs.size());
        for (const auto& [name, tensor] : inputs)
        {
            auto found = inputs_.find(name);
            VAI_ASSERT(found != inputs_.end());
            found->second["in0"] = tensor;
            active.push_back(&found->second);
        }

        if (active != activeInputs_)
        {
            activeInputs_ = std::move(active);
            needToRerecordCommands_ = true;
        }

        if (syncPrev)
            sync();

        prepareInputs();

        for (InputNode* node : activeInputs_)
        {
            Tensor& in = (*node)["in0"];
            if (node->recordedShape_ != in.shape() ||
                node->recordedInputBuffer_ != in.buffer().buffer ||
                node->recordedInputBaseOffset_ != in.baseOffset())
                needToRerecordCommands_ = true;
        }

        for (auto& [name, dst] : outputs)
        {
            VAI_ASSERT(dst);
            const Tensor& cached = outputs_.at(name).cachedOutput_;
            if (dst->data_ != cached.data_ || dst->baseOffset() != cached.baseOffset())
                needToRerecordCommands_ = true;
        }

        if (needToRebuildGraph_)
        {
            sortNodes();
            needToRebuildGraph_ = false;
            needToUploadParams_ = true;
        }

        if (needToUploadParams_)
        {
            if (selectedDtypes_)
            {
                DtypeTuner tuner;
                selectedDtypes_(*this, tuner);
            }
            uploadModelParams();
            needToUploadParams_ = false;
            needToRerecordCommands_ = true;
        }

        if (needToRerecordCommands_)
        {
            recordCommands(outputs);
            needToRerecordCommands_ = false;
        }

        device_.queue() << cmdBuffer_ / timeline_(++submitCount_);

        for (auto& [name, node] : outputs_)
            if (node.reached_)
                node.cachedOutput_.data_->lastSubmission_ = {this, submitCount_};

        for (auto& [name, dst] : outputs)
        {
            OutputNode& node = outputs_.at(name);
            *dst = node.reached_ ? node.cachedOutput_ : Tensor{};
        }
    }
};

inline Node::Node() : ownedNet_(NeuralNet::current()) {}

inline eva::Device Node::device() const { return ownedNet_->device_; }
inline vai::Dtype Node::wDefaultDtype() const { return ownedNet_->config().wDefaultDtype; }
inline vai::Dtype Node::oDefaultDtype() const { return ownedNet_->config().oDefaultDtype; }
inline PipelinePool& Node::pipelinePool() const { return ownedNet_->pipelinePool(); }
inline BufferPool& Node::bufferPool() const
{
    return ownedNet_->bufferPool();
}

inline const std::string& Node::getProfileTag() const { return ownedNet_->profileTagOf(this); }


}

#endif   // VAI_ENGINE_NEURAL_NET_H
