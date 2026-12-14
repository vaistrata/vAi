#include "gemm.h"

#include "eva-runtime.h"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <map>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace gemm::vai {

namespace {

// vai::Dtype's encoding, which the shaders' DTYPE spec constants follow.
constexpr uint32_t kDtypeF32 = 0;
constexpr uint32_t kDtypeF16 = 1;

uint32_t specDtype(Dtype dt)
{
    return dt == Dtype::FP16 ? kDtypeF16 : kDtypeF32;
}

size_t bytesOf(Dtype dt)
{
    return dt == Dtype::FP16 ? 2 : 4;
}


// One Vulkan device, queue and descriptor pool for every gemm::vai::Gemm.
struct Context
{
    eva::Device device;
    eva::Queue queue;
    eva::DescriptorPool descPool;
};

Context& context()
{
    static Context ctx = [] {
#ifdef INTEL_GEMM_VAI_VK_ICD
        // The Vulkan loader reads this when eva creates its instance, just below.
        setenv("VK_DRIVER_FILES", INTEL_GEMM_VAI_VK_ICD, /*overwrite=*/0);
#endif
        eva::Device dev = eva::Runtime::get().device({ .enableComputeQueues = true });
        return Context{
            dev,
            dev.queue(eva::QueueType::queue_compute),
            dev.createDescriptorPool({
                // One set per (params, dtype) pipeline; setParams() sweeps add more.
                .maxTypes = { { eva::DESCRIPTOR_TYPE::STORAGE_BUFFER, 3 * 1024 } },
                .maxSets = 1024,
            }),
        };
    }();
    return ctx;
}

eva::SpvBlob& spvXve()
{
    static eva::SpvBlob spv = eva::SpvBlob::readFrom(INTEL_GEMM_VAI_SHADER_OUTPUT_DIR "/gemm-tile-XVE.comp.spv");
    return spv;
}

eva::SpvBlob& spvXmx()
{
    static eva::SpvBlob spv = eva::SpvBlob::readFrom(INTEL_GEMM_VAI_SHADER_OUTPUT_DIR "/gemm-tile-XMX.comp.spv");
    return spv;
}

eva::SpvBlob& spvXmxRowMajor()
{
    static eva::SpvBlob spv =
        eva::SpvBlob::readFrom(INTEL_GEMM_VAI_SHADER_OUTPUT_DIR "/gemm-tile-XMX-RowMajor.comp.spv");
    return spv;
}

eva::SpvBlob& spvXmxNaive()
{
    static eva::SpvBlob spv = eva::SpvBlob::readFrom(INTEL_GEMM_VAI_SHADER_OUTPUT_DIR "/gemm-naive-XMX.comp.spv");
    return spv;
}


// The device's subgroup-scope fp16 x fp16 cooperative-matrix shape accumulating in `acc`.
struct CmShape
{
    uint32_t m, n, k;
};

std::optional<CmShape> coopmatShape(eva::Device device, Dtype acc)
{
    if (!device.supportsCooperativeMatrix())
        return std::nullopt;

    const auto accType = acc == Dtype::FP32 ? eva::COMPONENT_TYPE::FLOAT32 : eva::COMPONENT_TYPE::FLOAT16;
    // GEMM_CM_M picks a listed shape by its M (e.g. 16); default is the first one listed.
    const char* envM = std::getenv("GEMM_CM_M");
    const uint32_t wantM = envM ? uint32_t(std::strtoul(envM, nullptr, 10)) : 0u;
    for (const auto& p : device.cooperativeMatrixProperties())
    {
        if (p.aType == eva::COMPONENT_TYPE::FLOAT16 && p.bType == eva::COMPONENT_TYPE::FLOAT16 &&
            p.cType == accType && p.resultType == accType && p.scope == eva::SCOPE::SUBGROUP &&
            (wantM == 0 || p.M == wantM))
            return CmShape{ p.M, p.N, p.K };
    }
    return std::nullopt;
}

template <typename P>
uint32_t subgroupSizeOf(const P& p, eva::Device device)
{
    return p.subgroupSize ? p.subgroupSize : device.subgroupSize();
}


// Workgroup size, C block, shared memory and buffer padding a params set takes for
// one dtype pair; nullopt when the device cannot run it.
struct Launch
{
    uint32_t wgSize;
    uint32_t tileM, tileN;
    uint32_t sharedBytes;
    uint32_t padM = 1, padN = 1, padK = 1;   // A/B/C dims rounded up to these (zero-filled)
};

std::optional<Launch> launchOf(const XveParams& p, const GemmShape&, eva::Device)
{
    if (!p.wgX || !p.wgY || !p.tm || !p.tn || !p.bk)
        return std::nullopt;
    return Launch{ p.wgX * p.wgY, p.tileM(), p.tileN(), (p.bk * p.tileM() + p.bk * p.tileN()) * 4u };
}

std::optional<Launch> launchOf(const XmxParams& p, const GemmShape& s, eva::Device device)
{
    if (s.dataDtype != Dtype::FP16 || !p.sgRows || !p.sgCols || !p.rm || !p.rn)
        return std::nullopt;
    const auto cm = coopmatShape(device, s.accDtype);
    if (!cm)
        return std::nullopt;

    const uint32_t sg = subgroupSizeOf(p, device);
    if (sg < device.minSubgroupSize() || sg > device.maxSubgroupSize())
        return std::nullopt;

    const uint32_t bm = p.sgRows * p.rm * cm->m;
    const uint32_t bn = p.sgCols * p.rn * cm->n;
    // Loads and stores go straight to global memory with no edge checks, so the
    // buffers are padded to whole workgroup tiles (M, N) and coopmat steps (K).
    return Launch{ sg * p.sgRows * p.sgCols, bm, bn, 0u, bm, bn, cm->k };
}

std::optional<Launch> launchOf(const XmxNaiveParams& p, const GemmShape& s, eva::Device device)
{
    if (s.dataDtype != Dtype::FP16)
        return std::nullopt;
    const auto cm = coopmatShape(device, s.accDtype);
    if (!cm)
        return std::nullopt;

    const uint32_t sg = subgroupSizeOf(p, device);
    if (sg < device.minSubgroupSize() || sg > device.maxSubgroupSize())
        return std::nullopt;

    // The strides are the true N and K, so those must be whole tiles. M only sets
    // how many rows A and C are allocated with (whole tM-row tiles), not a stride.
    if (s.N % cm->n != 0 || s.K % cm->k != 0)
        return std::nullopt;
    return Launch{ sg, cm->m, cm->n, 0u, cm->m, 1u, 1u };
}

bool fits(const Launch& l, eva::Device device)
{
    return l.wgSize <= device.maxComputeWorkGroupInvocations() && l.sharedBytes <= device.maxComputeSharedMemorySize();
}

std::string defaultName(const Params& params)
{
    if (const auto* p = std::get_if<XveParams>(&params))
        return "vAi-XVE " + std::to_string(p->tileM()) + "x" + std::to_string(p->tileN()) + "x" +
               std::to_string(p->bk) + " t" + std::to_string(p->tm) + "x" + std::to_string(p->tn);
    if (const auto* p = std::get_if<XmxNaiveParams>(&params))
        return std::string("vAi-XMX naive") + (p->subgroupSize ? " simd" + std::to_string(p->subgroupSize) : "") +
               (p->rowMajorB ? " rowB" : " colB");
    const auto& p = std::get<XmxParams>(params);
    return "vAi-XMX sg" + std::to_string(p.sgRows) + "x" + std::to_string(p.sgCols) + " r" + std::to_string(p.rm) +
           "x" + std::to_string(p.rn) + (p.subgroupSize ? " simd" + std::to_string(p.subgroupSize) : "") +
           (p.rowMajorB ? " rowB" : " colB");
}


eva::Buffer createBuffer(uint64_t bytes, eva::BUFFER_USAGE usage, eva::MEMORY_PROPERTY props)
{
    return context().device.createBuffer({ .size = bytes, .usage = usage, .reqMemProps = props });
}

eva::Buffer deviceBuffer(uint64_t bytes)
{
    return createBuffer(bytes,
                        eva::BUFFER_USAGE::STORAGE_BUFFER | eva::BUFFER_USAGE::TRANSFER_SRC |
                            eva::BUFFER_USAGE::TRANSFER_DST,
                        eva::MEMORY_PROPERTY::DEVICE_LOCAL);
}

// Records with `record`, submits, waits, frees the command buffer.
template <typename F>
void runOnce(F&& record)
{
    eva::CommandBuffer cb = context().device.newCommandBuffer(eva::QueueType::queue_compute);
    record(cb.begin(eva::COMMAND_BUFFER_USAGE::ONE_TIME_SUBMIT)).end();
    cb.submit();
    cb.wait();
    cb.destroy();
}

void destroy(eva::Buffer& b)
{
    if (b)
        b.destroy();
    b = {};
}

}   // namespace


struct Gemm::Impl
{
    struct Pipeline
    {
        eva::ComputePipeline pipe;
        eva::DescriptorSet descSet;
        Launch launch;
        bool pushConstants;   // XVE takes M, N, K as push constants; XMX bakes Np, Kp in
    };

    // (dataDtype, accDtype, Np, Kp); Np and Kp are 0 for XVE, which doesn't specialize on them.
    using PipelineKey = std::tuple<Dtype, Dtype, uint32_t, uint32_t>;

    std::string customName;
    std::map<PipelineKey, Pipeline> pipelines;

    GemmShape shape;
    uint32_t Mp = 0, Np = 0, Kp = 0;   // buffer dims (shape rounded up to the launch's padding)
    Pipeline* active = nullptr;
    eva::Buffer A, B, C, staging;
    eva::CommandBuffer cmd;

    struct PushConstants
    {
        uint32_t M, N, K;
    } pc{};
    uint32_t groupsX = 0, groupsY = 0;

    // One GEMM: bind, push, dispatch, then a barrier that orders its C writes
    // before the next GEMM's.
    eva::CommandBuffer record(eva::CommandBuffer cb) const
    {
        cb.bindPipeline(active->pipe).bindDescSets({ active->descSet });
        if (active->pushConstants)
            cb.setPushConstants(0, sizeof(pc), &pc);
        return cb.dispatch(groupsX, groupsY, 1u)
            .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / C / eva::SYNC_SCOPE::COMPUTE_WRITE);
    }

    void dropPipelines()
    {
        for (auto& [key, p] : pipelines)
            p.pipe.destroy();
        pipelines.clear();
        active = nullptr;
    }

    // np, kp: the padded buffer dims, which XMX takes as spec constants (its
    // coopMatLoad / coopMatStore strides).
    Pipeline& pipeline(const Params& params, const GemmShape& s, uint32_t np, uint32_t kp)
    {
        const bool xmx = !std::holds_alternative<XveParams>(params);
        const PipelineKey key{ s.dataDtype, s.accDtype, xmx ? np : 0u, xmx ? kp : 0u };
        if (auto it = pipelines.find(key); it != pipelines.end())
            return it->second;

        Context& ctx = context();
        eva::Device dev = ctx.device;
        const uint32_t typeIO = specDtype(s.dataDtype);
        const uint32_t typeAcc = specDtype(s.accDtype);

        Pipeline p;
        p.pushConstants = !xmx;
        if (const auto* x = std::get_if<XveParams>(&params))
        {
            p.launch = *launchOf(*x, s, dev);
            p.pipe = dev.createComputePipeline({
                .csStage = spvXve() + eva::constant_id<0>(x->wgX) + eva::constant_id<1>(x->wgY) +
                           eva::constant_id<2>(x->tm) + eva::constant_id<3>(x->tn) + eva::constant_id<4>(x->bk) +
                           eva::constant_id<100>(typeIO) + eva::constant_id<101>(typeIO) +
                           eva::constant_id<105>(typeAcc),
            });
        }
        else if (const auto* naive = std::get_if<XmxNaiveParams>(&params))
        {
            const CmShape cm = *coopmatShape(dev, s.accDtype);
            const uint32_t sg = subgroupSizeOf(*naive, dev);
            p.launch = *launchOf(*naive, s, dev);
            p.pipe = dev.createComputePipeline({
                .csStage = spvXmxNaive() + eva::constant_id<0>(cm.m) + eva::constant_id<1>(cm.n) +
                           eva::constant_id<2>(cm.k) + eva::constant_id<3>(sg) + eva::constant_id<8>(np) +
                           eva::constant_id<9>(kp) + eva::constant_id<10>(naive->rowMajorB) +
                           eva::constant_id<105>(typeAcc),
                // One workgroup is one subgroup of this size.
                .requiredSubgroupSize = dev.minSubgroupSize() != dev.maxSubgroupSize() ? sg : 0u,
            });
        }
        else
        {
            const auto& xmx = std::get<XmxParams>(params);
            const CmShape cm = *coopmatShape(dev, s.accDtype);
            const uint32_t sg = subgroupSizeOf(xmx, dev);
            p.launch = *launchOf(xmx, s, dev);
            p.pipe = dev.createComputePipeline({
                .csStage = (xmx.rowMajorB ? spvXmxRowMajor() : spvXmx()) + eva::constant_id<0>(cm.m) +
                           eva::constant_id<1>(cm.n) +
                           eva::constant_id<2>(cm.k) + eva::constant_id<3>(p.launch.wgSize) +
                           eva::constant_id<4>(xmx.sgRows) + eva::constant_id<5>(xmx.sgCols) +
                           eva::constant_id<6>(xmx.rm) + eva::constant_id<7>(xmx.rn) +
                           eva::constant_id<8>(np) + eva::constant_id<9>(kp) +
                           eva::constant_id<105>(typeAcc),
                // The shader places subgroups by gl_SubgroupID, so the subgroup size
                // must be the one wgSize was computed from.
                .requiredSubgroupSize = dev.minSubgroupSize() != dev.maxSubgroupSize() ? sg : 0u,
            });
        }
        p.descSet = ctx.descPool(p.pipe.descSetLayout(0));
        return pipelines.emplace(key, p).first->second;
    }

    // Host fp32 [rows, cols] -> device [rowsP, colsP] in `dt`, zero-padded, through
    // the staging buffer.
    void upload(eva::Buffer dst, const float* src, uint32_t rows, uint32_t cols, uint32_t rowsP, uint32_t colsP,
                Dtype dt)
    {
        const size_t n = size_t(rowsP) * colsP;
        std::vector<float> padded;
        if (rowsP != rows || colsP != cols)
        {
            padded.assign(n, 0.0f);
            for (uint32_t r = 0; r < rows; ++r)
                std::memcpy(&padded[size_t(r) * colsP], &src[size_t(r) * cols], cols * sizeof(float));
            src = padded.data();
        }

        uint8_t* ptr = staging.map();
        if (dt == Dtype::FP32)
            std::memcpy(ptr, src, n * 4);
        else
        {
            const auto h = toFp16(src, n);
            std::memcpy(ptr, h.data(), n * 2);
        }
        staging.unmap();

        const uint64_t bytes = n * bytesOf(dt);
        runOnce([&](eva::CommandBuffer cb) { return cb.copyBuffer(staging(0, bytes), dst(0, bytes)); });
    }
};


Gemm::Gemm(Params params, std::string name)
: gemm::Gemm(name.empty() ? defaultName(params) : name)
, params_(std::move(params))
, impl_(std::make_unique<Impl>())
{
    impl_->customName = std::move(name);
    context();   // pick the device now, so eva's device report precedes any results
}

Gemm::~Gemm()
{
    release();
    impl_->dropPipelines();
}

void Gemm::setParams(Params params)
{
    params_ = std::move(params);
    impl_->dropPipelines();
    if (impl_->customName.empty())
        setName(defaultName(params_));
}

bool Gemm::supports(const GemmShape& shape) const
{
    eva::Device dev = context().device;
    const auto launch = std::visit([&](const auto& p) { return launchOf(p, shape, dev); }, params_);
    return launch && fits(*launch, dev);
}

void Gemm::setup(const GemmShape& shape, const float* A, const float* B)
{
    auto& s = *impl_;
    s.shape = shape;

    // The padding comes from the launch, and XMX pipelines are specialized on the
    // padded dims, so work those out before picking the pipeline.
    eva::Device dev = context().device;
    const Launch l = *std::visit([&](const auto& p) { return launchOf(p, shape, dev); }, params_);
    auto roundUp = [](uint32_t v, uint32_t to) { return (v + to - 1) / to * to; };
    s.Mp = roundUp(shape.M, l.padM);
    s.Np = roundUp(shape.N, l.padN);
    s.Kp = roundUp(shape.K, l.padK);
    s.active = &s.pipeline(params_, shape, s.Np, s.Kp);

    const size_t nA = size_t(s.Mp) * s.Kp;
    const size_t nB = size_t(s.Kp) * s.Np;
    const size_t nC = size_t(s.Mp) * s.Np;
    const size_t eb = bytesOf(shape.dataDtype);

    s.A = deviceBuffer(nA * eb);
    s.B = deviceBuffer(nB * eb);
    s.C = deviceBuffer(nC * eb);
    s.staging = createBuffer(std::max({ nA, nB, nC }) * eb,
                             eva::BUFFER_USAGE::TRANSFER_SRC | eva::BUFFER_USAGE::TRANSFER_DST,
                             eva::MEMORY_PROPERTY::HOST_VISIBLE | eva::MEMORY_PROPERTY::HOST_COHERENT);
    s.upload(s.A, A, shape.M, shape.K, s.Mp, s.Kp, shape.dataDtype);
    const auto* xmx = std::get_if<XmxParams>(&params_);
    const auto* naive = std::get_if<XmxNaiveParams>(&params_);
    if ((xmx && xmx->rowMajorB) || (naive && naive->rowMajorB))
    {
        // The row-major B shaders take B as [K, N]: transpose the [N, K] weights.
        std::vector<float> bT(size_t(shape.K) * shape.N);
        for (uint32_t n = 0; n < shape.N; ++n)
            for (uint32_t k = 0; k < shape.K; ++k)
                bT[size_t(k) * shape.N + n] = B[size_t(n) * shape.K + k];
        s.upload(s.B, bT.data(), shape.K, shape.N, s.Kp, s.Np, shape.dataDtype);   // [K, N]
    }
    else
        s.upload(s.B, B, shape.N, shape.K, s.Np, s.Kp, shape.dataDtype);   // [N, K]

    s.active->descSet.write({ s.C, s.A, s.B });

    // XVE takes the true dims and checks its edges; XMX has the padded ones baked in.
    s.pc = Impl::PushConstants{ shape.M, shape.N, shape.K };
    s.groupsX = (s.Np + l.tileN - 1) / l.tileN;
    s.groupsY = (s.Mp + l.tileM - 1) / l.tileM;

    // Recorded once, resubmitted by every enqueue().
    s.cmd = s.record(context().device.newCommandBuffer(eva::QueueType::queue_compute)
                         .begin(eva::COMMAND_BUFFER_USAGE::SIMULTANEOUS_USE))
                .end();
}

void Gemm::enqueue()
{
    context().queue << impl_->cmd;
}

void Gemm::sync()
{
    context().queue.waitIdle();
}

double Gemm::gpuTime(uint32_t iters)
{
    auto& s = *impl_;
    eva::Device dev = context().device;
    if (!dev.supportsTimestampQueries())
        return -1.0;

    // One GEMM between two timestamps, recorded once and submitted once per
    // run. The timestamps go to the same two queries every time, so each run is
    // waited for and read before the next one; the other backends' gpuTime()
    // wait for each run the same way. Both timestamps are taken at the bottom of
    // the pipe, so the pair spans this run's dispatch only.
    eva::QueryPool pool = dev.createTimestampQueryPool(2);
    eva::CommandBuffer cb =
        s.record(dev.newCommandBuffer(eva::QueueType::queue_compute)
                     .begin()
                     .resetQueryPool(pool, 0, 2)
                     .writeTimestamp(eva::PIPELINE_STAGE::BOTTOM_OF_PIPE, pool, 0))
            .writeTimestamp(eva::PIPELINE_STAGE::BOTTOM_OF_PIPE, pool, 1)
            .end();

    uint64_t ticks = 0;
    for (uint32_t i = 0; i < iters; ++i)
    {
        cb.submit();
        cb.wait();
        const std::vector<uint64_t> ts = pool.getResults();
        ticks += ts[1] - ts[0];
    }
    const double ms = double(ticks) * pool.timestampPeriod() / 1e6 / iters;

    cb.destroy();
    pool.destroy();
    return ms;
}

std::vector<float> Gemm::download()
{
    auto& s = *impl_;
    const size_t nP = size_t(s.Mp) * s.Np;
    const size_t bytes = nP * bytesOf(s.shape.dataDtype);

    runOnce([&](eva::CommandBuffer cb) {
        return cb.barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / s.C / eva::SYNC_SCOPE::TRANSFER_SRC)
            .copyBuffer(s.C(0, bytes), s.staging(0, bytes));
    });

    const uint8_t* ptr = s.staging.map();
    std::vector<float> full;
    if (s.shape.dataDtype == Dtype::FP32)
        full.assign(reinterpret_cast<const float*>(ptr), reinterpret_cast<const float*>(ptr) + nP);
    else
        full = fromFp16(reinterpret_cast<const uint16_t*>(ptr), nP);
    s.staging.unmap();

    if (s.Np == s.shape.N && s.Mp == s.shape.M)
        return full;
    std::vector<float> out(size_t(s.shape.M) * s.shape.N);   // drop the padding
    for (uint32_t r = 0; r < s.shape.M; ++r)
        std::memcpy(&out[size_t(r) * s.shape.N], &full[size_t(r) * s.Np], s.shape.N * sizeof(float));
    return out;
}

void Gemm::release()
{
    auto& s = *impl_;
    if (s.cmd)
    {
        context().queue.waitIdle();
        s.cmd.destroy();
        s.cmd = {};
    }
    destroy(s.A);
    destroy(s.B);
    destroy(s.C);
    destroy(s.staging);
    s.active = nullptr;
}

}   // namespace gemm::vai
