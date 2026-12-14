#include "gemm.h"

#include <cstring>
#include <oneapi/dnnl/dnnl.hpp>
#ifdef SYCL_LANGUAGE_VERSION
#include <oneapi/dnnl/dnnl_sycl.hpp>
#include <sycl/sycl.hpp>
#endif

namespace gemm::onednn {

struct Gemm::Impl
{
    dnnl::engine engine{ dnnl::engine::kind::gpu, 0 };
    dnnl::stream stream{ engine };
#ifdef SYCL_LANGUAGE_VERSION
    // The engine's device and context with event profiling, for gpuTime();
    // `stream` stays without it so the host-timed runs pay nothing extra.
    sycl::queue profQueue{ dnnl::sycl_interop::get_context(engine), dnnl::sycl_interop::get_device(engine),
                           { sycl::property::queue::in_order(), sycl::property::queue::enable_profiling() } };
    dnnl::stream profStream = dnnl::sycl_interop::make_stream(engine, profQueue);
#endif

    GemmShape shape;
    dnnl::matmul prim;
    dnnl::memory A, B, C;
};

namespace {

dnnl::memory::data_type toDnnl(Dtype dt)
{
    return dt == Dtype::FP16 ? dnnl::memory::data_type::f16 : dnnl::memory::data_type::f32;
}

// Host fp32 -> device memory of mem's dtype.
void upload(dnnl::memory& mem, const float* src, size_t n, Dtype dt)
{
    void* dst = mem.map_data();
    if (dt == Dtype::FP32)
        std::memcpy(dst, src, n * sizeof(float));
    else
    {
        const auto h = toFp16(src, n);
        std::memcpy(dst, h.data(), n * sizeof(uint16_t));
    }
    mem.unmap_data(dst);
}

}   // namespace


Gemm::Gemm()
: gemm::Gemm("oneDNN")
, impl_(std::make_unique<Impl>())
{
}

Gemm::~Gemm() = default;

void Gemm::setup(const GemmShape& shape, const float* A, const float* B)
{
    using tag = dnnl::memory::format_tag;
    using dim = dnnl::memory::dim;
    auto& s = *impl_;
    s.shape = shape;

    const auto dt = toDnnl(shape.dataDtype);
    const dnnl::memory::desc aDesc({ dim(shape.M), dim(shape.K) }, dt, tag::ab);
    // B is [N, K] (nn.Linear weights): logical K x N, stored transposed.
    const dnnl::memory::desc bDesc({ dim(shape.K), dim(shape.N) }, dt, tag::ba);
    const dnnl::memory::desc cDesc({ dim(shape.M), dim(shape.N) }, dt, tag::ab);

    // There is no f16-accumulating kernel for this device (acc mode f16 falls back to
    // ocl:ref); relaxed lets oneDNN pick its jit gemm, which accumulates in f32.
    dnnl::primitive_attr attr;
    attr.set_accumulation_mode(shape.accDtype == Dtype::FP16 ? dnnl::accumulation_mode::relaxed
                                                             : dnnl::accumulation_mode::strict);

    s.prim = dnnl::matmul(dnnl::matmul::primitive_desc(s.engine, aDesc, bDesc, cDesc, attr));
    s.A = dnnl::memory(aDesc, s.engine);
    s.B = dnnl::memory(bDesc, s.engine);
    s.C = dnnl::memory(cDesc, s.engine);

    upload(s.A, A, size_t(shape.M) * shape.K, shape.dataDtype);
    upload(s.B, B, size_t(shape.K) * shape.N, shape.dataDtype);
}

void Gemm::enqueue()
{
    auto& s = *impl_;
    s.prim.execute(s.stream, { { DNNL_ARG_SRC, s.A }, { DNNL_ARG_WEIGHTS, s.B }, { DNNL_ARG_DST, s.C } });
}

void Gemm::sync()
{
    impl_->stream.wait();
}

double Gemm::gpuTime(uint32_t iters)
{
#ifdef SYCL_LANGUAGE_VERSION
    auto& s = *impl_;
    std::vector<sycl::event> events;
    for (uint32_t i = 0; i < iters; ++i)
    {
        // One run at a time, as vAi's gpuTime() does.
        events.push_back(dnnl::sycl_interop::execute(
            s.prim, s.profStream, { { DNNL_ARG_SRC, s.A }, { DNNL_ARG_WEIGHTS, s.B }, { DNNL_ARG_DST, s.C } }));
        s.profStream.wait();
    }

    // Start to end of the event execute() returns, per run. A primitive made of
    // several kernels would only report its last one.
    double ns = 0.0;
    for (const sycl::event& e : events)
        ns += double(e.get_profiling_info<sycl::info::event_profiling::command_end>() -
                     e.get_profiling_info<sycl::info::event_profiling::command_start>());
    return ns / 1e6 / iters;
#else
    (void)iters;
    return -1.0;   // built without -fsycl: no SYCL events to time
#endif
}

std::vector<float> Gemm::download()
{
    auto& s = *impl_;
    const size_t n = size_t(s.shape.M) * s.shape.N;
    void* src = s.C.map_data();
    std::vector<float> out;
    if (s.shape.dataDtype == Dtype::FP32)
        out.assign(static_cast<const float*>(src), static_cast<const float*>(src) + n);
    else
        out = fromFp16(static_cast<const uint16_t*>(src), n);
    s.C.unmap_data(src);
    return out;
}

void Gemm::release()
{
    auto& s = *impl_;
    s.prim = {};
    s.A = {};
    s.B = {};
    s.C = {};
}

}   // namespace gemm::onednn
