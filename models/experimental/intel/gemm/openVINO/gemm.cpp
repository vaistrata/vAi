#include "gemm.h"

#include <cstring>
#include <openvino/openvino.hpp>
#include <openvino/opsets/opset13.hpp>

namespace gemm::openvino {

struct Gemm::Impl
{
    ov::Core core;

    GemmShape shape;
    ov::CompiledModel compiled;
    ov::InferRequest request;
    ov::RemoteTensor A, C;
    bool pending = false;
};

namespace {

ov::element::Type toOv(Dtype dt)
{
    return dt == Dtype::FP16 ? ov::element::f16 : ov::element::f32;
}

// Host fp32 -> an ov::Tensor of dtype dt.
ov::Tensor hostTensor(const float* src, const ov::Shape& shape, Dtype dt)
{
    ov::Tensor t(toOv(dt), shape);
    const size_t n = t.get_size();
    if (dt == Dtype::FP32)
        std::memcpy(t.data(), src, n * sizeof(float));
    else
    {
        const auto h = toFp16(src, n);
        std::memcpy(t.data(), h.data(), n * sizeof(uint16_t));
    }
    return t;
}

}   // namespace


Gemm::Gemm()
: gemm::Gemm("OpenVINO")
, impl_(std::make_unique<Impl>())
{
}

Gemm::~Gemm() = default;

void Gemm::setup(const GemmShape& shape, const float* A, const float* B)
{
    namespace op = ov::opset13;
    auto& s = *impl_;
    s.shape = shape;

    const auto et = toOv(shape.dataDtype);
    const ov::Shape aShape{ shape.M, shape.K };
    const ov::Shape bShape{ shape.K, shape.N };
    const ov::Shape cShape{ shape.M, shape.N };

    auto a = std::make_shared<op::Parameter>(et, aShape);
    auto b = std::make_shared<op::Constant>(hostTensor(B, bShape, shape.dataDtype));
    auto mm = std::make_shared<op::MatMul>(a, b, false, false);
    auto model = std::make_shared<ov::Model>(ov::ResultVector{ std::make_shared<op::Result>(mm) },
                                             ov::ParameterVector{ a }, "gemm");

    ov::RemoteContext ctx = s.core.get_default_context("GPU");
    s.compiled = s.core.compile_model(model, ctx, ov::hint::inference_precision(et),
                                      ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY));
    s.request = s.compiled.create_infer_request();

    s.A = ctx.create_tensor(et, aShape);
    s.C = ctx.create_tensor(et, cShape);
    s.A.copy_from(hostTensor(A, aShape, shape.dataDtype));
    s.request.set_input_tensor(s.A);
    s.request.set_output_tensor(s.C);
}

void Gemm::enqueue()
{
    // An infer request holds one run at a time.
    auto& s = *impl_;
    if (s.pending)
        s.request.wait();
    s.request.start_async();
    s.pending = true;
}

void Gemm::sync()
{
    auto& s = *impl_;
    if (s.pending)
        s.request.wait();
    s.pending = false;
}

std::vector<float> Gemm::download()
{
    auto& s = *impl_;
    ov::Tensor host(toOv(s.shape.dataDtype), s.C.get_shape());
    s.C.copy_to(host);
    const size_t n = host.get_size();
    if (s.shape.dataDtype == Dtype::FP32)
        return std::vector<float>(host.data<const float>(), host.data<const float>() + n);
    return fromFp16(static_cast<const uint16_t*>(host.data()), n);
}

void Gemm::release()
{
    auto& s = *impl_;
    s.request = {};
    s.A = {};
    s.C = {};
    s.compiled = {};
}

}   // namespace gemm::openvino
