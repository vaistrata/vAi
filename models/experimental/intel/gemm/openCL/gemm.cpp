#include "gemm.h"

#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>

#include <algorithm>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace gemm::opencl {

namespace {

std::string defaultName(const XmxParams& p)
{
    return "OpenCL-XMX sg" + std::to_string(p.sgRows) + "x" + std::to_string(p.sgCols) + " r" + std::to_string(p.rm) +
           "x" + std::to_string(p.rn);
}

void check(cl_int err, const char* what)
{
    if (err != CL_SUCCESS)
        throw std::runtime_error(std::string("[OpenCL] ") + what + " failed: " + std::to_string(err));
}

std::string readKernelSource()
{
    const char* path = INTEL_GEMM_OPENCL_KERNEL_DIR "/gemm-tile-XMX.cl";
    std::ifstream f(path);
    if (!f)
        throw std::runtime_error(std::string("[OpenCL] cannot open ") + path);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

std::string deviceString(cl_device_id dev, cl_device_info what)
{
    size_t n = 0;
    clGetDeviceInfo(dev, what, 0, nullptr, &n);
    std::string s(n, '\0');
    clGetDeviceInfo(dev, what, n, s.data(), nullptr);
    return s;
}

template <typename T>
T deviceInfo(cl_device_id dev, cl_device_info what)
{
    T v{};
    clGetDeviceInfo(dev, what, sizeof(T), &v, nullptr);
    return v;
}

// The first GPU of the first platform that has one.
cl_device_id firstGpu()
{
    cl_uint nPlatforms = 0;
    clGetPlatformIDs(0, nullptr, &nPlatforms);
    std::vector<cl_platform_id> platforms(nPlatforms);
    clGetPlatformIDs(nPlatforms, platforms.data(), nullptr);
    for (cl_platform_id p : platforms)
    {
        cl_device_id dev = nullptr;
        if (clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 1, &dev, nullptr) == CL_SUCCESS && dev)
            return dev;
    }
    throw std::runtime_error("[OpenCL] no GPU device");
}

uint32_t roundUp(uint32_t v, uint32_t to)
{
    return (v + to - 1) / to * to;
}

// Zero-padded fp16 copy of the [rows, cols] fp32 matrix src as [rowsP, colsP].
std::vector<uint16_t> padFp16(const float* src, uint32_t rows, uint32_t cols, uint32_t rowsP, uint32_t colsP)
{
    std::vector<uint16_t> h(size_t(rowsP) * colsP, 0);
    for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t c = 0; c < cols; ++c)
            h[size_t(r) * colsP + c] = fp32ToFp16(src[size_t(r) * cols + c]);
    return h;
}

}   // namespace


struct Gemm::Impl
{
    cl_device_id device = nullptr;
    cl_context context = nullptr;
    cl_command_queue queue = nullptr;       // in order, no profiling: the host-timed runs
    cl_command_queue profQueue = nullptr;   // in order, profiling: gpuTime()

    // Built programs by (build options); a program is never rebuilt for a new shape.
    std::map<std::string, std::pair<cl_program, cl_kernel>> kernels;

    GemmShape shape;
    uint32_t Mp = 0, Np = 0, Kp = 0;   // padded buffer dims
    cl_kernel kernel = nullptr;        // the current shape's, owned by `kernels`
    cl_mem A = nullptr;
    cl_mem B = nullptr;
    cl_mem C = nullptr;

    Impl()
    {
        cl_int err = CL_SUCCESS;
        device = firstGpu();
        context = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &err);
        check(err, "clCreateContext");
        const cl_queue_properties plain[] = { 0 };
        queue = clCreateCommandQueueWithProperties(context, device, plain, &err);
        check(err, "clCreateCommandQueueWithProperties");
        const cl_queue_properties prof[] = { CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0 };
        profQueue = clCreateCommandQueueWithProperties(context, device, prof, &err);
        check(err, "clCreateCommandQueueWithProperties (profiling)");
    }

    ~Impl()
    {
        for (auto& [options, pk] : kernels)
        {
            clReleaseKernel(pk.second);
            clReleaseProgram(pk.first);
        }
        clReleaseCommandQueue(profQueue);
        clReleaseCommandQueue(queue);
        clReleaseContext(context);
    }

    // The kernel built with `options`, building it (IGC) on first use.
    cl_kernel kernelFor(const std::string& options)
    {
        if (auto it = kernels.find(options); it != kernels.end())
            return it->second.second;

        static const std::string source = readKernelSource();
        const char* src = source.c_str();
        cl_int err = CL_SUCCESS;
        cl_program program = clCreateProgramWithSource(context, 1, &src, nullptr, &err);
        check(err, "clCreateProgramWithSource");
        if (clBuildProgram(program, 1, &device, options.c_str(), nullptr, nullptr) != CL_SUCCESS)
        {
            size_t n = 0;
            clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &n);
            std::string log(n, '\0');
            clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, n, log.data(), nullptr);
            clReleaseProgram(program);
            throw std::runtime_error("[OpenCL] build failed (" + options + "):\n" + log);
        }
        cl_kernel k = clCreateKernel(program, "gemm", &err);
        check(err, "clCreateKernel");
        kernels.emplace(options, std::make_pair(program, k));
        return k;
    }

    cl_mem upload(const std::vector<uint16_t>& h)
    {
        cl_int err = CL_SUCCESS;
        cl_mem m = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, h.size() * sizeof(uint16_t),
                                  const_cast<uint16_t*>(h.data()), &err);
        check(err, "clCreateBuffer");
        return m;
    }

    // Issues one GEMM on `q`; `event` (may be null) gets the kernel's event.
    void submit(const XmxParams& p, cl_command_queue q, cl_event* event) const
    {
        const size_t local[2] = { size_t(p.sgCols) * XmxParams::kSG, p.sgRows };
        const size_t global[2] = { size_t(Np / p.tileN()) * local[0], size_t(Mp / p.tileM()) * local[1] };
        check(clEnqueueNDRangeKernel(q, kernel, 2, nullptr, global, local, 0, nullptr, event), "clEnqueueNDRangeKernel");
    }
};


Gemm::Gemm(XmxParams params, std::string name)
: gemm::Gemm(name.empty() ? defaultName(params) : name)
, params_(params)
, customName_(std::move(name))
, impl_(std::make_unique<Impl>())
{
}

Gemm::~Gemm()
{
    release();
}

void Gemm::setParams(XmxParams params)
{
    params_ = params;
    if (customName_.empty())
        setName(defaultName(params_));
}

bool Gemm::supports(const GemmShape& shape) const
{
    const cl_device_id dev = impl_->device;
    const std::string ext = deviceString(dev, CL_DEVICE_EXTENSIONS);
    for (const char* need : { "cl_khr_fp16", "cl_intel_required_subgroup_size",
                              "cl_intel_subgroup_matrix_multiply_accumulate", "cl_intel_subgroup_2d_block_io" })
        if (ext.find(need) == std::string::npos)
            return false;

    const auto& p = params_;
    const size_t wg = size_t(p.sgRows) * p.sgCols * XmxParams::kSG;
    return shape.dataDtype == Dtype::FP16 && p.sgRows && p.sgCols && p.rm && p.rn &&
           wg <= deviceInfo<size_t>(dev, CL_DEVICE_MAX_WORK_GROUP_SIZE);
}

void Gemm::setup(const GemmShape& shape, const float* A, const float* B)
{
    auto& s = *impl_;
    const auto& p = params_;
    s.shape = shape;
    // A 2D block surface is at least 64 bytes wide: N and K pad to >= 32 halves.
    s.Mp = roundUp(shape.M, p.tileM());
    s.Np = roundUp(std::max(shape.N, 32u), p.tileN());
    s.Kp = roundUp(std::max(shape.K, 32u), XmxParams::kTK);

    const std::string options = "-cl-std=CL3.0 -DSG_ROWS=" + std::to_string(p.sgRows) +
                                " -DSG_COLS=" + std::to_string(p.sgCols) + " -DRM=" + std::to_string(p.rm) +
                                " -DRN=" + std::to_string(p.rn) +
                                " -DACC_T=" + (shape.accDtype == Dtype::FP32 ? "float" : "half");
    s.kernel = s.kernelFor(options);

    s.A = s.upload(padFp16(A, shape.M, shape.K, s.Mp, s.Kp));
    s.B = s.upload(padFp16(B, shape.N, shape.K, s.Np, s.Kp));   // [N, K]
    cl_int err = CL_SUCCESS;
    s.C = clCreateBuffer(s.context, CL_MEM_WRITE_ONLY, size_t(s.Mp) * s.Np * sizeof(uint16_t), nullptr, &err);
    check(err, "clCreateBuffer");

    const cl_int mp = cl_int(s.Mp), np = cl_int(s.Np), kp = cl_int(s.Kp);
    check(clSetKernelArg(s.kernel, 0, sizeof(cl_mem), &s.C), "clSetKernelArg");
    check(clSetKernelArg(s.kernel, 1, sizeof(cl_mem), &s.A), "clSetKernelArg");
    check(clSetKernelArg(s.kernel, 2, sizeof(cl_mem), &s.B), "clSetKernelArg");
    check(clSetKernelArg(s.kernel, 3, sizeof(cl_int), &mp), "clSetKernelArg");
    check(clSetKernelArg(s.kernel, 4, sizeof(cl_int), &np), "clSetKernelArg");
    check(clSetKernelArg(s.kernel, 5, sizeof(cl_int), &kp), "clSetKernelArg");
}

void Gemm::enqueue()
{
    impl_->submit(params_, impl_->queue, nullptr);
}

void Gemm::sync()
{
    check(clFinish(impl_->queue), "clFinish");
}

double Gemm::gpuTime(uint32_t iters)
{
    auto& s = *impl_;
    double ns = 0.0;
    for (uint32_t i = 0; i < iters; ++i)
    {
        // One run at a time, as vAi's gpuTime() does.
        cl_event e = nullptr;
        s.submit(params_, s.profQueue, &e);
        check(clWaitForEvents(1, &e), "clWaitForEvents");

        // Kernel start to end.
        cl_ulong t0 = 0, t1 = 0;
        clGetEventProfilingInfo(e, CL_PROFILING_COMMAND_START, sizeof(t0), &t0, nullptr);
        clGetEventProfilingInfo(e, CL_PROFILING_COMMAND_END, sizeof(t1), &t1, nullptr);
        clReleaseEvent(e);
        ns += double(t1 - t0);
    }
    return ns / 1e6 / iters;
}

std::vector<float> Gemm::download()
{
    auto& s = *impl_;
    std::vector<uint16_t> h(size_t(s.Mp) * s.Np);
    check(clEnqueueReadBuffer(s.queue, s.C, CL_TRUE, 0, h.size() * sizeof(uint16_t), h.data(), 0, nullptr, nullptr),
          "clEnqueueReadBuffer");

    std::vector<float> out(size_t(s.shape.M) * s.shape.N);   // drop the padding
    for (uint32_t r = 0; r < s.shape.M; ++r)
        for (uint32_t c = 0; c < s.shape.N; ++c)
            out[size_t(r) * s.shape.N + c] = fp16ToFp32(h[size_t(r) * s.Np + c]);
    return out;
}

void Gemm::release()
{
    auto& s = *impl_;
    for (cl_mem* m : { &s.A, &s.B, &s.C })
    {
        if (*m)
            clReleaseMemObject(*m);
        *m = nullptr;
    }
    s.kernel = nullptr;
}

}   // namespace gemm::opencl
