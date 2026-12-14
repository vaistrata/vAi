/*=============================================================================
  Task         GEMM benchmark across Intel GPU stacks: vAi (XVE / XMX shaders),
               oneDNN, oneMKL, OpenVINO, SYCL (DPC++). Each backend is
               gemm::<backend>::Gemm (gemm/gemm.h); one CMake did not find is
               left out.
=============================================================================*/

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>
#include "common.h"
#include "shapes.h"

#include "gemm/gemm.h"
#include "gemm/vAi/gemm.h"
#ifdef GEMM_WITH_ONEDNN
#include "gemm/oneDNN/gemm.h"
#endif
#ifdef GEMM_WITH_ONEMKL
#include "gemm/oneMKL/gemm.h"
#endif
#ifdef GEMM_WITH_OPENVINO
#include "gemm/openVINO/gemm.h"
#endif
#ifdef GEMM_WITH_DPCPP
#include "gemm/DPCPP/gemm.h"
#endif
#ifdef GEMM_WITH_OPENCL
#include "gemm/openCL/gemm.h"
#endif

using gemm::BenchOptions;
using gemm::Dtype;
using gemm::GemmResult;
using gemm::GemmShape;

namespace {

struct DtypePair
{
    Dtype data;
    Dtype acc;   // accumulator, where the vendor lets it be chosen
};

constexpr DtypePair Dtype_list[] =
{
    //{ Dtype::FP16, Dtype::FP16 },
    // [debug] one dtype only
    { Dtype::FP16, Dtype::FP32 },
};

// Model whose GEMMs run: shapes::gpt2, llama3, gemma3_1B, gemma3_4B, paligemma, pi0, pi05, all
// [debug] one shape only: GPT-2 124M QKV
const std::vector<NK>& NK_list = shapes::all;
// const std::vector<NK>& NK_list = shapes::pi05;
// const std::vector<NK> NK_list = { { 2304, 768 } };

// M, the token count:
// 1: decode / lm head
// 51: pi0 suffix (state + 50 actions)
// 51: pi0 suffix (state + 50 actions)
// 256: one 224 x 224 image (16 x 16 patches)
// 512: Gemma 3 prefill chunk
// 768: pi0 / pi0.5 three cameras
// 4096: one Gemma 3 896 x 896 image (64 x 64 patches)
// [debug] one M only
constexpr uint32_t M_list[] = { 1, 10, 16, 32, 48, 50, 51, 64, 128, 256, 512, 768, 1024, 2048, 4096};
// constexpr uint32_t M_list[] = { 64 };

// [debug] run the kernel once, no warmup, so a breakpoint is hit once
constexpr BenchOptions kBench = { .warmup = 5, .iters = 20 };

// GEMM_DUMP_DIR: writes C [M, N] (fp32, row-major, as download() returns it) to
// <dir>/<backend>_<M>_<N>_<K>.bin, spaces in the backend name as '_', so two runs
// (e.g. two drivers) can be compared bit for bit.
void dumpC(const char* dir, const std::string& backend, const GemmShape& s, const std::vector<float>& C)
{
    std::string name = backend;
    std::replace(name.begin(), name.end(), ' ', '_');
    const std::string path = std::string(dir) + "/" + name + "_" + std::to_string(s.M) + "_" + std::to_string(s.N) +
                             "_" + std::to_string(s.K) + ".bin";
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f)
    {
        fprintf(stderr, "GEMM_DUMP_DIR: cannot write %s\n", path.c_str());
        return;
    }
    std::fwrite(C.data(), sizeof(float), C.size(), f);
    std::fclose(f);
}

}   // namespace

int main()
{
    std::vector<std::unique_ptr<gemm::Gemm>> gemms;

    // vAi: one instance per shader; add more instances to compare tilings.
    // [debug] XMX only
    // gemms.push_back(std::make_unique<gemm::vai::Gemm>(gemm::vai::XveParams{ .wgX = 16, .wgY = 16, .tm = 4, .tn = 4, .bk = 16 }));
    // SIMD16 like DPC++ XMX below (joint_matrix on Xe2/Xe3 is sub-group 16 only), and
    // SIMD32, which ANV picks for cooperative matrix when the app leaves the size open.
    // colB: B [N, K] column-major (2D block transpose); rowB: B [K, N] row-major (2D block VNNI).
    // [debug] naive (unpadded strides) only; the tiled XMX shaders pad N and K.
    // for (uint32_t sg : { 16u, 32u })
    //     for (bool rowMajorB : { false, true })
    //         gemms.push_back(std::make_unique<gemm::vai::Gemm>(gemm::vai::XmxParams{
    //             .sgRows = 2, .sgCols = 2, .rm = 2, .rn = 2, .subgroupSize = sg, .rowMajorB = rowMajorB }));
    for (uint32_t sg : { 16u, 32u })
        for (bool rowMajorB : { false, true })
            gemms.push_back(std::make_unique<gemm::vai::Gemm>(
                gemm::vai::XmxNaiveParams{ .subgroupSize = sg, .rowMajorB = rowMajorB }));
#ifdef GEMM_WITH_DPCPP
    // gemms.push_back(std::make_unique<gemm::dpcpp::Gemm>(gemm::dpcpp::SlmParams{ .wgM = 16, .wgN = 16, .bk = 16 }));
    // Same tiling as vAi-XMX: the difference is the compiler (IGC vs Mesa).
    gemms.push_back(std::make_unique<gemm::dpcpp::Gemm>(gemm::dpcpp::XmxParams{ .sgRows = 2, .sgCols = 2, .rm = 2, .rn = 2 }));
#endif
#ifdef GEMM_WITH_OPENCL
    // Same tiling again, OpenCL C on IGC with explicit DPAS + 2D block loads.
    gemms.push_back(std::make_unique<gemm::opencl::Gemm>(gemm::opencl::XmxParams{ .sgRows = 2, .sgCols = 2, .rm = 2, .rn = 2 }));
#endif
#ifdef GEMM_WITH_ONEDNN
    gemms.push_back(std::make_unique<gemm::onednn::Gemm>());
#endif
    // [debug] oneMKL / OpenVINO off; they still take B as [K, N].
// #ifdef GEMM_WITH_ONEMKL
//     gemms.push_back(std::make_unique<gemm::onemkl::Gemm>());
// #endif
// #ifdef GEMM_WITH_OPENVINO
//     gemms.push_back(std::make_unique<gemm::openvino::Gemm>());
// #endif

    // GEMM_BACKENDS: comma-separated name prefixes to run (e.g. "vAi,oneDNN"); unset -> all.
    if (const char* only = std::getenv("GEMM_BACKENDS"); only && *only)
    {
        std::vector<std::string> prefixes;
        for (std::string list = only; !list.empty();)
        {
            const size_t comma = list.find(',');
            prefixes.push_back(list.substr(0, comma));
            list = comma == std::string::npos ? "" : list.substr(comma + 1);
        }
        std::erase_if(gemms, [&](const auto& g) {
            return std::none_of(prefixes.begin(), prefixes.end(),
                                [&](const std::string& p) { return g->name().starts_with(p); });
        });
    }

    std::vector<GemmShape> shapes;
    for (const DtypePair& dt : Dtype_list)
        for (const NK& nk : NK_list)
            for (uint32_t M : M_list)
                shapes.push_back({ .M = M, .N = nk.N, .K = nk.K, .dataDtype = dt.data, .accDtype = dt.acc });

    // GEMM_SHAPES: semicolon-separated "M,N,K" to run (e.g. "2048,128256,2048;1,2304,768"); unset -> all.
    if (const char* only = std::getenv("GEMM_SHAPES"); only && *only)
    {
        std::vector<std::array<uint32_t, 3>> keep;
        for (const char* p = only; *p;)
        {
            std::array<uint32_t, 3> mnk{};
            if (std::sscanf(p, "%u,%u,%u", &mnk[0], &mnk[1], &mnk[2]) == 3)
                keep.push_back(mnk);
            p = std::strchr(p, ';');
            if (!p)
                break;
            ++p;
        }
        std::erase_if(shapes, [&](const GemmShape& s) {
            return std::find(keep.begin(), keep.end(), std::array<uint32_t, 3>{ s.M, s.N, s.K }) == keep.end();
        });
    }

    // GEMM_WARMUP / GEMM_ITERS: warm-up and timed iterations per GEMM (default kBench).
    BenchOptions bench = kBench;
    if (const char* warmup = std::getenv("GEMM_WARMUP"); warmup && *warmup)
        bench.warmup = uint32_t(std::strtoul(warmup, nullptr, 10));
    if (const char* iters = std::getenv("GEMM_ITERS"); iters && *iters)
        bench.iters = uint32_t(std::strtoul(iters, nullptr, 10));

    const char* dumpDir = std::getenv("GEMM_DUMP_DIR");
    if (dumpDir && !*dumpDir)
        dumpDir = nullptr;

    printf("%-32s %6s %6s %6s %-5s %-5s %10s %10s %9s %9s\n", "vendor", "M", "N", "K", "data", "acc", "ms", "gpu ms",
           "TFLOPS", "relErr");

    // Separator between shapes, as wide as the header row.
    const std::string separator(32 + 1 + 6 + 1 + 6 + 1 + 6 + 1 + 5 + 1 + 5 + 1 + 10 + 1 + 10 + 1 + 9 + 1 + 9, '-');

    for (const GemmShape& shape : shapes)
    {
        printf("%s\n", separator.c_str());

        const auto A = randomMatrix(size_t(shape.M) * shape.K, 1);
        const auto B = randomMatrix(size_t(shape.N) * shape.K, 2);   // [N, K], nn.Linear weights

        for (auto& backend : gemms)
        {
            printf("%-32s %6u %6u %6u %-5s %-5s ", backend->name().c_str(), shape.M, shape.N, shape.K,
                   gemm::toString(shape.dataDtype), gemm::toString(shape.accDtype));

            if (!backend->supports(shape))
            {
                printf("%10s\n", "skip");
                continue;
            }

            const GemmResult r = backend->MatMul(shape, A, B, bench);
            if (dumpDir)
                dumpC(dumpDir, backend->name(), shape, r.C);
            // TFLOPS from the GPU time when there is one.
            const double ms = r.gpuMs > 0.0 ? r.gpuMs : r.ms;
            printf("%10.4f ", r.ms);
            if (r.gpuMs > 0.0)
                printf("%10.4f ", r.gpuMs);
            else
                printf("%10s ", "-");
            printf("%9.3f %9.2e\n", shape.flops() / (ms * 1e9), relError(shape, A, B, r.C));
            fflush(stdout);
        }
    }
    return 0;
}
