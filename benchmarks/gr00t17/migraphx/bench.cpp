#include "net.h"
#include "../common/vla-config.h"
#include "bench-utils.h"
#include <migraphx/version.h>
#include <hip/hip_runtime_api.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <system_error>
#include <vector>

namespace gr00t17 = bench::gr00t17;


void usage(const char* argv0)
{
    fprintf(stderr, "usage: %s [bundle-dir] [--showActions] [--atol N] [--rtol N] [--warmup N] [--reps N]\n", argv0);
    fprintf(
        stderr, "  bundle-dir     the bundle to read, instead of %s\n", gr00t17::xdofConfig.dataDir().string().c_str());
    fprintf(stderr, "  --showActions  print the first five actions after the table\n");
    fprintf(
        stderr,
        "  --atol/--rtol  tolerances against %s (default: 0.002 / 0.001)\n",
        gr00t17::xdofConfig.referencePath().string().c_str());
    fprintf(stderr, "  --warmup/--reps  untimed and timed predictions (default: 3 / 20)\n");
}


bool checkHip(hipError_t result, const char* operation)
{
    if (result != hipSuccess)
    {
        fprintf(stderr, "error: %s: %s\n", operation, hipGetErrorString(result));
        return false;
    }
    return true;
}


struct HipStream
{
    hipStream_t handle{};
    HipStream() = default;
    ~HipStream()
    {
        if (handle)
            (void)hipStreamDestroy(handle);
    }
    HipStream(const HipStream&) = delete;
    HipStream& operator=(const HipStream&) = delete;
};


int main(int argc, char** argv)
{
    constexpr auto& config = gr00t17::xdofConfig;
    VLABenchOptions options;
    std::filesystem::path bundle;

    for (int i = 1; i < argc; ++i)
    {
        if (!strcmp(argv[i], "--showActions"))
        {
            options.showActions = true;
            continue;
        }
        if (!strcmp(argv[i], "--help"))
        {
            usage(argv[0]);
            return 0;
        }
        if (argv[i][0] != '-')
        {
            if (!bundle.empty())
            {
                fprintf(stderr, "error: only one bundle directory is allowed\n");
                usage(argv[0]);
                return 1;
            }
            bundle = argv[i];
            continue;
        }
        if (!strcmp(argv[i], "--atol") || !strcmp(argv[i], "--rtol"))
        {
            const char* key = argv[i];
            if (++i == argc)
            {
                fprintf(stderr, "error: %s needs a value\n", key);
                usage(argv[0]);
                return 1;
            }
            double tolerance = 0.0;
            if (!parseNumber(argv[i], tolerance) || tolerance < 0)
            {
                fprintf(stderr, "error: invalid tolerance for %s\n", key);
                usage(argv[0]);
                return 1;
            }
            (!strcmp(key, "--atol") ? options.atol : options.rtol) = tolerance;
            continue;
        }
        if (!strcmp(argv[i], "--warmup") || !strcmp(argv[i], "--reps"))
        {
            const char* key = argv[i];
            if (++i == argc)
            {
                fprintf(stderr, "error: %s needs a value\n", key);
                usage(argv[0]);
                return 1;
            }
            int count = 0;
            if (!parseInt(argv[i], count) || count < 1)
            {
                fprintf(stderr, "error: invalid count for %s\n", key);
                usage(argv[0]);
                return 1;
            }
            (!strcmp(key, "--warmup") ? options.nWarm : options.nReps) = count;
            continue;
        }
        fprintf(stderr, "error: unknown option: %s\n", argv[i]);
        usage(argv[0]);
        return 1;
    }
    if (bundle.empty())
        bundle = config.dataDir();

    int nDevices = 0;
    if (!checkHip(hipGetDeviceCount(&nDevices), "hipGetDeviceCount"))
        return 1;

    std::vector<std::string> gpuNames;
    for (int i = 0; i < nDevices; ++i)
    {
        hipDeviceProp_t props{};
        if (!checkHip(hipGetDeviceProperties(&props, i), "hipGetDeviceProperties"))
            return 1;
        gpuNames.push_back(std::string(props.name) + " (" + props.gcnArchName + ")");
    }

    if (gpuNames.empty())
    {
        fprintf(stderr, "error: no HIP device found\n");
        return 1;
    }

    const int device = pickGpu(gpuNames);
    if (!checkHip(hipSetDevice(device), "hipSetDevice"))
        return 1;
    int hipVersion = 0;
    if (!checkHip(hipRuntimeGetVersion(&hipVersion), "hipRuntimeGetVersion"))
        return 1;
    printf(
        "model: GR00T N1.7 %s, MIGraphX %d.%d, HIP %d\n"
        "device: HIP %d, %s\n"
        "precision: FP16 graphs (weights, activations, K/V cache); FP32 images, state, noise\n",
        config.checkpoint,
        MIGRAPHX_VERSION_MAJOR,
        MIGRAPHX_VERSION_MINOR,
        hipVersion,
        device,
        gpuNames[device].c_str());

    for (const char* name :
         { "prefill.fp16.onnx",
           "prefill.fp16.weights.bin",
           "prefill.fp16.weights.txt",
           "step.fp16.onnx",
           "step.fp16.weights.bin",
           "step.fp16.weights.txt" })
    {
        std::error_code status;
        if (!std::filesystem::is_regular_file(bundle / name, status))
        {
            fprintf(
                stderr, "error: missing %s, run benchmarks/gr00t17/migraphx/export-onnx.py\n", (bundle / name).c_str());
            return 1;
        }
    }
    printf("bundle: %s\n", bundle.c_str());
    fflush(stdout);

    const gr00t17::Inputs inputs = gr00t17::prepareInputs(config);

    HipStream stream;
    if (!checkHip(hipStreamCreateWithFlags(&stream.handle, hipStreamNonBlocking), "hipStreamCreateWithFlags"))
        return 1;
    gr00t17::Runtime runtime(bundle, config, inputs, stream.handle);
    const char* noMlir = std::getenv("MIGRAPHX_DISABLE_MLIR");
    const char* gemmProvider = std::getenv("MIGRAPHX_SET_GEMM_PROVIDER");
    printf(
        "gemm: MIGRAPHX_DISABLE_MLIR=%s, MIGRAPHX_SET_GEMM_PROVIDER=%s\n",
        noMlir ? noMlir : "unset",
        gemmProvider ? gemmProvider : "unset");

    std::vector<float> nextAction(config.actionCount());
    auto predict = [&] { runtime.predict(inputs.noise.data(), nextAction.data()); };
    predict();
    runtime.checkBindings();

    gr00t17::printVlaConfig(config, inputs);
    options.referencePath = config.referencePath().string();
    options.denoiseSteps = config.denoiseSteps;
    options.checkedSteps = config.actionSteps;
    options.checkedDims = config.actionWidth;
    auto actions = [&] { return (const float*)nextAction.data(); };

    return runVLABench(
        "MIGraphX",
        int(config.imageTokens()),
        int(inputs.tokens.size() - config.imageTokens()),
        options,
        config.actionChunk,
        gr00t17::Gr00tModel::actionDim,
        predict,
        actions,
        [&] { return runtime.gpuTimes(); });
}
