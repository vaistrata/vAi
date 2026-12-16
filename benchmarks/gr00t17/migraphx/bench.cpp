#include "net.h"
#include "../common/vla-config.h"
#include "bench-utils.h"
#include <migraphx/version.h>
#include <hip/hip_runtime_api.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <string>
#include <system_error>
#include <vector>

namespace gr00t17 = bench::gr00t17;


void usage(const char* argv0)
{
    const gr00t17::VlaConfig& config = gr00t17::vlaConfigs::libero10;
    fprintf(
        stderr,
        "usage: %s [bundle-dir] [--showActions] [--atol N] [--rtol N] [--warmup N] [--reps N] [--profile]\n"
        "  bundle-dir     the bundle to read, instead of %s\n"
        "  --showActions  print the first five actions after the table\n"
        "  --atol/--rtol  tolerances against %s (default: 0.002 / 0.001)\n"
        "  --warmup/--reps  untimed and timed predictions (default: 3 / 20)\n"
        "  --profile      repeat the predictions with HIP events for GPU phase times\n",
        argv0,
        config.dataDir().c_str(),
        config.referencePath().c_str());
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
    const gr00t17::VlaConfig& config = gr00t17::vlaConfigs::libero10;
    VLABenchOptions options;
    std::filesystem::path bundle;
    bool profile = false;

    for (int i = 1; i < argc; ++i)
    {
        if (!strcmp(argv[i], "--help"))
        {
            usage(argv[0]);
            return 0;
        }
        if (!strcmp(argv[i], "--profile"))
        {
            profile = true;
            continue;
        }
        if (!strcmp(argv[i], "--showActions"))
        {
            options.showActions = true;
            continue;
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
        const char* key = argv[i];
        const bool isCount = !strcmp(key, "--warmup") || !strcmp(key, "--reps");
        if (!isCount && strcmp(key, "--atol") && strcmp(key, "--rtol"))
        {
            fprintf(stderr, "error: unknown option: %s\n", argv[i]);
            usage(argv[0]);
            return 1;
        }
        if (++i == argc || !*argv[i] || !strncmp(argv[i], "--", 2))
        {
            fprintf(stderr, "error: %s needs a value\n", key);
            usage(argv[0]);
            return 1;
        }
        if (isCount)
        {
            int& count = !strcmp(key, "--warmup") ? options.nWarm : options.nReps;
            if (!parseInt(argv[i], count) || count < 1)
            {
                fprintf(stderr, "error: expected a positive count for %s\n", key);
                usage(argv[0]);
                return 1;
            }
        }
        else
        {
            double& tolerance = !strcmp(key, "--atol") ? options.atol : options.rtol;
            if (!parseNumber(argv[i], tolerance) || tolerance < 0)
            {
                fprintf(stderr, "error: invalid tolerance for %s\n", key);
                usage(argv[0]);
                return 1;
            }
        }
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

    try
    {
        const gr00t17::Inputs inputs = gr00t17::prepareInputs(config);

        HipStream stream;
        if (!checkHip(hipStreamCreateWithFlags(&stream.handle, hipStreamNonBlocking), "hipStreamCreateWithFlags"))
            return 1;
        gr00t17::Runtime runtime(bundle, inputs.tokens.size(), stream.handle);
        const char* noMlir = std::getenv("MIGRAPHX_DISABLE_MLIR");
        const char* gemmProvider = std::getenv("MIGRAPHX_SET_GEMM_PROVIDER");
        printf(
            "gemm: MIGRAPHX_DISABLE_MLIR=%s, MIGRAPHX_SET_GEMM_PROVIDER=%s\n",
            noMlir ? noMlir : "unset",
            gemmProvider ? gemmProvider : "unset");

        std::vector<float> nextAction(config.actionCount());
        auto predict = [&](gr00t17::StageEvents* events = nullptr) {
            runtime.predict(
                inputs.pixels.data(),
                inputs.tokens.data(),
                inputs.state.data(),
                inputs.noise.data(),
                nextAction.data(),
                events);
        };
        predict();
        runtime.checkBindings();

        gr00t17::printVlaConfig(config, inputs);
        options.referencePath = config.referencePath().string();
        options.denoiseSteps = config.denoiseSteps;
        options.checkedSteps = config.actionSteps;
        options.checkedDims = config.actionWidth;
        auto actions = [&] { return (const float*)nextAction.data(); };

        const int status = runVLABench(
            "MIGraphX",
            int(config.imageTokens()),
            int(inputs.tokens.size() - config.imageTokens()),
            options,
            config.actionChunk,
            gr00t17::Gr00tModel::actionDim,
            predict,
            actions);

        if (status == 0 && profile)
        {
            gr00t17::StageEvents events;
            std::vector<double> prefill, denoise;
            for (int i = 0; i < options.nReps; ++i)
            {
                predict(&events);
                if (!allFinite(nextAction.data(), nextAction.size()))
                {
                    fprintf(stderr, "error: non-finite action chunk during profiling\n");
                    return 1;
                }
                prefill.push_back(gr00t17::StageEvents::elapsed(events.start, events.prefilled));
                denoise.push_back(gr00t17::StageEvents::elapsed(events.prefilled, events.done));
            }
            const auto prefillStats = stats(prefill);
            const auto denoiseStats = stats(denoise);
            printf(
                "GPU (ms, separate pass): prefill %.3f ± %.3f, denoise x%u %.3f ± %.3f\n",
                prefillStats.mean,
                prefillStats.sd,
                config.denoiseSteps,
                denoiseStats.mean,
                denoiseStats.sd);
        }
        return status;
    }
    catch (const std::exception& e)
    {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
