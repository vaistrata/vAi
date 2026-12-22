#ifndef BENCHMARKS_COMMON_BENCH_UTILS_H
#define BENCHMARKS_COMMON_BENCH_UTILS_H

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <type_traits>
#include <vector>


/////////////////////////////////////////////////////////////////////////////////////////
// Common
/////////////////////////////////////////////////////////////////////////////////////////
inline double nowSec()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}


// A whole decimal integer, blanks around it allowed: "12" and " 12 " parse, "12x" and "" do not.
// value is left as it was when the text does not parse.
inline bool parseInt(const char* text, int& value)
{
    char* end = nullptr;
    errno = 0;
    const long parsed = std::strtol(text, &end, 10);
    if (end == text || errno == ERANGE || parsed < INT_MIN || parsed > INT_MAX)
        return false;
    while (std::isspace((unsigned char)*end))
        ++end;
    if (*end != '\0')
        return false;
    value = (int)parsed;
    return true;
}


// A whole finite decimal number, blanks around it allowed, as parseInt.
inline bool parseNumber(const char* text, double& value)
{
    char* end = nullptr;
    errno = 0;
    const double parsed = std::strtod(text, &end);
    if (end == text || errno == ERANGE || !std::isfinite(parsed))
        return false;
    while (std::isspace((unsigned char)*end))
        ++end;
    if (*end != '\0')
        return false;
    value = parsed;
    return true;
}


// One of the GPUs a framework lists, picked from stdin the way eva's selector does for the
// vAi benches: EOF keeps the first, anything else invalid asks again.
inline int pickGpu(const std::vector<std::string>& names)
{
    if (names.empty())
        return 0;

    printf("**************************************************************\n");
    printf("Detected %zu GPUs:\n", names.size());
    for (size_t i = 0; i < names.size(); ++i)
        printf("[GPU %zu] %s\n", i, names[i].c_str());
    fflush(stdout);

    int selected = 0;
    std::string line;
    while (names.size() > 1)
    {
        printf("Select a GPU (0-%zu): ", names.size() - 1);
        fflush(stdout);
        if (!std::getline(std::cin, line))
        {
            selected = 0;
            printf("\n");
            break;
        }
        if (parseInt(line.c_str(), selected) && 0 <= selected && selected < (int)names.size())
            break;
        fprintf(stderr, "Invalid selection! Please select again.\n");
    }
    printf("[GPU %d] is Selected.\n", selected);
    printf("**************************************************************\n\n");
    fflush(stdout);
    return selected;
}


// Mean and sample standard deviation of the per-sample values, as llama-bench reports them.
struct Stats
{
    double mean, sd;
};

inline Stats stats(const std::vector<double>& v)
{
    const size_t n = v.size();

    double mean = 0.0;
    for (double x : v)
        mean += x;
    mean /= n;

    double var = 0.0;
    for (double x : v)
        var += (x - mean) * (x - mean);
    var = n > 1 ? var / (n - 1) : 0.0;

    return { mean, std::sqrt(var) };
}


// A row whose SD exceeds this share of its mean is flagged: a sample ran slow, from a
// clock or power state change or another process on the GPU, so the mean is not the
// GPU's steady rate.
inline constexpr double spreadLimit = 0.10;


template <typename Fn>
bool invokeBench(Fn& fn)
{
    if constexpr (std::is_void_v<std::invoke_result_t<Fn&>>)
    {
        fn();
        return true;
    }
    else
        return bool(fn());
}


// A reference output: count little-endian FP32 values. Empty when the file is absent; a
// file of another size ends the bench, since it belongs to another export.
inline std::vector<float> readReference(const std::string& path, size_t count)
{
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file)
        return {};
    if (size_t(file.tellg()) != count * sizeof(float))
    {
        fprintf(
            stderr,
            "error: %s holds %lld bytes, expected %zu\n",
            path.c_str(),
            (long long)file.tellg(),
            count * sizeof(float));
        exit(1);
    }
    std::vector<float> values(count);
    file.seekg(0);
    file.read((char*)values.data(), std::streamsize(count * sizeof(float)));
    if (!file)
    {
        fprintf(stderr, "error: cannot read %s\n", path.c_str());
        exit(1);
    }
    return values;
}


struct ReferenceCheck
{
    double maxAbs = 0.0;
    size_t maxMismatches = 0;
    size_t checkedPerPrediction = 0;
};


inline bool allFinite(const float* values, size_t count)
{
    for (size_t i = 0; i < count; ++i)
        if (!std::isfinite(values[i]))
            return false;
    return true;
}


/////////////////////////////////////////////////////////////////////////////////////////
// LLM
/////////////////////////////////////////////////////////////////////////////////////////
// LLM: one row per prompt length, in tokens.
inline void printLLMHeader(int nGen, int nReps, int nPPReps)
{
    printf("\n decode %d tokens, %d reps · prefill %d reps · mean ± SD\n", nGen, nReps, nPPReps);
    printf(" %7s  %-10s  %21s  %18s\n", "prompt", "framework", "prefill (t/s)", "decode (t/s)");
    printf("───────────────────────────────────────────────────────────────\n");
}


inline constexpr double llmSpreadLimit = spreadLimit;


inline void printLLMRow(
    const char* framework, int nPrompt, const std::vector<double>& ppTps, const std::vector<double>& tgTps)
{
    const Stats pp = stats(ppTps);
    const Stats tg = stats(tgTps);

    printf(" %7d  %-10s  %11.2f ± %-7.2f  %9.2f ± %-6.2f\n", nPrompt, framework, pp.mean, pp.sd, tg.mean, tg.sd);

    auto flag = [](const char* phase, const Stats& s) {
        if (s.sd > llmSpreadLimit * s.mean)
            printf(
                "          warning: %s SD is %.0f%% of the mean; a sample ran slow, rerun this row\n",
                phase,
                100.0 * s.sd / s.mean);
    };
    flag("prefill", pp);
    flag("decode", tg);
    fflush(stdout);
}


/////////////////////////////////////////////////////////////////////////////////////////
// VLA
/////////////////////////////////////////////////////////////////////////////////////////
// VLA: one row per prompt, its image and text tokens apart ("512 + 18"), in milliseconds per
// prediction (one action chunk of actionChunk actions, after denoiseSteps steps).
inline void printVLAHeader(int nWarm, int nReps, unsigned denoiseSteps, unsigned actionChunk, bool gpu = false)
{
    printf(
        "\n %d warmup, %d reps, %u denoise steps, action chunk %u, ms per prediction, mean ± SD\n",
        nWarm,
        nReps,
        denoiseSteps,
        actionChunk);
    printf(
        " %12s  %-18s  %18s  %9s  %9s  %s\n",
        "image + text",
        "framework",
        gpu ? "GPU inference (ms)" : "latency (ms)",
        "min (ms)",
        "max error",
        "max outside tolerance per prediction");
    printf("──────────────────────────────────────────────────────────────────────────────────────────\n");
    fflush(stdout);
}


inline void printVLARow(
    const char* framework, int nImage, int nText, const std::vector<double>& latencyMs, const ReferenceCheck& check)
{
    const Stats s = stats(latencyMs);
    double minMs = latencyMs.empty() ? 0.0 : latencyMs[0];
    for (double x : latencyMs)
        minMs = std::fmin(minMs, x);

    char prompt[32];
    snprintf(prompt, sizeof(prompt), "%d + %d", nImage, nText);
    char error[32] = "-";
    char outside[48] = "unverified";
    if (check.checkedPerPrediction)
    {
        snprintf(error, sizeof(error), "%.3g", check.maxAbs);
        snprintf(outside, sizeof(outside), "%zu of %zu", check.maxMismatches, check.checkedPerPrediction);
    }
    printf(" %12s  %-18s  %9.2f ± %-6.2f  %9.2f  %9s  %s\n", prompt, framework, s.mean, s.sd, minMs, error, outside);
    if (s.sd > spreadLimit * s.mean)
        printf(
            "          warning: SD is %.0f%% of the mean; a sample ran slow, rerun this row\n", 100.0 * s.sd / s.mean);
    fflush(stdout);
}


// The first five actions, eight dimensions each, of a [horizon, dim] chunk.
inline void printActionChunk(const float* actions, unsigned horizon, unsigned dim)
{
    printf("\n=== Action chunk (%u steps x %u dims) ===\n", horizon, dim);
    for (unsigned s = 0; s < horizon && s < 5; ++s)
    {
        printf("  t%-2u ", s);
        for (unsigned d = 0; d < dim && d < 8; ++d)
            printf("% .4f ", actions[size_t(s) * dim + d]);
        printf("...\n");
    }
    printf("  ...\n");
}


struct VLABenchOptions
{
    int nWarm = 3;
    int nReps = 20;
    double atol = 2e-3;
    double rtol = 1e-3;
    bool showActions = false;
    std::string referencePath;   // checked when the file is there; the bench runs unverified without it
    unsigned denoiseSteps = 0;   // the workload's, shown in the table header
    unsigned checkedDims = 0;    // leading action dims compared with the reference (0: all)
    unsigned checkedSteps = 0;   // leading actions compared with the reference (0: all)
};

struct VLAStageTimes
{
    double prefillMs;
    double denoiseMs;
};


template <typename Predict, typename Actions, typename ReadTimes = std::nullptr_t>
int runVLABench(
    const char* framework, int nImage, int nText, const VLABenchOptions& options, unsigned horizon, unsigned dim,
    Predict&& predict, Actions&& actions, ReadTimes readTimes = nullptr)
{
    const size_t count = size_t(horizon) * dim;
    const auto reference = readReference(options.referencePath, count);
    const unsigned rows = options.checkedSteps && options.checkedSteps < horizon ? options.checkedSteps : horizon;
    const unsigned cols = options.checkedDims && options.checkedDims < dim ? options.checkedDims : dim;
    ReferenceCheck check;
    auto validate = [&](int rep) {
        const float* output = actions();
        if (!allFinite(output, count))
        {
            fprintf(stderr, "error: non-finite action chunk at prediction %d\n", rep);
            return false;
        }
        if (reference.empty())
            return true;

        size_t mismatches = 0;
        for (unsigned row = 0; row < rows; ++row)
            for (unsigned col = 0; col < cols; ++col)
            {
                const size_t i = size_t(row) * dim + col;
                const double expected = reference[i];
                const double diff = std::fabs(output[i] - expected);
                if (diff > options.atol + options.rtol * std::fabs(expected))
                    ++mismatches;
                check.maxAbs = std::fmax(check.maxAbs, diff);
            }
        check.maxMismatches = std::max(check.maxMismatches, mismatches);
        return true;
    };

    if (reference.empty())
        printf("accuracy: unverified, no %s\n", options.referencePath.c_str());
    else
    {
        if (!allFinite(reference.data(), count))
        {
            fprintf(stderr, "error: non-finite reference in %s\n", options.referencePath.c_str());
            return 1;
        }
        printf("reference: %s\n", options.referencePath.c_str());
        printf("accuracy checks: 1 before warmup and 1 after each measured prediction\n");
        printf("compared: first %u rows and %u columns per prediction\n", rows, cols);
        printf("tolerance: %g + %g * abs(reference)\n", options.atol, options.rtol);
        check.checkedPerPrediction = size_t(rows) * cols;
        if (!invokeBench(predict) || !validate(0))
            return 1;
    }

    constexpr bool gpu = !std::is_same_v<ReadTimes, std::nullptr_t>;
    printVLAHeader(options.nWarm, options.nReps, options.denoiseSteps, horizon, gpu);
    for (int i = 0; i < options.nWarm; ++i)
        if (!invokeBench(predict))
            return 1;

    std::vector<double> latencyMs, prefill, denoise;
    for (int rep = 0; rep < options.nReps; ++rep)
    {
        const double start = gpu ? 0.0 : nowSec();
        if (!invokeBench(predict))
            return 1;
        if constexpr (gpu)
        {
            const VLAStageTimes sample = readTimes();
            const double total = sample.prefillMs + sample.denoiseMs;
            if (!std::isfinite(total) || sample.prefillMs <= 0 || sample.denoiseMs <= 0)
            {
                fprintf(stderr, "error: invalid GPU stage times at repetition %d\n", rep + 1);
                return 1;
            }
            prefill.push_back(sample.prefillMs);
            denoise.push_back(sample.denoiseMs);
            latencyMs.push_back(total);
        }
        else
            latencyMs.push_back((nowSec() - start) * 1000.0);

        if (!validate(rep + 1))
            return 1;
    }
    printVLARow(framework, nImage, nText, latencyMs, check);
    if (!prefill.empty())
    {
        const auto p = stats(prefill);
        const auto d = stats(denoise);
        printf(
            "  GPU (ms): prefill %.3f ± %.3f, denoise x%u %.3f ± %.3f\n",
            p.mean,
            p.sd,
            options.denoiseSteps,
            d.mean,
            d.sd);
    }
    if (options.showActions)
        printActionChunk(actions(), horizon, dim);

    return 0;
}

#endif   // BENCHMARKS_COMMON_BENCH_UTILS_H
