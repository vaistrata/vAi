#ifndef BENCHMARKS_GR00T17_MIGRAPHX_NET_H
#define BENCHMARKS_GR00T17_MIGRAPHX_NET_H

#include "../common/vla-config.h"
#include "bench-utils.h"
#include "hip-timer.h"
#include <migraphx/migraphx.hpp>
#include <hip/hip_runtime_api.h>
#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#ifndef MIGRAPHX_GPU_HIP_FLAGS_DEFAULT
    #define MIGRAPHX_GPU_HIP_FLAGS_DEFAULT ""
#endif
#ifndef MIGRAPHX_GEMM_PROVIDER_DEFAULT
    #define MIGRAPHX_GEMM_PROVIDER_DEFAULT "mlir"
#endif

namespace bench::gr00t17 {

struct DeviceBuffer
{
    void* data = nullptr;
    explicit DeviceBuffer(size_t bytes) { hipCheck(hipMalloc(&data, bytes), "hipMalloc"); }
    ~DeviceBuffer()
    {
        if (data)
            (void)hipFree(data);
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};


namespace detail {

inline void requireShape(const migraphx::shape& actual, const migraphx::shape& expected, const std::string& name)
{
    if (actual.dynamic() || !actual.standard() || actual.type() != expected.type() ||
        actual.lengths() != expected.lengths() || actual.bytes() != expected.bytes())
        throw std::runtime_error("unexpected type or packed shape: " + name);
}


inline std::optional<size_t> outputIndex(const std::string& name)
{
    std::string_view suffix;
    if (name.starts_with("#output_"))
        suffix = std::string_view(name).substr(8);
    else if (name.starts_with("main:#output_"))
        suffix = std::string_view(name).substr(13);
    else
        return std::nullopt;
    // MIGraphX 2.18 also uses names such as main:#output_:00035.
    if (suffix.starts_with(':'))
        suffix.remove_prefix(1);
    size_t index = 0;
    const auto [end, error] = std::from_chars(suffix.data(), suffix.data() + suffix.size(), index);
    if (error != std::errc{} || end != suffix.data() + suffix.size())
        throw std::runtime_error("invalid explicit output parameter: " + name);
    return index;
}


// MIGraphX's parameter names are not ordered. Bind explicit outputs by their numeric
// graph index so that #output_10 cannot be mistaken for the third output.
inline std::vector<std::string> validateContract(
    const migraphx::program& program, const std::map<std::string, migraphx::shape>& expectedInputs,
    const std::vector<migraphx::shape>& expectedOutputs, const std::string& tag)
{
    const auto outputs = program.get_output_shapes();
    if (outputs.size() != expectedOutputs.size())
        throw std::runtime_error(tag + ": unexpected output count");
    for (size_t index = 0; index < outputs.size(); ++index)
        requireShape(outputs[index], expectedOutputs[index], tag + " output " + std::to_string(index));

    const auto parameters = program.get_parameter_shapes();
    std::vector<std::string> outputNames(expectedOutputs.size());
    size_t inputCount = 0;
    for (const char* rawName : parameters.names())
    {
        const std::string name = rawName;
        const auto shape = parameters[rawName];
        if (const auto index = outputIndex(name))
        {
            if (*index >= expectedOutputs.size() || !outputNames[*index].empty())
                throw std::runtime_error(tag + ": invalid or duplicate output parameter " + name);
            requireShape(shape, expectedOutputs[*index], tag + " parameter " + name);
            outputNames[*index] = name;
        }
        else
        {
            const auto expected = expectedInputs.find(name);
            if (expected == expectedInputs.end())
                throw std::runtime_error(tag + ": unexpected input " + name);
            requireShape(shape, expected->second, tag + " input " + name);
            ++inputCount;
        }
    }
    if (inputCount != expectedInputs.size() ||
        std::any_of(outputNames.begin(), outputNames.end(), [](const auto& name) { return name.empty(); }))
        throw std::runtime_error(tag + ": missing input or explicit output parameter");
    return outputNames;
}


inline migraphx::program compileGraph(const std::filesystem::path& path, const char* tag)
{
    const char* flags = MIGRAPHX_GPU_HIP_FLAGS_DEFAULT;
    if (flags[0] && !std::getenv("MIGRAPHX_GPU_HIP_FLAGS"))
        setenv("MIGRAPHX_GPU_HIP_FLAGS", flags, 0);
    const bool mlir = std::string_view(MIGRAPHX_GEMM_PROVIDER_DEFAULT) != "hipblaslt";
    setenv("MIGRAPHX_DISABLE_MLIR", mlir ? "0" : "1", 0);
    setenv("MIGRAPHX_SET_GEMM_PROVIDER", "hipblaslt", 0);

    printf("%s ONNX parsing: starting\n", tag);
    fflush(stdout);
    const double parseStart = nowSec();
    migraphx::onnx_options onnxOptions;
    auto program = migraphx::parse_onnx(path.string().c_str(), onnxOptions);
    printf("%s ONNX parsing: completed in %.1f s\n", tag, nowSec() - parseStart);
    printf("%s GPU compilation: starting (untimed)\n", tag);
    fflush(stdout);
    const double gpuCompileStart = nowSec();
    migraphx::compile_options compileOptions;
    compileOptions.set_offload_copy(false);
    program.compile(migraphx::target("gpu"), compileOptions);
    printf("%s GPU compilation: completed in %.1f s\n", tag, nowSec() - gpuCompileStart);
    fflush(stdout);
    return program;
}

}   // namespace detail

inline constexpr size_t stateDim = Gr00tModel::stateDim;
inline constexpr size_t horizon = xdofConfig.actionChunk;
inline constexpr size_t actionDim = Gr00tModel::actionDim;
inline constexpr size_t chunkSize = xdofConfig.actionCount();
inline constexpr size_t steps = xdofConfig.denoiseSteps;
inline constexpr size_t hidden = 1536;
inline constexpr size_t kvWidth = 8 * 2 * hidden;

class Graph
{
    using Shapes = std::map<std::string, migraphx::shape>;
    std::map<std::string, DeviceBuffer> weights_;
    std::vector<std::string> outputs_;
    migraphx::program program_;

public:
    Graph(const std::filesystem::path& bundle, const std::string& name, Shapes inputs,
          const std::vector<migraphx::shape>& outputs)
    {
        const auto path = bundle / (name + ".fp16.weights.bin");
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        std::ifstream index(bundle / (name + ".fp16.weights.txt"));
        if (!file || !index)
            throw std::runtime_error("missing " + name + " weights or index in " + bundle.string());

        std::vector<std::string> order;
        size_t total = 0;
        std::string key;
        while (index >> key)
        {
            size_t rows, cols;
            if (!(index >> rows >> cols) || !rows || !cols || rows > 151936 || cols > kvWidth ||
                key != name + "w" + std::to_string(inputs.size()) ||
                !inputs.emplace(key, migraphx::shape(migraphx_shape_half_type, { rows, cols })).second)
                throw std::runtime_error("invalid weight entry " + key);
            total += inputs.at(key).bytes();
            order.push_back(key);
        }
        if (!index.eof() || order.empty() || file.tellg() != std::streamoff(total))
            throw std::runtime_error("incomplete weight index or wrong size for " + path.string());

        program_ = detail::compileGraph(bundle / (name + ".fp16.onnx"), name.c_str());
        outputs_ = detail::validateContract(program_, inputs, outputs, name);
        file.seekg(0);
        std::vector<char> staging(4 * 1024 * 1024);
        for (const auto& parameter : order)
        {
            const size_t bytes = inputs.at(parameter).bytes();
            auto& buffer = weights_.try_emplace(parameter, bytes).first->second;
            for (size_t offset = 0; offset < bytes; offset += staging.size())
            {
                const size_t count = std::min(bytes - offset, staging.size());
                if (!file.read(staging.data(), std::streamsize(count)))
                    throw std::runtime_error("cannot read " + parameter + " in " + path.string());
                hipCheck(
                    hipMemcpy(static_cast<char*>(buffer.data) + offset, staging.data(), count, hipMemcpyHostToDevice),
                    "upload weights");
            }
        }
    }

    migraphx::program_parameters bind(
        const std::map<std::string, void*>& inputs, const std::vector<void*>& outputs) const
    {
        const auto shapes = program_.get_parameter_shapes();
        migraphx::program_parameters parameters;
        auto add = [&](const std::string& name, void* data) {
            parameters.add(name.c_str(), migraphx::argument(shapes[name.c_str()], data));
        };
        for (const auto& [name, weight] : weights_)
            add(name, weight.data);
        for (const auto& [name, data] : inputs)
            add(name, data);
        for (size_t i = 0; i < outputs_.size(); ++i)
            add(outputs_[i], outputs.at(i));
        return parameters;
    }

    migraphx::arguments run(const migraphx::program_parameters& parameters, hipStream_t stream) const
    {
        return program_.run_async(parameters, stream);
    }
};

class Runtime
{
    hipStream_t stream_;
    HipTimer timer_;
    const size_t imageTokens_;
    DeviceBuffer images_, tokens_, state_{ stateDim * sizeof(float) };
    DeviceBuffer textKv_, imageKv_{ imageTokens_ * kvWidth * 2 }, encoded_{ hidden * 2 };
    DeviceBuffer action_{ chunkSize * sizeof(float) }, scratch_{ chunkSize * sizeof(float) };
    DeviceBuffer timesteps_{ steps * sizeof(int32_t) };
    Graph prefill_, step_;
    migraphx::program_parameters prefillArgs_;
    std::array<migraphx::program_parameters, steps> stepArgs_;
    std::optional<migraphx::arguments> prefillResult_;
    std::array<std::optional<migraphx::arguments>, steps> stepResults_;

    void* actions(size_t i) const { return i % 2 ? scratch_.data : action_.data; }

public:
    Runtime(const std::filesystem::path& bundle, const VlaConfig& config, const Inputs& inputs, hipStream_t stream)
    : stream_(stream)
    , imageTokens_(config.imageTokens())
    , images_(config.pixelCount() * sizeof(float))
    , tokens_(inputs.tokens.size() * sizeof(int32_t))
    , textKv_((inputs.tokens.size() - imageTokens_) * kvWidth * 2)
    , prefill_(
          bundle, "prefill",
          { { "images",
              { migraphx_shape_float_type,
                { config.frames, Gr00tModel::imageChannels, config.imageHeight, config.imageWidth } } },
            { "tokens", { migraphx_shape_int32_type, { inputs.tokens.size() } } },
            { "state", { migraphx_shape_float_type, { 1, stateDim } } } },
          { { migraphx_shape_half_type, { inputs.tokens.size() - imageTokens_, kvWidth } },
            { migraphx_shape_half_type, { imageTokens_, kvWidth } },
            { migraphx_shape_half_type, { 1, hidden } } })
    , step_(
          bundle, "step",
          { { "noise", { migraphx_shape_float_type, { horizon, actionDim } } },
            { "text", { migraphx_shape_half_type, { inputs.tokens.size() - imageTokens_, kvWidth } } },
            { "image", { migraphx_shape_half_type, { imageTokens_, kvWidth } } },
            { "encoded", { migraphx_shape_half_type, { 1, hidden } } },
            { "t", { migraphx_shape_int32_type, { 1 } } } },
          { { migraphx_shape_float_type, { horizon, actionDim } } })
    {
        hipCheck(
            hipMemcpy(images_.data, inputs.pixels.data(), config.pixelCount() * sizeof(float), hipMemcpyHostToDevice),
            "upload images");
        hipCheck(
            hipMemcpy(
                tokens_.data, inputs.tokens.data(), inputs.tokens.size() * sizeof(int32_t), hipMemcpyHostToDevice),
            "upload tokens");
        hipCheck(
            hipMemcpy(state_.data, inputs.state.data(), stateDim * sizeof(float), hipMemcpyHostToDevice),
            "upload state");
        prefillArgs_ = prefill_.bind(
            { { "images", images_.data }, { "tokens", tokens_.data }, { "state", state_.data } },
            { textKv_.data, imageKv_.data, encoded_.data });
        auto* t = static_cast<int32_t*>(timesteps_.data);
        for (int32_t i = 0; i < int32_t(steps); ++i)
        {
            hipCheck(hipMemcpy(t + i, &i, sizeof(i), hipMemcpyHostToDevice), "upload timestep");
            stepArgs_[i] = step_.bind(
                { { "noise", actions(i) },
                  { "text", textKv_.data },
                  { "image", imageKv_.data },
                  { "encoded", encoded_.data },
                  { "t", t + i } },
                { actions(i + 1) });
        }
    }

    ~Runtime() { (void)hipStreamSynchronize(stream_); }

    VLAStageTimes gpuTimes() const { return timer_.elapsed(); }

    void predict(const float* noise, float* out)
    {
        hipCheck(
            hipMemcpyAsync(action_.data, noise, chunkSize * sizeof(float), hipMemcpyHostToDevice, stream_),
            "upload noise");
        timer_.start(stream_);
        prefillResult_ = prefill_.run(prefillArgs_, stream_);
        timer_.prefilled(stream_);
        for (size_t i = 0; i < steps; ++i)
            stepResults_[i] = step_.run(stepArgs_[i], stream_);
        timer_.done(stream_);
        hipCheck(
            hipMemcpyAsync(out, actions(steps), chunkSize * sizeof(float), hipMemcpyDeviceToHost, stream_),
            "download actions");
        hipCheck(hipStreamSynchronize(stream_), "finish prediction");
    }

    void checkBindings() const
    {
        const std::array<void*, 3> outputs{ textKv_.data, imageKv_.data, encoded_.data };
        for (size_t i = 0; i < outputs.size(); ++i)
            if ((*prefillResult_)[i].data() != outputs[i])
                throw std::runtime_error("unexpected prefill output binding");
        for (size_t i = 0; i < steps; ++i)
            if ((*stepResults_[i])[0].data() != actions(i + 1))
                throw std::runtime_error("unexpected denoise output binding");
    }
};

}   // namespace bench::gr00t17

#endif   // BENCHMARKS_GR00T17_MIGRAPHX_NET_H
