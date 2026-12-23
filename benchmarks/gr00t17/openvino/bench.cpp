// GR00T N1.7 on OpenVINO: the bundle scripts/export-openvino.py writes from Isaac-GR00T's model,
// a prefill and one denoise step as FP16 IR, run as vAi runs its two nets.
//
// One prediction uploads the frames, the prompt and the state, runs the prefill once and the
// step denoiseSteps times, and reads the action chunk back. On a GPU the prefill's outputs (the
// DiT's cross-attention K/V and the state features) and the actions between steps stay in
// device memory, shared by the two compiled models; only the inputs go up and the chunk comes
// back, as with vAi.

#include "../common/vla-config.h"
#include "bench-utils.h"
#include <openvino/openvino.hpp>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace common = bench::gr00t17;
namespace fs = std::filesystem;


// What export-openvino.py writes to config.txt: 0 for what the graphs take any size of.
struct BundleConfig
{
    static constexpr int version = 1;

    std::string embodiment;
    uint32_t frames = 0, height = 0, width = 0;
    uint32_t actionChunk = 0, denoiseSteps = 0;
    uint32_t actionDim = 0, stateDim = 0;
    std::vector<int> tokens;   // the prompt a static bundle's constant layout was built for
};


BundleConfig readBundleConfig(const fs::path& bundle)
{
    std::ifstream file(bundle / "config.txt");
    int version = 0;
    if (!(file >> version))
        throw std::runtime_error(
            "no GR00T N1.7 OpenVINO bundle in " + bundle.string() +
            "; export one with benchmarks/gr00t17/scripts/export-openvino.py (see benchmarks/gr00t17/README.md)");
    if (version != BundleConfig::version)
        throw std::runtime_error(
            "bundle config v" + std::to_string(version) + " in " + bundle.string() + ", this bench reads v" +
            std::to_string(BundleConfig::version) + "; export it again");

    BundleConfig config;
    size_t tokenCount = 0;
    if (!(file >> config.embodiment >> config.frames >> config.height >> config.width >> config.actionChunk >>
          config.denoiseSteps >> config.actionDim >> config.stateDim >> tokenCount))
        throw std::runtime_error("invalid bundle config in " + bundle.string());
    config.tokens.resize(tokenCount);
    for (int& token : config.tokens)
        if (!(file >> token))
            throw std::runtime_error("the bundle config in " + bundle.string() + " is cut short");
    std::string extra;
    if (file >> extra)
        throw std::runtime_error("unexpected fields in the bundle config in " + bundle.string());
    return config;
}


// The bundle takes the configuration the bench runs: its shapes are the bench's, or open, and so
// is its prompt.
bool matches(const BundleConfig& bundle, const common::VlaConfig& config, const common::Inputs& inputs)
{
    const auto& emb = config.emb();
    struct Field
    {
        const char* name;
        uint64_t bundle, bench;
    };
    const Field fields[] = {
        { "frames", bundle.frames, emb.frameCount() },
        { "image height", bundle.height, inputs.height },
        { "image width", bundle.width, inputs.width },
        { "action chunk", bundle.actionChunk, config.actionChunk },
        { "denoise steps", bundle.denoiseSteps, config.denoiseSteps },
        { "action dim", bundle.actionDim, common::Gr00tModel::actionDim },
        { "state dim", bundle.stateDim, common::Gr00tModel::stateDim },
        { "prompt tokens", bundle.tokens.size(), inputs.tokens.size() },
    };

    bool ok = bundle.embodiment == config.embodiment;
    if (!ok)
        fprintf(stderr, "error: the bundle is for %s, the bench runs %s\n", bundle.embodiment.c_str(), config.embodiment);
    for (const Field& f : fields)
        if (f.bundle != 0 && f.bundle != f.bench)
        {
            fprintf(
                stderr,
                "error: the bundle's %s is %llu, the bench's %llu\n",
                f.name,
                (unsigned long long)f.bundle,
                (unsigned long long)f.bench);
            ok = false;
        }
    if (ok && !bundle.tokens.empty() && bundle.tokens != inputs.tokens)
    {
        // vAi's tokenizer and chat template against Isaac-GR00T's processor: the graphs bake
        // this prompt's layout, and both benches must run the same prompt.
        size_t i = 0;
        while (bundle.tokens[i] == inputs.tokens[i])
            ++i;
        fprintf(
            stderr,
            "error: the prompt differs from the one the bundle was exported with, from token %zu (%d here, %d "
            "there)\n",
            i,
            inputs.tokens[i],
            bundle.tokens[i]);
        ok = false;
    }
    return ok;
}


void usage(const char* argv0, const fs::path& defaultBundle)
{
    fprintf(
        stderr, "usage: %s [--bundle DIR] [--device NAME] [--showActions] [--inferenceOnly] [--atol N] [--rtol N]\n", argv0);
    fprintf(stderr, "  --bundle         the exported models (default: %s)\n", defaultBundle.string().c_str());
    fprintf(stderr, "  --device         the OpenVINO device to run on (default: GPU, the first Intel GPU)\n");
    fprintf(stderr, "  --showActions    print the first five actions after the table\n");
    fprintf(stderr, "  --inferenceOnly  time the prediction alone: inputs uploaded before, actions read back after\n");
    fprintf(stderr, "  --atol/--rtol    tolerances against the reference (default: 0.002 / 0.001)\n");
}


// The port's shape, with sizes for the dimensions the graph leaves open, in order.
ov::Shape shapeOf(const ov::Output<const ov::Node>& port, std::initializer_list<size_t> sizes)
{
    ov::PartialShape shape = port.get_partial_shape();
    auto size = sizes.begin();
    for (ov::Dimension& dim : shape)
        if (dim.is_dynamic() && size != sizes.end())
            dim = int64_t(*size++);
    return shape.to_shape();
}


// OpenVINO's tensors on a GPU's memory, shared by the compiled models; host tensors elsewhere.
struct TensorFactory
{
    std::optional<ov::RemoteContext> context;

    ov::Tensor make(const ov::Output<const ov::Node>& port, const ov::Shape& shape)
    {
        if (context)
            return context->create_tensor(port.get_element_type(), shape);
        return ov::Tensor(port.get_element_type(), shape);
    }
};


int main(int argc, char** argv)
{
    const common::VlaConfig* found = common::findVlaConfig("openvino");
    if (!found)
    {
        fprintf(stderr, "error: common/vla-config.h has no openvino comparison\n");
        return 1;
    }
    const common::VlaConfig& config = *found;
    const fs::path defaultBundle = config.dataDir() / "openvino";

    VLABenchOptions options;
    fs::path bundle = defaultBundle;
    std::string device = "GPU";

    for (int i = 1; i < argc; ++i)
    {
        if (!strcmp(argv[i], "--inferenceOnly"))
        {
            options.inferenceOnly = true;
            continue;
        }
        if (!strcmp(argv[i], "--showActions"))
        {
            options.showActions = true;
            continue;
        }
        if (!strcmp(argv[i], "--help"))
        {
            usage(argv[0], defaultBundle);
            return 0;
        }
        if (!strcmp(argv[i], "--bundle") || !strcmp(argv[i], "--device"))
        {
            const char* key = argv[i];
            if (++i == argc)
            {
                fprintf(stderr, "error: %s needs a value\n", key);
                usage(argv[0], defaultBundle);
                return 1;
            }
            if (!strcmp(key, "--bundle"))
                bundle = argv[i];
            else
                device = argv[i];
            continue;
        }
        if (!strcmp(argv[i], "--atol") || !strcmp(argv[i], "--rtol"))
        {
            const char* key = argv[i];
            if (++i == argc)
            {
                fprintf(stderr, "error: %s needs a value\n", key);
                usage(argv[0], defaultBundle);
                return 1;
            }
            double tolerance = 0.0;
            if (!parseNumber(argv[i], tolerance) || tolerance < 0)
            {
                fprintf(stderr, "error: invalid tolerance for %s\n", key);
                usage(argv[0], defaultBundle);
                return 1;
            }
            (!strcmp(key, "--atol") ? options.atol : options.rtol) = tolerance;
            continue;
        }
        fprintf(stderr, "error: unknown argument '%s'\n", argv[i]);
        usage(argv[0], defaultBundle);
        return 1;
    }

    try
    {
        const BundleConfig bundleCfg = readBundleConfig(bundle);
        const common::Inputs inputs = common::prepareInputs(config);
        if (!matches(bundleCfg, config, inputs))
            return 1;

        ov::Core core;
        const ov::Version version = ov::get_openvino_version();
        printf("OpenVINO %s\n", version.buildNumber);
        // The GPU compiles the graphs once and keeps the binaries next to the bundle.
        core.set_property(ov::cache_dir((bundle / "cache").string()));

        const bool gpu = device.rfind("GPU", 0) == 0;
        printf("device: %s (%s)\n", device.c_str(), core.get_property(device, ov::device::full_name).c_str());
        printf("bundle: %s (%s shapes)\n", bundle.string().c_str(), bundleCfg.tokens.empty() ? "dynamic" : "static");
        fflush(stdout);

        ov::AnyMap properties = { ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY) };
        if (gpu)
            properties.emplace(ov::hint::inference_precision.name(), ov::element::f16);
        ov::CompiledModel prefill = core.compile_model((bundle / "prefill.xml").string(), device, properties);
        ov::CompiledModel step = core.compile_model((bundle / "step.xml").string(), device, properties);
        ov::InferRequest prefillRequest = prefill.create_infer_request();
        ov::InferRequest stepRequest = step.create_infer_request();

        // Between the graphs: device tensors on a GPU, the same ones bound to both requests.
        TensorFactory factory;
        if (gpu)
            factory.context = prefill.get_context();
        for (const char* name : { "cross_keys", "cross_values", "state_features" })
        {
            const ov::Tensor shared =
                factory.make(prefill.output(name), shapeOf(prefill.output(name), { inputs.tokens.size() }));
            prefillRequest.set_tensor(prefill.output(name), shared);
            stepRequest.set_tensor(step.input(name), shared);
        }
        // The actions: the noise in and the chunk out on the host, the steps between on the device.
        const ov::Output<const ov::Node> actionsIn = step.input("actions");
        const ov::Output<const ov::Node> actionsOut = step.output("next_actions");
        ov::Tensor noise(actionsIn.get_element_type(), shapeOf(actionsIn, { config.actionChunk }));
        ov::Tensor chunk(actionsOut.get_element_type(), shapeOf(actionsOut, { config.actionChunk }));
        const ov::Tensor between[2] = {
            factory.make(actionsOut, chunk.get_shape()), factory.make(actionsOut, chunk.get_shape())
        };
        ov::Tensor stepIndex = stepRequest.get_tensor(step.input("step"));

        ov::Tensor images = prefillRequest.get_tensor(prefill.input("images"));
        ov::Tensor tokens = prefillRequest.get_tensor(prefill.input("input_ids"));
        ov::Tensor state = prefillRequest.get_tensor(prefill.input("state"));
        images.set_shape(shapeOf(prefill.input("images"), { config.frames(), inputs.height, inputs.width }));
        tokens.set_shape(shapeOf(prefill.input("input_ids"), { inputs.tokens.size() }));
        // A dynamic step finds the image tokens in the prompt itself; a static one has them built in.
        const bool stepTakesPrompt = step.inputs().size() > 5;
        if (stepTakesPrompt)
            stepRequest.set_tensor(step.input("input_ids"), tokens);
        auto expectBytes = [](const ov::Tensor& tensor, size_t bytes, const char* name) {
            if (tensor.get_byte_size() != bytes)
                throw std::runtime_error(
                    std::string("the bundle's ") + name + " takes " + std::to_string(tensor.get_byte_size()) +
                    " bytes, the bench has " + std::to_string(bytes));
        };
        expectBytes(images, inputs.pixels.size() * sizeof(float), "images");
        expectBytes(tokens, inputs.tokens.size() * sizeof(int32_t), "input_ids");
        expectBytes(state, inputs.state.size() * sizeof(float), "state");
        expectBytes(noise, inputs.noise.size() * sizeof(float), "actions");
        if (stepIndex.get_element_type() != ov::element::i64 || stepIndex.get_size() != 1)
            throw std::runtime_error("the bundle's step index is not one int64");

        // Upload every input on each call. Readback waits for the complete action chunk.
        auto predict = [&] {
            memcpy(images.data(), inputs.pixels.data(), images.get_byte_size());
            memcpy(tokens.data(), inputs.tokens.data(), tokens.get_byte_size());
            memcpy(state.data(), inputs.state.data(), state.get_byte_size());
            memcpy(noise.data(), inputs.noise.data(), noise.get_byte_size());
            prefillRequest.infer();

            for (uint32_t s = 0; s < config.denoiseSteps; ++s)
            {
                stepIndex.data<int64_t>()[0] = s;
                stepRequest.set_tensor(actionsIn, s == 0 ? noise : between[(s - 1) % 2]);
                stepRequest.set_tensor(actionsOut, s + 1 == config.denoiseSteps ? chunk : between[s % 2]);
                stepRequest.infer();
            }
        };

        // --inferenceOnly: every input in a device tensor, filled once (the step indices too), and the
        // last step writes a device tensor that actions() reads back.
        std::vector<ov::Tensor> stepIndices;
        ov::Tensor deviceNoise, deviceChunk;
        if (options.inferenceOnly)
        {
            auto upload = [&](const ov::Output<const ov::Node>& port, const ov::Tensor& host) {
                ov::Tensor tensor = factory.make(port, host.get_shape());
                host.copy_to(tensor);
                return tensor;
            };
            memcpy(images.data(), inputs.pixels.data(), images.get_byte_size());
            prefillRequest.set_tensor(prefill.input("images"), upload(prefill.input("images"), images));
            memcpy(tokens.data(), inputs.tokens.data(), tokens.get_byte_size());
            const ov::Tensor deviceTokens = upload(prefill.input("input_ids"), tokens);
            prefillRequest.set_tensor(prefill.input("input_ids"), deviceTokens);
            if (stepTakesPrompt)
                stepRequest.set_tensor(step.input("input_ids"), deviceTokens);
            memcpy(state.data(), inputs.state.data(), state.get_byte_size());
            prefillRequest.set_tensor(prefill.input("state"), upload(prefill.input("state"), state));
            memcpy(noise.data(), inputs.noise.data(), noise.get_byte_size());
            deviceNoise = upload(actionsIn, noise);
            deviceChunk = factory.make(actionsOut, chunk.get_shape());
            for (uint32_t s = 0; s < config.denoiseSteps; ++s)
            {
                stepIndex.data<int64_t>()[0] = s;
                stepIndices.push_back(upload(step.input("step"), stepIndex));
            }
        }
        auto infer = [&] {
            prefillRequest.infer();

            for (uint32_t s = 0; s < config.denoiseSteps; ++s)
            {
                stepRequest.set_tensor(step.input("step"), stepIndices[s]);
                stepRequest.set_tensor(actionsIn, s == 0 ? deviceNoise : between[(s - 1) % 2]);
                stepRequest.set_tensor(actionsOut, s + 1 == config.denoiseSteps ? deviceChunk : between[s % 2]);
                stepRequest.infer();
            }
        };
        auto timed = [&] { options.inferenceOnly ? infer() : predict(); };
        auto actions = [&] {
            if (options.inferenceOnly)
                deviceChunk.copy_to(chunk);
            return static_cast<const float*>(chunk.data());
        };

        const auto& emb = config.emb();
        common::printVlaConfig(config, inputs);
        options.referencePath = config.referencePath().string();
        options.denoiseSteps = config.denoiseSteps;
        // The columns past the embodiment's action keys are padding, which no robot reads.
        options.checkedDims = emb.actionWidth();

        const uint32_t nImage = config.imageTokens();
        return runVLABench(
            "OpenVINO",
            int(nImage),
            int(inputs.tokens.size() - nImage),
            options,
            config.actionChunk,
            common::Gr00tModel::actionDim,
            timed,
            actions);
    }
    catch (const std::exception& e)
    {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
