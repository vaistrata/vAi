// pi0.5 on OpenVINO: the bundle export-openvino.py writes from LeRobot's model, the vision tower,
// the prefix and one denoise step as FP16 IR.
//
// One prediction uploads the images and the prompt, runs the vision and the prefix once and
// the step denoiseSteps times, and reads the action chunk back. On a GPU the image features, the
// K/V cache and the actions between steps stay in device memory, shared by the compiled models;
// only the inputs go up and the chunk comes back, as with vAi.

#include "../common/vla-config.h"
#include "bench-utils.h"
#include <openvino/openvino.hpp>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace common = bench::pi05;
namespace fs = std::filesystem;


// What export-openvino.py writes to config.txt: 0 for what the graphs take any size of.
struct BundleConfig
{
    static constexpr int version = 2;

    uint32_t cameras = 0, actionChunk = 0, denoiseSteps = 0, actionDim = 0;
    uint32_t promptTokens = 0;
    uint32_t layers = 0, prefixLength = 0;
};


BundleConfig readBundleConfig(const fs::path& bundle)
{
    std::ifstream file(bundle / "config.txt");
    int version = 0;
    if (!(file >> version))
        throw std::runtime_error(
            "no pi0.5 OpenVINO bundle in " + bundle.string() +
            "; export one with benchmarks/pi05/scripts/export-openvino.sh (see benchmarks/SETUP.md, OpenVINO)");
    if (version != BundleConfig::version)
        throw std::runtime_error(
            "bundle config v" + std::to_string(version) + " in " + bundle.string() + ", this bench reads v" +
            std::to_string(BundleConfig::version) + "; export it again");

    BundleConfig config;
    if (!(file >> config.cameras >> config.actionChunk >> config.denoiseSteps >> config.actionDim >>
          config.promptTokens >> config.layers >> config.prefixLength))
        throw std::runtime_error("invalid bundle config in " + bundle.string());
    std::string extra;
    if (file >> extra)
        throw std::runtime_error("unexpected fields in the bundle config in " + bundle.string());
    return config;
}


// The bundle takes the configuration the bench runs: its shapes are the bench's, or open.
bool matches(const BundleConfig& bundle, const common::VlaConfig& config, const common::Inputs& inputs)
{
    struct Field
    {
        const char* name;
        uint64_t bundle, bench;
    };
    const Field fields[] = {
        { "cameras", bundle.cameras, config.cameras },
        { "action chunk", bundle.actionChunk, config.actionChunk },
        { "denoise steps", bundle.denoiseSteps, config.denoiseSteps },
        { "action dim", bundle.actionDim, common::Pi05Model::actionDim },
        { "prompt tokens", bundle.promptTokens, inputs.tokens.size() },
        { "prefix length", bundle.prefixLength, config.imageTokens() + inputs.tokens.size() },
    };

    bool ok = true;
    for (const Field& f : fields)
        if (f.bundle != 0 && f.bundle != f.bench)
        {
            fprintf(
                stderr,
                "error: the bundle's %s is %llu, the bench's %llu; export it again\n",
                f.name,
                (unsigned long long)f.bundle,
                (unsigned long long)f.bench);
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
        const common::Inputs inputs = common::prepareInputs(config, common::signedCHW);
        if (!matches(bundleCfg, config, inputs))
            return 1;

        ov::Core core;
        const ov::Version version = ov::get_openvino_version();
        printf("model: pi0.5 %s, OpenVINO %s\n", config.size, version.buildNumber);
        // The GPU compiles the graphs once and keeps the binaries next to the bundle.
        core.set_property(ov::cache_dir((bundle / "cache").string()));

        const bool gpu = device.rfind("GPU", 0) == 0;
        printf("device: %s (%s)\n", device.c_str(), core.get_property(device, ov::device::full_name).c_str());
        printf("bundle: %s (%u layers, %s shapes)\n",
               bundle.string().c_str(),
               bundleCfg.layers,
               bundleCfg.prefixLength == 0 ? "dynamic" : "static");
        fflush(stdout);

        ov::AnyMap properties = { ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY) };
        if (gpu)
            properties.emplace(ov::hint::inference_precision.name(), ov::element::f16);
        const double compileStart = nowSec();
        ov::CompiledModel vision = core.compile_model((bundle / "vision.xml").string(), device, properties);
        ov::CompiledModel prefix = core.compile_model((bundle / "prefix.xml").string(), device, properties);
        ov::CompiledModel step = core.compile_model((bundle / "step.xml").string(), device, properties);
        printf("compile: %.1f s\n", nowSec() - compileStart);
        ov::InferRequest visionRequest = vision.create_infer_request();
        ov::InferRequest prefixRequest = prefix.create_infer_request();
        ov::InferRequest stepRequest = step.create_infer_request();

        // Between the graphs: the image features and the K/V cache in device tensors on a GPU, each
        // bound to the request that writes it and the one that reads it.
        TensorFactory factory;
        if (gpu)
            factory.context = vision.get_context();
        const ov::Tensor imageFeatures =
            factory.make(vision.output("image_features"), shapeOf(vision.output("image_features"), { config.imageTokens() }));
        visionRequest.set_tensor(vision.output("image_features"), imageFeatures);
        prefixRequest.set_tensor(prefix.input("image_features"), imageFeatures);
        const size_t prefixLength = config.imageTokens() + inputs.tokens.size();
        for (uint32_t layer = 0; layer < bundleCfg.layers; ++layer)
            for (const char* kind : { "K", "V" })
            {
                const std::string name = kind + std::to_string(layer);
                const ov::Tensor shared =
                    factory.make(prefix.output(name), shapeOf(prefix.output(name), { prefixLength }));
                prefixRequest.set_tensor(prefix.output(name), shared);
                stepRequest.set_tensor(step.input(name), shared);
            }
        // The actions: the noise in and the chunk out on the host, the steps between on the device.
        const ov::Output<const ov::Node> actionsIn = step.input("x_t");
        const ov::Output<const ov::Node> actionsOut = step.output("x_next");
        ov::Tensor noise(actionsIn.get_element_type(), shapeOf(actionsIn, { config.actionChunk }));
        ov::Tensor chunk(actionsOut.get_element_type(), shapeOf(actionsOut, { config.actionChunk }));
        const ov::Tensor between[2] = {
            factory.make(actionsOut, chunk.get_shape()), factory.make(actionsOut, chunk.get_shape())
        };
        ov::Tensor stepIndex = stepRequest.get_tensor(step.input("step"));

        ov::Tensor images = visionRequest.get_tensor(vision.input("images"));
        ov::Tensor tokens = prefixRequest.get_tensor(prefix.input("tokens"));
        images.set_shape(shapeOf(vision.input("images"), { config.cameras }));
        tokens.set_shape(shapeOf(prefix.input("tokens"), { inputs.tokens.size() }));
        auto expectBytes = [](const ov::Tensor& tensor, size_t bytes, const char* name) {
            if (tensor.get_byte_size() != bytes)
                throw std::runtime_error(
                    std::string("the bundle's ") + name + " takes " + std::to_string(tensor.get_byte_size()) +
                    " bytes, the bench has " + std::to_string(bytes));
        };
        expectBytes(images, inputs.pixels.size() * sizeof(float), "images");
        expectBytes(tokens, inputs.tokens.size() * sizeof(int32_t), "tokens");
        expectBytes(noise, inputs.noise.size() * sizeof(float), "x_t");
        expectBytes(chunk, config.actionCount() * sizeof(float), "x_next");
        if (stepIndex.get_element_type() != ov::element::i64 || stepIndex.get_size() != 1)
            throw std::runtime_error("the bundle's step index is not one int64");

        // Upload every input on each call. Readback waits for the complete action chunk.
        auto predict = [&] {
            memcpy(images.data(), inputs.pixels.data(), images.get_byte_size());
            memcpy(tokens.data(), inputs.tokens.data(), tokens.get_byte_size());
            memcpy(noise.data(), inputs.noise.data(), noise.get_byte_size());
            visionRequest.infer();
            prefixRequest.infer();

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
            visionRequest.set_tensor(vision.input("images"), upload(vision.input("images"), images));
            memcpy(tokens.data(), inputs.tokens.data(), tokens.get_byte_size());
            prefixRequest.set_tensor(prefix.input("tokens"), upload(prefix.input("tokens"), tokens));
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
            visionRequest.infer();
            prefixRequest.infer();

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

        common::printVlaConfig(config, inputs);
        options.referencePath = config.referencePath().string();
        options.denoiseSteps = config.denoiseSteps;

        return runVLABench(
            "OpenVINO",
            int(config.imageTokens()),
            int(inputs.tokens.size()),
            options,
            config.actionChunk,
            common::Pi05Model::actionDim,
            timed,
            actions);
    }
    catch (const std::exception& e)
    {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
