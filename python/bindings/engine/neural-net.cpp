#include "python/bindings/module.h"
#include "python/bindings/engine/forward.h"
#include "vai/engine/neural-net.h"
#include <optional>
#include <string>
#include <utility>


namespace pyvai {

namespace {

// What define_profile_tags() is handed. It reaches the engine's tagger only
// while that call runs, so one the Python side kept cannot use it afterwards.
struct PyProfileTagger
{
    vai::ProfileTagger* tagger = nullptr;
};

// Stands in for the C++ net type a Python-built net does not have:
// enableProfile() asks it for the tags, and it asks the Python object.
struct PyNetProfile
{
    vai::NeuralNet& net;
    nb::handle self;

    operator vai::NeuralNet&() const { return net; }

    template <vai::FixedString Name>
    void defineProfileTags(vai::ProfileTagger& tagger)
    {
        // Cuts the handle off on the way out, also when the Python side raised.
        struct Detach
        {
            PyProfileTagger& handle;
            ~Detach() { handle.tagger = nullptr; }
        };

        nb::object tag = nb::cast(PyProfileTagger{ &tagger });
        Detach detach{ nb::cast<PyProfileTagger&>(tag) };
        self.attr("define_profile_tags")(tag);
    }
};

}   // namespace


void bindNeuralNet(nb::module_& m)
{
    nb::class_<PyProfileTagger>(
        m, "ProfileTagger", "What NeuralNet.define_profile_tags() receives: tag(node, name) tags one node.")
        .def(
            "__call__",
            [](PyProfileTagger& self, const vai::Node& node, const std::string& tag) {
                if (!self.tagger)
                    throw nb::value_error("ProfileTagger: usable only inside define_profile_tags()");
                if (tag.empty())
                    throw nb::value_error("ProfileTagger: the tag must not be empty");
                (*self.tagger)(node, tag);
            },
            nb::arg("node"),
            nb::arg("tag"),
            "Tag `node`. Nodes sharing a tag add up into one row, and a `.` in the "
            "tag nests the rows.");

    // dynamic_attr: the boundary registry, input staging and default outputs
    // live on the net object (forward.h).
    nb::class_<vai::NeuralNet>(m, "NeuralNet", nb::dynamic_attr())
        .def(
            "__init__",
            [](vai::NeuralNet* self,
               vai::Dtype w_default_dtype,
               vai::Dtype o_default_dtype,
               size_t upload_chunk_size_mib,
               uint32_t buffer_pool_log_level,
               std::optional<eva::Device>
                   device) {
                vai::NeuralNetConfig config = netConfig(w_default_dtype, o_default_dtype, device);
                config.uploadChunkSizeMiB = upload_chunk_size_mib;
                config.bufferPoolLogLevel = buffer_pool_log_level;
                new (self) vai::NeuralNet(config);
            },
            nb::arg("w_default_dtype") = vai::Dtype::Fp16,
            nb::arg("o_default_dtype") = vai::Dtype::Fp16,
            nb::arg("upload_chunk_size_mib") = vai::detail::kDefaultUploadChunkMiB,
            nb::arg("buffer_pool_log_level") = 0u,
            nb::arg("device") = nb::none(),
            "Build an empty net. `w_default_dtype` is the fallback for layer "
            "parameters (weights, KV cache) and `o_default_dtype` for layer "
            "outputs; a layer may override either, and takes its input dtype from "
            "whatever its producer wrote. `device` defaults to "
            "get_vai_device(). Nodes attach to the net constructed last on the "
            "thread, so finish building one net before constructing the next.")

        .def_prop_ro("w_default_dtype", [](const vai::NeuralNet& self) { return self.config().wDefaultDtype; })
        .def_prop_ro("o_default_dtype", [](const vai::NeuralNet& self) { return self.config().oDefaultDtype; })
        .def_prop_ro(
            "device",
            [](const vai::NeuralNet& self) { return self.device(); },
            "The Device this net lives on, for whatever must share it.")

        // input()/output() wrappers carry `_pyvai_net`, a strong ref that also
        // anchors them for the DSL lifetime model (graph-flow.cpp).
        .def(
            "input",
            [](nb::handle_t<vai::NeuralNet> self, const std::string& name) -> nb::object {
                auto& net = nb::cast<vai::NeuralNet&>(self);
                nb::object o = nb::cast(net.input(name), nb::rv_policy::reference);
                o.attr("_pyvai_net") = self;
                recordBoundary(self, "_pyvai_input_names", name);
                return o;
            },
            nb::arg("name") = "in0",
            nb::sig("def input(self, name: str = 'in0') -> InputNode"),
            "The named input boundary node, created on first use. Names are the "
            "keys of __call__'s inputs.")
        .def(
            "output",
            [](nb::handle_t<vai::NeuralNet> self, const std::string& name, vai::Dtype dtype) -> nb::object {
                requireFloatDtype(dtype, "NeuralNet.output: dtype");
                auto& net = nb::cast<vai::NeuralNet&>(self);
                nb::object o = nb::cast(net.output(name, dtype), nb::rv_policy::reference);
                o.attr("_pyvai_net") = self;
                recordBoundary(self, "_pyvai_output_names", name);
                return o;
            },
            nb::arg("name") = "out0",
            nb::arg("dtype") = vai::Dtype::Fp32,
            nb::sig("def output(self, name: str = 'out0', dtype: Dtype = Dtype.F32) -> OutputNode"),
            "The named output boundary node, created on first use. Names are the "
            "keys of __call__'s result. The node feeding it writes at `dtype`, for "
            "its other readers too; calling again with the name applies the last dtype.")

        .def_prop_ro(
            "input_names",
            [](nb::handle self) { return sortedNames(inputNamesOf(self)); },
            "Sorted input-boundary names — the keys __call__ accepts in `inputs`.")
        .def_prop_ro(
            "output_names",
            [](nb::handle self) { return sortedNames(outputNamesOf(self)); },
            "Sorted output-boundary names — the keys of __call__'s result.")

        .def("invalidate_command_buffer", &vai::NeuralNet::invalidateCommandBuffer)

        .def(
            "sync",
            [](vai::NeuralNet& self) {
                nb::gil_scoped_release rel;
                self.sync();
            },
            "Block until every forward submitted so far has completed.")

        // A net built in Python has no C++ type to specialize, so PyNetProfile
        // goes in its place. A C++-built model binds its own enable_profile().
        .def(
            "enable_profile",
            [](nb::handle_t<vai::NeuralNet> self) {
                PyNetProfile profile{ nb::cast<vai::NeuralNet&>(self), self };
                (&vai::NeuralNet::enableProfile<"profile0", PyNetProfile>)(profile);
            },
            "Tag the nodes as this net's define_profile_tags(self, tag) says, "
            "which turns per-node GPU profiling on. `tag` is a ProfileTagger: "
            "call tag(node, name) for each node to measure.")
        .def("disable_profile", &vai::NeuralNet::disableProfile, "Untag every node, which turns profiling off.")

        // Tagging a node turns profiling on; with nothing tagged these are no-ops.
        .def(
            "reset_profile_records",
            [](vai::NeuralNet& self) {
                nb::gil_scoped_release rel;   // waits the in-flight forward
                self.resetProfileRecords();
            },
            "Clear the running records, e.g. after warm-up. Tags stay; "
            "disable_profile() turns profiling off.")
        .def(
            "print_profile",
            [](vai::NeuralNet& self, bool reset_records) {
                nb::gil_scoped_release rel;
                self.printProfile(reset_records);
            },
            nb::arg("reset_records") = true,
            "Dump the per-node timing tree to stdout, clearing the records "
            "afterwards by default. Prints nothing when no node is tagged.")
        .def(
            "gpu_time_ms",
            [](vai::NeuralNet& self, const std::string& tag) -> double {
                nb::gil_scoped_release rel;
                return self.getGpuTimeMs(tag);
            },
            nb::arg("tag"),
            "Average ms of one profile tag over the forwards since the records "
            "were cleared; 0.0 for an unknown tag.")
        .def(
            "__call__",
            [](nb::handle_t<vai::NeuralNet> self, nb::args args, nb::kwargs kwargs) -> nb::object {
                auto& net = nb::cast<vai::NeuralNet&>(self);
                return callForward(self, args, kwargs,
                    [&](vai::TensorDict in, vai::TensorRefDict refs, bool syncPrev) {
                        net(std::move(in), std::move(refs), syncPrev);
                    });
            },
            nb::sig(callSig),
            "Run one forward: net(x), net({name: x}) or net(name=x). Returns "
            "the output Tensor, or a name -> Tensor dict when there are several.\n\n"
            "Naming a subset of the inputs skips the branches only the omitted "
            "ones reach; such an output, like a gate-skipped one, comes back as an "
            "empty Tensor.\n\n"
            "Outputs are reused across calls and filled asynchronously (to_numpy() "
            "waits), so copy a result needed past the next call. `outputs=` "
            "supplies the receiving Tensors; keep the same objects and input set "
            "from call to call, or the commands re-record. `sync_prev=False` skips "
            "the wait for earlier forwards and is only safe after sync().")

        .def("__repr__", [](nb::handle self) -> std::string {
            std::string typeName = nb::cast<std::string>(self.type().attr("__name__"));
            return typeName + "()";
        });
}

}   // namespace pyvai
