#ifndef PYVAI_MODELS_MODELS_H
#define PYVAI_MODELS_MODELS_H

#include "python/bindings/common.h"
#include "python/bindings/checks.h"           // ensureDirExists (load_weights)
#include "python/bindings/engine/forward.h"   // declareBoundaries, callForward
#include "vai/engine/safetensors-parser.h"
#include "vai/engine/weights.h"               // vai::Checkpoint
#include <optional>
#include <string>

namespace pyvai {

// load_weights(dir) and enable_profile() as every C++-built model binds them.
// `loadDoc` says which checkpoint the folder holds. The model's profile.h must be
// included first: it has the tags enable_profile() puts on.
template <typename Model, typename Cls>
void bindWeightsAndProfile(
    Cls& cls, const char* pyName, void (*load)(Model&, const vai::Checkpoint&), const char* loadDoc)
{
    cls.def(
           "load_weights",
           [pyName, load](Model& self, const std::string& dir) {
               ensureDirExists((std::string(pyName) + ".load_weights").c_str(), dir);
               nb::gil_scoped_release rel;   // parse + upload can take seconds
               load(self, vai::Checkpoint(dir));
           },
           nb::arg("dir"),
           loadDoc)
        .def(
            "enable_profile",
            [](Model& self) { self.enableProfile(); },
            "Tag every node, which turns per-node GPU profiling on.");
}

// The constructor's `dtypes` argument: picks the dtype set `name`, one of Names, as
// selectDtypes<Name>() does in C++; None keeps the model's own. Only the constructor
// takes it, so a set is always picked before the first forward.
template <vai::FixedString... Names, typename Model>
void selectDtypesByName(Model& model, const std::optional<std::string>& name, const std::string& what)
{
    if (!name)
        return;
    const bool found = ((*name == Names.s ? (model.template selectDtypes<Names>(), true) : false) || ...);
    if (!found)
    {
        std::string names;
        ((names += (names.empty() ? "'" : ", '") + std::string(Names.s) + "'"), ...);
        throw nb::value_error((what + " must be " + names + " or None").c_str());
    }
}

void bindModelConfigs(nb::module_&);
void bindGPT2(nb::module_&);
void bindLlama3(nb::module_&);
void bindGemma3(nb::module_&);
void bindPaliGemma(nb::module_&);
void bindPi0(nb::module_&);
void bindPi05(nb::module_&);
void bindYOLOX(nb::module_&);

}   // namespace pyvai

#endif // PYVAI_MODELS_MODELS_H
