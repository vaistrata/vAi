#ifndef PYVAI_CHECKS_H
#define PYVAI_CHECKS_H

// Pre-checks shared across areas (node-only ones live in nodes/nodes.h).
#include "python/bindings/common.h"
#include "vai/engine/tensor.h"
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace pyvai {

// FileNotFoundError has no nb::*_error, so it goes through the C API.
inline void ensureFileExists(const char* who, const std::string& path)
{
    std::error_code ec;
    if (!std::filesystem::exists(path, ec) || ec)
    {
        PyErr_SetString(PyExc_FileNotFoundError,
            (std::string(who) + ": file not found: " + path).c_str());
        throw nb::python_error();
    }
}

inline void ensureDirExists(const char* who, const std::string& path)
{
    std::error_code ec;
    if (!std::filesystem::is_directory(path, ec) || ec)
    {
        PyErr_SetString(PyExc_FileNotFoundError,
            (std::string(who) + ": directory not found: " + path).c_str());
        throw nb::python_error();
    }
}

// A dtype argument that is not a weight's: the core sizes it by element and
// asserts (or, with NDEBUG, miscounts the bytes) on a quantized one.
inline void requireFloatDtype(vai::Dtype dtype, const std::string& what)
{
    if (vai::isQuantized(dtype))
        throw nb::value_error(
            (what + " must be Dtype.F32 or Dtype.F16; a quantized dtype is a weight tensor's").c_str());
}

// A model's quantization option: the quantized dtype its weights load as, or
// None to leave them float. The loader reads a float dtype as None, so one is
// refused here.
inline void requireQuantizedDtype(std::optional<vai::Dtype> dtype, const std::string& what)
{
    if (dtype && !vai::isQuantized(*dtype))
        throw nb::value_error((what + " must be Dtype.Q8, Dtype.Q4 or None").c_str());
}

// A quantized tensor is [N, K] with K whole scale blocks: the core asserts on
// any other shape.
inline void requireQuantizedShape(vai::Dtype dtype, const std::vector<uint32_t>& shape, const std::string& what)
{
    if (!vai::isQuantized(dtype))
        return;
    // clang-format off
    if (shape.size() != 2 || shape[0] == 0 || shape[1] == 0 || shape[1] % vai::quantizeBlock != 0)
        throw nb::value_error(
            (what + ": a quantized dtype takes a [N, K] tensor with K a multiple of "
             + std::to_string(vai::quantizeBlock)).c_str());
    // clang-format on
}

}   // namespace pyvai

#endif // PYVAI_CHECKS_H
