#ifndef VAI_ENGINE_FIXED_STRING_H
#define VAI_ENGINE_FIXED_STRING_H

#include <algorithm>
#include <cstddef>

namespace vai {

// String usable as a template argument (C++20 structural NTTP), so a name
// can be spelled at the call site: loadWeights<"meta">(net).
template <size_t N>
struct FixedString
{
    char s[N];
    constexpr FixedString(const char (&str)[N]) { std::copy_n(str, N, s); }
};

}   // namespace vai

#endif   // VAI_ENGINE_FIXED_STRING_H
