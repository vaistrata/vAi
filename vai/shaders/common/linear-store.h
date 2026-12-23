// =============================================================================
// common/linear-store.h:
//     The epilogue of the Linear tile kernels: what linear-reduce.comp
//     does after a split, done by the kernel's own store when K is not split.
//
//   O[m, n] = scale[m, n] * activation(C[m, n] + bias[m, n]) + shift[m, n]
//   GLU (C's N = 2H columns hold gate and up, O is [M, H]; no shift / scale):
//   O[m, c] = activation(gate + bias[m, c]) * (up + bias[m, H + c])
//
// bias (dtypeBias) is [N] or [M, N], or rows that repeat (O's index modulo
// modBias); in the GLU it is in the weight's original order, gate H then up H.
// scale (dtypeScale) likewise (modScale). shift is dtypeO, [M, N] or repeating
// rows (modShift). Every
// constant defaults to the identity (no bias, no scale, no shift, activation
// none), so a kernel built without them stores C as it is: the partials of a
// split, or a plain product.
//
// The including shader declares dtypeO (SPEC_ID_DTYPE_O) and defines
// LINEAR_STORE_BIAS_BINDING, LINEAR_STORE_SHIFT_BINDING and
// LINEAR_STORE_SCALE_BINDING first. It also gets common/activation.h (activation
// at SPEC_ID_ACT_TYPE).
// =============================================================================
#ifndef VAI_COMMON_LINEAR_STORE_H
#define VAI_COMMON_LINEAR_STORE_H
#include "activation.h"
#include "spec_constants.h"

#if !defined(LINEAR_STORE_BIAS_BINDING) || !defined(LINEAR_STORE_SHIFT_BINDING) || !defined(LINEAR_STORE_SCALE_BINDING)
#error "define LINEAR_STORE_BIAS_BINDING, LINEAR_STORE_SHIFT_BINDING and LINEAR_STORE_SCALE_BINDING before including linear-store.h"
#endif

// clang-format off
layout(constant_id = SPEC_ID_HAS_BIAS)    const uint storeHasBias    = 0;   // 1: bias
layout(constant_id = SPEC_ID_MOD_BIAS)    const uint storeModBias    = 0;   // 0: bias covers O; else it repeats
layout(constant_id = SPEC_ID_DTYPE_BIAS)  const uint storeDtypeBias  = 0;   // bias dtype
layout(constant_id = SPEC_ID_HAS_SHIFT)   const uint storeHasShift   = 0;   // 1: shift
layout(constant_id = SPEC_ID_MOD_SHIFT)   const uint storeModShift   = 0;   // 0: shift covers O; else it repeats
layout(constant_id = SPEC_ID_HAS_SCALE)   const uint storeHasScale   = 0;   // 1: scale
layout(constant_id = SPEC_ID_MOD_SCALE)   const uint storeModScale   = 0;   // 0: scale covers O; else it repeats
layout(constant_id = SPEC_ID_DTYPE_SCALE) const uint storeDtypeScale = 0;   // scale dtype

layout(set = 0, binding = LINEAR_STORE_BIAS_BINDING)  readonly buffer STORE_BIAS_F32  { float     storeBias_f32[]; };
layout(set = 0, binding = LINEAR_STORE_BIAS_BINDING)  readonly buffer STORE_BIAS_F16  { float16_t storeBias_f16[]; };
layout(set = 0, binding = LINEAR_STORE_SHIFT_BINDING) readonly buffer STORE_SHIFT_F32 { float     storeShift_f32[]; };
layout(set = 0, binding = LINEAR_STORE_SHIFT_BINDING) readonly buffer STORE_SHIFT_F16 { float16_t storeShift_f16[]; };
layout(set = 0, binding = LINEAR_STORE_SCALE_BINDING) readonly buffer STORE_S_F32     { float     storeS_f32[]; };
layout(set = 0, binding = LINEAR_STORE_SCALE_BINDING) readonly buffer STORE_S_F16     { float16_t storeS_f16[]; };
// clang-format on

// The store is C as it is: no bias, shift, scale or activation (a kernel may keep a faster path for it).
const bool linearStoreIdentity = storeHasBias == 0u && storeHasShift == 0u && storeHasScale == 0u && actType == 0u;

// bias, scale and shift at output index i = m * N + n (N: the row length of C).
float linearStoreBias(uint i)
{
    if (storeHasBias == 0u) return 0.0;
    const uint j = (storeModBias == 0u) ? i : i % storeModBias;
    return (storeDtypeBias == DTYPE_F32) ? storeBias_f32[j] : float(storeBias_f16[j]);
}
float linearStoreScale(uint i)
{
    if (storeHasScale == 0u) return 1.0;
    const uint j = (storeModScale == 0u) ? i : i % storeModScale;
    return (storeDtypeScale == DTYPE_F32) ? storeS_f32[j] : float(storeS_f16[j]);
}
float linearStoreShift(uint i)
{
    if (storeHasShift == 0u) return 0.0;
    const uint j = (storeModShift == 0u) ? i : i % storeModShift;
    return (dtypeO == DTYPE_F32) ? storeShift_f32[j] : float(storeShift_f16[j]);
}

// O at output index i = m * N + n, from C there.
float linearStore(uint i, float c)
{
    const float v = c + linearStoreBias(i), t = linearStoreShift(i);
    return linearStoreScale(i) * applyActivation(v) + t;
}

// The GLU's O[m, c] from its gate and up (C's N = 2H).
float linearStoreGlu(uint m, uint c, uint N, float gate, float up)
{
    return applyActivation(gate + linearStoreBias(m * N + c)) * (up + linearStoreBias(m * N + N / 2u + c));
}

#endif // VAI_COMMON_LINEAR_STORE_H
