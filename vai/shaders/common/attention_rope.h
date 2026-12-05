// =============================================================================
// attention_rope.h - Q turned by RoPE as an attention kernel loads it.
//
// The queries end where the keys do: Sequential turns query t by keyCount() -
// Tq + t. Grid2D and MRoPE read t's grid row / column and positions[t * 3 +
// axis] as CacheManager reads them for the keys (common/rope_mixin.h).
//
// Include after keyCount() and the push constants, which carry Tq, gridW and gridH, with Dh in
// scope, GL_EXT_control_flow_attributes enabled and ROPE_BINDING_START
// defined. ropePosType ROPE_NONE leaves Q as it is and
// both bindings null.
// =============================================================================
#ifndef VAI_COMMON_ATTENTION_ROPE_H
#define VAI_COMMON_ATTENTION_ROPE_H

int ropeStartPos() { return int(keyCount()) - int(Tq); }

#include "rope_mixin.h"

// Q's vec4 d (elements 4d .. 4d + 3) of query t, turned. `other` is the vec4 its elements pair with, Dh / 8
// vec4s away.
vec4 ropeQ4(vec4 own, vec4 other, uint t, uint d)
{
    const bool first = d < Dh / 8u;
    const uint d0 = first ? d : d - Dh / 8u;   // the pairs' first-half vec4
    vec4 y;
    [[unroll]] for (uint i = 0u; i < 4u; ++i)
    {
        const uint e = 4u * d0 + i;
        const vec2 r = ropeTurn(first ? vec2(own[i], other[i]) : vec2(other[i], own[i]), t, e, Dh / 2u, gridW, gridH);
        y[i] = first ? r.x : r.y;
    }
    return y;
}

// The vec4 Q's vec4 d pairs with.
uint ropePartner4(uint d) { return (d < Dh / 8u) ? d + Dh / 8u : d - Dh / 8u; }

#endif   // VAI_COMMON_ATTENTION_ROPE_H
