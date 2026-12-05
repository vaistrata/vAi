// =============================================================================
// rope_mixin.h - RoPE's spec constants, tables and ropeTurn, mixed into
// rope.comp, cache-manager.comp and the attention kernels (which turn Q).
//
// Include after defining ROPE_BINDING_START, the kernel's last two bindings
// (freqs, positions), and int ropeStartPos(), the position this forward's
// first token sits at. Declares the spec constants at SPEC_ID_ROPE_*
// (reserved). The binding a position type does not read stays null.
// =============================================================================
#ifndef VAI_COMMON_ROPE_MIXIN_H
#define VAI_COMMON_ROPE_MIXIN_H
#include "spec_constants.h"

// RopePosType's values. Dim < Dh / 2 turns (x[dim], x[dim + Dh / 2]) by pos * freqs[dim] (ropeTurn).
const uint ROPE_SEQUENTIAL = 0u;   // ropeStartPos() + token
const uint ROPE_GRID2D = 1u;       // the token's grid row for the first half of the dims, its column for the second
const uint ROPE_MROPE = 2u;        // positions[token * 3 + axis], the (t, h, w) rows the model writes
const uint ROPE_NONE = 3u;         // no rotation

// clang-format off
layout(constant_id = SPEC_ID_ROPE_POS_TYPE)  const uint ropePosType = ROPE_NONE;
layout(constant_id = SPEC_ID_ROPE_SECTION_H) const uint ropeSectionH = 0u;   // MRoPE pairs on h
layout(constant_id = SPEC_ID_ROPE_SECTION_W) const uint ropeSectionW = 0u;   // ... on w
layout(constant_id = SPEC_ID_ROPE_TILE_SIZE) const uint ropeTileSize = 1u;   // Grid2D token order; 1 = raster
layout(constant_id = SPEC_ID_ROPE_PREFIX_TOKENS)   const uint ropePrefixTokens = 0u;    // Grid2D: tokens ahead of the grid
layout(constant_id = SPEC_ID_ROPE_SHARED_GRID_POS) const uint ropeSharedGridPos = 0u;   // Grid2D: grid tokens all at (1, 1)
// clang-format on

layout(set = 0, binding = ROPE_BINDING_START + 0) readonly buffer ROPE_FREQS { float bRopeFreqs[]; };          // [Dh / 2]
layout(set = 0, binding = ROPE_BINDING_START + 1) readonly buffer ROPE_POSITIONS { uint bRopePositions[]; };   // MRoPE [T, 3]

// The grid row (axis 0) or column (axis 1) of token, a grid gridW wide in ropeTileSize x ropeTileSize tiles
// (raster within a tile and across tiles). Ahead of the grid ropePrefixTokens tokens sit at (0, 0) and it then
// starts at (1, 1), all of it there with ropeSharedGridPos. Nonzero gridH: grids of gridH rows, one after another.
uint ropeGridOf(uint token, uint axis, uint gridW, uint gridH)
{
    if (gridH != 0u)
        token %= ropePrefixTokens + gridW * gridH;
    if (token < ropePrefixTokens)
        return 0u;
    if (ropeSharedGridPos != 0u)
        return 1u;
    token -= ropePrefixTokens;

    uint tile = token / (ropeTileSize * ropeTileSize), inTile = token % (ropeTileSize * ropeTileSize);
    uint tilesW = gridW / ropeTileSize;
    uint pos = (axis == 0u) ? (tile / tilesW) * ropeTileSize + inTile / ropeTileSize
                            : (tile % tilesW) * ropeTileSize + inTile % ropeTileSize;
    return (ropePrefixTokens != 0u) ? pos + 1u : pos;
}

// The MRoPE axis dim turns by: 0 t, 1 h, 2 w. The axes interleave: dim takes axis dim % 3 while h has
// dims left (dim < 3 * ropeSectionH) and w likewise (dim < 3 * ropeSectionW); every other dim takes t.
uint ropeAxisOf(uint dim)
{
    return (dim % 3u == 1u && dim < 3u * ropeSectionH) || (dim % 3u == 2u && dim < 3u * ropeSectionW) ? dim % 3u : 0u;
}

// (x[dim], x[dim + Dh / 2]) of token turned by dim's angle (dim < Dh / 2); as it is with ROPE_NONE.
vec2 ropeTurn(vec2 x, uint token, uint dim, uint halfDh, uint gridW, uint gridH)
{
    if (ropePosType == ROPE_NONE)
        return x;
    uint pos = (ropePosType == ROPE_SEQUENTIAL) ? uint(max(ropeStartPos() + int(token), 0)) :
               (ropePosType == ROPE_GRID2D)     ? ropeGridOf(token, (dim < halfDh / 2u) ? 0u : 1u, gridW, gridH) :
                                                  bRopePositions[token * 3u + ropeAxisOf(dim)];
    float angle = float(pos) * bRopeFreqs[dim];
    float c = cos(angle), s = sin(angle);
    return vec2(c * x.x - s * x.y, s * x.x + c * x.y);
}

#endif   // VAI_COMMON_ROPE_MIXIN_H
