/*=============================================================================
 Common cooperative-matrix GEMM and output for 3x3 implicit convolution.
 Bindings: O=0, I=1, W=2, BIAS=3, SCALE=4, RESIDUAL=5.
 Dispatch: x=N tiles, y=M tiles, z=pc.batch images.
 Push constants: PushConstants.
 The next input panel can be prefetched into registers during MMA.
=============================================================================*/
#include "activation.h"

layout(local_size_x_id = 0, local_size_y = 1, local_size_z = 1) in;

layout(constant_id = 0) const uint wgSize = 128u;
layout(constant_id = 1) const uint wgM = 128u;
layout(constant_id = 2) const uint wgN = 32u;
layout(constant_id = 3) const uint sgM = 32u;
layout(constant_id = 4) const uint sgN = 32u;
layout(constant_id = 5) const bool rowAlignedFlatSpatial = false;
layout(constant_id = 6) const bool shortcut = false;
layout(constant_id = 7) const bool flatSpatial = false;
layout(constant_id = 8) const uint panelK = 64u;
layout(constant_id = 9) const bool directOutput = false;
layout(constant_id = 10) const uint residualOrder = 0u;  // 0: after the activation, 1: before it
layout(constant_id = 11) const bool prefetchPanel = false;  // see the header
layout(constant_id = SPEC_ID_CONV_CI) const uint CI_SPEC = 0u;
layout(constant_id = SPEC_ID_CONV_CO) const uint CO_SPEC = 0u;
layout(constant_id = SPEC_ID_CONV_HI) const uint HI_SPEC = 0u;
layout(constant_id = SPEC_ID_CONV_HO) const uint HO_SPEC = 0u;
layout(constant_id = SPEC_ID_CONV_WI) const uint WI_SPEC = 0u;
layout(constant_id = SPEC_ID_CONV_WO) const uint WO_SPEC = 0u;
layout(constant_id = SPEC_ID_DTYPE_O) const uint dtypeO = 0u;
layout(constant_id = SPEC_ID_DTYPE_I) const uint dtypeI = 0u;
layout(constant_id = SPEC_ID_DTYPE_P) const uint dtypeP = 0u;
layout(constant_id = SPEC_ID_HAS_SCALE) const uint hasScale = 0u;
layout(constant_id = SPEC_ID_HAS_BIAS) const uint hasBias = 1u;

layout(set = 0, binding = 0) restrict writeonly buffer O_BUF_F32 { float bO_f32[]; };
layout(set = 0, binding = 0) restrict writeonly buffer O_BUF_F16 { float16_t bO_f16[]; };
layout(set = 0, binding = 0) restrict writeonly buffer O_BUF_4F32 { vec4 bO_4f32[]; };
layout(set = 0, binding = 0) restrict writeonly buffer O_BUF_4F16 { f16vec4 bO_4f16[]; };
layout(set = 0, binding = 1) restrict readonly buffer I_BUF_F32 { float bI_f32[]; };
layout(set = 0, binding = 1) restrict readonly buffer I_BUF_F16 { float16_t bI_f16[]; };
layout(set = 0, binding = 1) restrict readonly buffer I_BUF_4F32 { vec4 bI_4f32[]; };
layout(set = 0, binding = 1) restrict readonly buffer I_BUF_4F16 { f16vec4 bI_4f16[]; };
layout(set = 0, binding = 2) restrict readonly buffer W_BUF_4F16 { f16vec4 bW_4f16[]; };
layout(set = 0, binding = 3) restrict readonly buffer BIAS_BUF_F32 { float bBias_f32[]; };
layout(set = 0, binding = 3) restrict readonly buffer BIAS_BUF_F16 { float16_t bBias_f16[]; };
layout(set = 0, binding = 4) restrict readonly buffer SCALE_BUF_F32 { float bScale_f32[]; };
layout(set = 0, binding = 4) restrict readonly buffer SCALE_BUF_F16 { float16_t bScale_f16[]; };
layout(set = 0, binding = 5) restrict readonly buffer RES_BUF_F32 { float bRes_f32[]; };
layout(set = 0, binding = 5) restrict readonly buffer RES_BUF_F16 { float16_t bRes_f16[]; };
layout(set = 0, binding = 5) restrict readonly buffer RES_BUF_4F32 { vec4 bRes_4f32[]; };
layout(set = 0, binding = 5) restrict readonly buffer RES_BUF_4F16 { f16vec4 bRes_4f16[]; };

layout(push_constant) uniform PushConstants {
    uint hi;
    uint wi;
    uint ho;
    uint wo;
    uint ci;
    uint co;
    uint n;
    uint splitCount;
    uint kernel;
    uint stride;
    uint batch;             // images, stacked on the dispatch z axis
} pc;

#include "conv_batch.h"

const uint tM = 16u;
const uint tN = 16u;
const uint tK = 16u;
const uint sgSize = 32u;
const uint sgCount = wgSize / sgSize;
const uint sgMCount = wgM / sgM;
const uint sgNCount = wgN / sgN;
const uint sgpMIter = sgM / tM;
const uint sgpNIter = sgN / tN;
const uint accFrags = sgpMIter * sgpNIter;
const uint CM_TILE_ELEMS = tM * tN;
const uint spatialTileW = wgN;

shared f16vec4 BsPacked[panelK * (wgN >> 2u)];
shared float Cs[directOutput ? 1u : sgCount * CM_TILE_ELEMS];
shared vec2 affineParams[directOutput ? 1u : sgCount * tM];

#define matA     coopmat<float16_t, gl_ScopeSubgroup, tM, tK, gl_MatrixUseA>
#define matB     coopmat<float16_t, gl_ScopeSubgroup, tK, tN, gl_MatrixUseB>
#define accMat32 coopmat<float, gl_ScopeSubgroup, tM, tN, gl_MatrixUseAccumulator>

// The workgroup's image within I, and within O and the residual.
uint imageInputBase = 0u;
uint imageOutputBase = 0u;

float16_t readI(uint index)
{
    index += imageInputBase;
    return dtypeI == DTYPE_F32
        ? float16_t(bI_f32[index])
        : bI_f16[index];
}

// The four elements of I from element index, a multiple of 4 with the image's base.
f16vec4 readI4(uint index)
{
    index += imageInputBase;
    return dtypeI == DTYPE_F32
        ? f16vec4(bI_4f32[index >> 2u])
        : bI_4f16[index >> 2u];
}

float readBias(uint channel)
{
    if (hasBias == 0u) return 0.0;
    return dtypeP == DTYPE_F32 ? bBias_f32[channel] : float(bBias_f16[channel]);
}
float readScale(uint channel) { return dtypeP == DTYPE_F32 ? bScale_f32[channel] : float(bScale_f16[channel]); }

float readResidual(uint i) { i += imageOutputBase; return dtypeI == DTYPE_F32 ? bRes_f32[i] : float(bRes_f16[i]); }

vec4 readResidual4(uint base)
{
    base += imageOutputBase;
    if (dtypeI == DTYPE_F32)
        return (base & 3u) == 0u
            ? bRes_4f32[base >> 2u]
            : vec4(bRes_f32[base], bRes_f32[base + 1u],
                   bRes_f32[base + 2u], bRes_f32[base + 3u]);
    return (base & 3u) == 0u
        ? vec4(bRes_4f16[base >> 2u])
        : vec4(bRes_f16[base], bRes_f16[base + 1u],
               bRes_f16[base + 2u], bRes_f16[base + 3u]);
}

float applyOutput(
    uint offset,
    float value,
    float scale,
    float bias)
{
    value = hasScale == 0u
        ? value + bias
        : fma(value, scale, bias);
    if (shortcut && residualOrder == 1u)
        value += readResidual(offset);
    value = applyActivation(value);
    if (shortcut && residualOrder == 0u)
        value += readResidual(offset);
    return value;
}

vec4 applyOutput4(
    uint offset,
    vec4 value,
    float scale,
    float bias)
{
    value = hasScale == 0u
        ? value + vec4(bias)
        : fma(value, vec4(scale), vec4(bias));
    if (shortcut && residualOrder == 1u)
        value += readResidual4(offset);
    value = applyActivation(value);
    if (shortcut && residualOrder == 0u)
        value += readResidual4(offset);
    return value;
}

void writeO(uint index, float value)
{
    index += imageOutputBase;
    if (dtypeO == DTYPE_F32)
        bO_f32[index] = value;
    else
        bO_f16[index] = float16_t(value);
}

// O's four elements from element index, a multiple of 4 with the image's base.
void writeO4(uint index, vec4 value)
{
    index = (imageOutputBase + index) >> 2u;
    if (dtypeO == DTYPE_F32)
        bO_4f32[index] = value;
    else
        bO_4f16[index] = f16vec4(value);
}

void writeOutput4(
    uint channel,
    uint n,
    uint N,
    uint validColumns,
    vec4 value,
    float scale,
    float bias)
{
    if (validColumns == 0u)
        return;

    uint base = channel * N + n;
    if (WO_SPEC != 0u && (WO_SPEC & 3u) == 0u)
    {
        if (validColumns >= 4u)
            writeO4(base, applyOutput4(base, value, scale, bias));
        return;
    }

    if (validColumns >= 4u && ((imageOutputBase + base) & 3u) == 0u)
    {
        writeO4(base, applyOutput4(base, value, scale, bias));
        return;
    }

    if (validColumns >= 1u)
        writeO(base, applyOutput(base, value.x, scale, bias));
    if (validColumns >= 2u)
        writeO(base + 1u, applyOutput(base + 1u, value.y, scale, bias));
    if (validColumns >= 3u)
        writeO(base + 2u, applyOutput(base + 2u, value.z, scale, bias));
    if (validColumns >= 4u)
        writeO(base + 3u, applyOutput(base + 3u, value.w, scale, bias));
}

void writeOutputTile(
    accMat32 acc,
    uint m0,
    uint localN0,
    uint tileRow0,
    uint tileW0,
    uint tileN0,
    uint tileValidRows,
    uint tileValidColumns,
    uint Wo,
    uint N,
    bool reuseSharedTile)
{
    uint lane = gl_SubgroupInvocationID;
    uint tileBase = gl_SubgroupID * CM_TILE_ELEMS;
    uint affineBase = gl_SubgroupID * tM;
    coopMatStore(acc, Cs, tileBase, tN, gl_CooperativeMatrixLayoutRowMajor);
    if (lane < tM)
    {
        const uint channel = m0 + lane;
        affineParams[affineBase + lane] =
            vec2(hasScale == 0u ? 1.0 : readScale(channel), readBias(channel));
    }
    controlBarrier(
        gl_ScopeSubgroup,
        gl_ScopeSubgroup,
        gl_StorageSemanticsShared,
        gl_SemanticsAcquireRelease);

    const uint vecsPerRow = tN >> 2u;
    for (uint vectorIndex = lane;
         vectorIndex < CM_TILE_ELEMS / 4u;
         vectorIndex += gl_SubgroupSize)
    {
        uint row = vectorIndex / vecsPerRow;
        uint col = (vectorIndex % vecsPerRow) * 4u;
        uint sharedBase = tileBase + row * tN + col;
        const vec4 value = vec4(
            Cs[sharedBase], Cs[sharedBase + 1u],
            Cs[sharedBase + 2u], Cs[sharedBase + 3u]);
        const uint localN = localN0 + col;
        const uint localRow = localN / spatialTileW;
        const uint localColumn = localN % spatialTileW;
        const uint valid = flatSpatial
            ? localN < tileValidColumns
                ? min(4u, tileValidColumns - localN)
                : 0u
            : localRow < tileValidRows &&
              localColumn < tileValidColumns
                ? min(4u, tileValidColumns - localColumn)
                : 0u;
        const uint globalN = flatSpatial
            ? tileN0 + localN
            : (tileRow0 + localRow) * Wo + tileW0 + localColumn;
        const vec2 affineParam = affineParams[affineBase + row];
        writeOutput4(
            m0 + row, globalN, N, valid, value,
            affineParam.x, affineParam.y);
    }

    if (reuseSharedTile)
    {
        controlBarrier(
            gl_ScopeSubgroup,
            gl_ScopeSubgroup,
            gl_StorageSemanticsShared,
            gl_SemanticsAcquireRelease);
    }
}

void writeOutputTileDirect(
    inout accMat32 acc,
    uint m0,
    uint n0,
    uint N)
{
    accMat32 biasValues;
    if (hasBias == 0u)
        biasValues = accMat32(0.0);
    else if (dtypeP == DTYPE_F32)
        coopMatLoad(
            biasValues, bBias_f32, m0, 0u,
            gl_CooperativeMatrixLayoutColumnMajor);
    else
    {
        coopmat<float16_t, gl_ScopeSubgroup, tM, tN,
                gl_MatrixUseAccumulator> biasValuesF16;
        coopMatLoad(
            biasValuesF16, bBias_f16, m0, 0u,
            gl_CooperativeMatrixLayoutColumnMajor);
        biasValues = accMat32(biasValuesF16);
    }

    accMat32 scaleValues;
    if (hasScale != 0u)
    {
        if (dtypeP == DTYPE_F32)
            coopMatLoad(
                scaleValues, bScale_f32, m0, 0u,
                gl_CooperativeMatrixLayoutColumnMajor);
        else
        {
            coopmat<float16_t, gl_ScopeSubgroup, tM, tN,
                    gl_MatrixUseAccumulator> scaleValuesF16;
            coopMatLoad(
                scaleValuesF16, bScale_f16, m0, 0u,
                gl_CooperativeMatrixLayoutColumnMajor);
            scaleValues = accMat32(scaleValuesF16);
        }
    }

    const uint outputBase = imageOutputBase + m0 * N + n0;
    accMat32 residualValues = accMat32(0.0);
    if (shortcut)
    {
        if (dtypeI == DTYPE_F32)
            coopMatLoad(
                residualValues, bRes_f32, outputBase, N,
                gl_CooperativeMatrixLayoutRowMajor);
        else
        {
            coopmat<float16_t, gl_ScopeSubgroup, tM, tN,
                    gl_MatrixUseAccumulator> residualValuesF16;
            coopMatLoad(
                residualValuesF16, bRes_f16, outputBase, N,
                gl_CooperativeMatrixLayoutRowMajor);
            residualValues = accMat32(residualValuesF16);
        }
    }

    [[unroll]]
    for (int element = 0; element < acc.length(); ++element)
    {
        float value = hasScale == 0u
            ? acc[element] + biasValues[element]
            : fma(acc[element], scaleValues[element], biasValues[element]);
        if (shortcut && residualOrder == 1u)
            value += residualValues[element];
        value = applyActivation(value);
        if (shortcut && residualOrder == 0u)
            value += residualValues[element];
        acc[element] = value;
    }

    if (dtypeO == DTYPE_F32)
        coopMatStore(
            acc, bO_f32, outputBase, N,
            gl_CooperativeMatrixLayoutRowMajor);
    else
    {
        coopmat<float16_t, gl_ScopeSubgroup, tM, tN,
                gl_MatrixUseAccumulator> outputValues =
            coopmat<float16_t, gl_ScopeSubgroup, tM, tN,
                    gl_MatrixUseAccumulator>(acc);
        coopMatStore(
            outputValues, bO_f16, outputBase, N,
            gl_CooperativeMatrixLayoutRowMajor);
    }
}

uint transformedWeightIndex(uint m, uint k, uint kTiles)
{
    uint mTile = m / tM;
    uint kTile = k / tK;
    uint row = m % tM;
    uint column = k % tK;
    return (mTile * kTiles + kTile) * (tM * tK) +
           row * tK + column;
}

// ---------------------------------------------------------------------------
// Panel fill: each fill slot is one channel, one kernel row (kh) and one
// 8-output column block of the tile. The stride-specific shader provides
// the input gather and the three column shifts (kw = 0, 1, 2).
// ---------------------------------------------------------------------------
const uint PANEL_CHANNELS = panelK / 9u;
const uint PACKED_BLOCK_COLUMNS = 8u;
const uint PACKED_BLOCKS = spatialTileW / PACKED_BLOCK_COLUMNS;
const uint PACKED_INPUT_LOADS = PANEL_CHANNELS * 3u * PACKED_BLOCKS;
const uint FILL_ITERS = (PACKED_INPUT_LOADS + wgSize - 1u) / wgSize;

// The tile and shape, set once by main().
uint gHi, gWi, gWo, gN, gTileN0, gTileRow, gTileW0;

bool channelMajorPackedLoad()
{
    return rowAlignedFlatSpatial && PACKED_BLOCKS == 2u &&
        wgSize == 2u * PANEL_CHANNELS &&
        PACKED_INPUT_LOADS == 3u * wgSize;
}

// The slot's channel within the panel, kernel row and block column.
void panelSlotCoords(uint iter, out uint localChannel, out uint kh, out uint blockColumn)
{
    const uint fill = gl_LocalInvocationID.x + iter * gl_WorkGroupSize.x;
    const uint channelStride = 3u * PACKED_BLOCKS;
    const bool channelMajor = channelMajorPackedLoad();
    localChannel = channelMajor
        ? gl_LocalInvocationID.x % PANEL_CHANNELS
        : fill / channelStride;
    const uint rowSpatial = channelMajor
        ? 0u
        : fill % channelStride;
    kh = channelMajor
        ? iter
        : rowSpatial / PACKED_BLOCKS;
    const uint block = channelMajor
        ? gl_LocalInvocationID.x / PANEL_CHANNELS
        : rowSpatial % PACKED_BLOCKS;
    blockColumn = block * PACKED_BLOCK_COLUMNS;
}

bool panelSlotActive(uint iter)
{
    return gl_LocalInvocationID.x + iter * gl_WorkGroupSize.x < PACKED_INPUT_LOADS;
}

bool panelInputCoords(uint panelBase, uint iter, uint stride, out uint centerW, out uint rowBase)
{
    const uint Hi = gHi, Wi = gWi, Wo = gWo, N = gN;
    const uint tileN0 = gTileN0, tileRow = gTileRow, tileW0 = gTileW0;
    uint localChannel, kh, blockColumn;
    panelSlotCoords(iter, localChannel, kh, blockColumn);
    const uint channel =
        panelBase / 9u + localChannel;
    const uint blockN = flatSpatial
        ? tileN0 + blockColumn
        : tileRow * Wo + tileW0 + blockColumn;
    const uint blockRow = rowAlignedFlatSpatial
        ? tileRow
        : flatSpatial
            ? blockN / Wo
            : tileRow;
    const int hIn = int(blockRow * stride) + (int(kh) - 1);
    const bool validRow =
        (rowAlignedFlatSpatial ||
         !flatSpatial || blockN < N) &&
        uint(hIn) < Hi;

    centerW = rowAlignedFlatSpatial
        ? tileW0 + blockColumn
        : flatSpatial
            ? blockN % Wo
            : tileW0 + blockColumn;
    rowBase = validRow
        ? (channel * Hi + uint(hIn)) * Wi
        : 0u;
    return validRow;
}

void panelOutputOffsets(uint iter, out uint leftBase4, out uint centerBase4, out uint rightBase4)
{
    uint localChannel, kh, blockColumn;
    panelSlotCoords(iter, localChannel, kh, blockColumn);
    const uint kBase =
        (localChannel * 9u + kh * 3u) * wgN +
        blockColumn;
    leftBase4 = kBase >> 2u;
    centerBase4 =
        (kBase + wgN) >> 2u;
    rightBase4 =
        (kBase + 2u * wgN) >> 2u;
}

PanelSlot loadPanelSlot(uint panelBase, uint iter);
void storePanelSlot(uint iter, PanelSlot slot);

void main()
{
    const uint Hi = HI_SPEC != 0u ? HI_SPEC : pc.hi;
    const uint Wi = WI_SPEC != 0u ? WI_SPEC : pc.wi;
    const uint Ho = HO_SPEC != 0u ? HO_SPEC : pc.ho;
    const uint Wo = WO_SPEC != 0u ? WO_SPEC : pc.wo;
    const uint Ci = CI_SPEC != 0u ? CI_SPEC : pc.ci;
    const uint Co = CO_SPEC != 0u ? CO_SPEC : pc.co;
    const uint N = Ho * Wo;
    const uint KK = Ci * 9u;
    const uint kTiles = KK / tK;
    const uint image = convImage(pc.batch);
    imageInputBase = image * Ci * Hi * Wi;
    imageOutputBase = image * Co * N;

    uint tileColumn = gl_WorkGroupID.x;
    uint tilesPerRow = Wo / spatialTileW + (Wo % spatialTileW != 0u ? 1u : 0u);
    uint tileN0 = tileColumn * spatialTileW;
    uint tileRow = flatSpatial
        ? tileN0 / Wo
        : tileColumn / tilesPerRow;
    uint tileW0 = flatSpatial
        ? tileN0 % Wo
        : (tileColumn % tilesPerRow) * spatialTileW;
    uint tileValidRows = 1u;
    uint tileValidColumns = flatSpatial
        ? min(spatialTileW, N - tileN0)
        : min(spatialTileW, Wo - tileW0);
    gHi = Hi;
    gWi = Wi;
    gWo = Wo;
    gN = N;
    gTileN0 = tileN0;
    gTileRow = tileRow;
    gTileW0 = tileW0;
    uint rawM = gl_WorkGroupID.y * wgM;
    uint subgroup = gl_SubgroupID;
    uint subgroupIdM = subgroup / sgNCount;
    uint subgroupIdN = subgroup % sgNCount;
    uint m0 = rawM + subgroupIdM * sgM;
    uint bTileBase = subgroupIdN * sgpNIter;

    // sgM/sgN select up to a 4x4 set of standard 16x16 cooperative-matrix
    // accumulators. Results are always exported through coopMatStore below.
    matA a[4];
    matB b[4];
    accMat32 acc32[16];
    [[unroll]]
    for (uint index = 0u; index < 16u; ++index)
        if (index < accFrags)
            acc32[index] = accMat32(0.0);

    PanelSlot staged[FILL_ITERS];
    if (prefetchPanel)
    {
        // The first panel, before the loop.
        [[unroll]]
        for (uint iter = 0u; iter < FILL_ITERS; ++iter)
            if (panelSlotActive(iter))
                storePanelSlot(iter, loadPanelSlot(0u, iter));
        barrier();
    }

    for (uint panelBase = 0u; panelBase < KK; panelBase += panelK)
    {
        const bool morePanels = panelBase + panelK < KK;
        if (!prefetchPanel)
        {
            [[unroll]]
            for (uint iter = 0u; iter < FILL_ITERS; ++iter)
                if (panelSlotActive(iter))
                    storePanelSlot(iter, loadPanelSlot(panelBase, iter));
            barrier();
        }
        else if (morePanels)
        {
            // The next panel's reads go out now and land during the multiply.
            [[unroll]]
            for (uint iter = 0u; iter < FILL_ITERS; ++iter)
                if (panelSlotActive(iter))
                    staged[iter] = loadPanelSlot(panelBase + panelK, iter);
        }

        for (uint kOffset = 0u;
             kOffset < panelK; kOffset += tK)
        {
            [[unroll]]
            for (uint nTile = 0u; nTile < 4u; ++nTile)
            {
                if (nTile < sgpNIter)
                {
                    const uint bBase =
                        kOffset * wgN +
                        (bTileBase + nTile) * tN;
                    coopMatLoad(
                        b[nTile], BsPacked,
                        bBase >> 2u,
                        wgN >> 2u,
                        gl_CooperativeMatrixLayoutRowMajor);
                }
            }

            [[unroll]]
            for (uint mTile = 0u; mTile < 4u; ++mTile)
            {
                if (mTile < sgpMIter)
                {
                    const uint m = m0 + mTile * tM;
                    const uint k = panelBase + kOffset;
                    coopMatLoad(
                        a[mTile], bW_4f16,
                        transformedWeightIndex(
                            m, k, kTiles) >> 2u,
                        tK >> 2u,
                        gl_CooperativeMatrixLayoutRowMajor);
                    [[unroll]]
                    for (uint nTile = 0u;
                         nTile < 4u; ++nTile)
                    {
                        if (nTile < sgpNIter)
                        {
                            const uint accIndex =
                                mTile * sgpNIter + nTile;
                            acc32[accIndex] = coopMatMulAdd(
                                a[mTile], b[nTile],
                                acc32[accIndex]);
                        }
                    }
                }
            }
        }

        if (!morePanels)
            continue;
        barrier();   // everyone is done with the panel before it is overwritten
        if (prefetchPanel)
        {
            [[unroll]]
            for (uint iter = 0u; iter < FILL_ITERS; ++iter)
                if (panelSlotActive(iter))
                    storePanelSlot(iter, staged[iter]);
            barrier();
        }
    }

    [[unroll]]
    for (uint mTile = 0u; mTile < 4u; ++mTile)
    {
        if (mTile < sgpMIter)
        {
            [[unroll]]
            for (uint nTile = 0u; nTile < 4u; ++nTile)
            {
                if (nTile < sgpNIter)
                {
                    uint accIndex = mTile * sgpNIter + nTile;
                    uint fragmentColumn =
                        (bTileBase + nTile) * tN;
                    if (directOutput)
                        writeOutputTileDirect(
                            acc32[accIndex],
                            m0 + mTile * tM,
                            tileN0 + fragmentColumn,
                            N);
                    else
                        writeOutputTile(
                            acc32[accIndex],
                            m0 + mTile * tM,
                            fragmentColumn,
                            tileRow,
                            tileW0,
                            tileN0,
                            tileValidRows,
                            tileValidColumns,
                            Wo,
                            N,
                            accIndex + 1u < accFrags);
                }
            }
        }
    }
}
