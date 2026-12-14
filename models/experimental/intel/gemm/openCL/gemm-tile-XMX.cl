/*=============================================================================
 gemm-tile-XMX.cl: C[M, N] = A[M, K] * B[N, K]^T, row-major (B as nn.Linear weights), matrix engines
 (cl_intel_subgroup_matrix_multiply_accumulate, fp16 operands). Built at run time by the
 Intel OpenCL runtime, so IGC compiles it.

 The same scheme as vAi's gemm-tile-XMX.comp, written with Intel's sub-group builtins
 instead of cooperative matrices: every tile is an LSC 2D block load / store
 (cl_intel_subgroup_2d_block_io) straight from global memory, no shared memory.
 A work-group of SG_ROWS x SG_COLS sub-groups owns a BM x BN block of C; each
 sub-group owns RM x RN accumulator tiles of tM x tN (BM = SG_ROWS * RM * tM,
 BN = SG_COLS * RN * tN) and walks K tK at a time.

 Per sub-group of 16 lanes (lane = column), one DPAS 8 x 16 x 16:
   A   8 x 16 fp16, 16b_8r16x1c                    lane k holds A[0..7][k]     short8
   B   16 x 16 fp16 in VNNI, from B [N, K] as dwords with transpose_32b_16r8x1c:
       row n of B is column n of B^T and its K pairs are already adjacent,
       so lane n holds { B[n][2i], B[n][2i + 1] } for i = 0..7    int8
   C   8 x 16, 16b_8r16x1c                         lane n holds C[0..7][n]     ACC_T8

 No edge handling: the host pads the buffers with zeros to
   Mp = ceil(M / BM) * BM,  Np = ceil(N / BN) * BN,  Kp = ceil(K / tK) * tK
 (Np and Kp also >= 32: a 2D block surface is at least 64 bytes wide), so A is
 [Mp, Kp], B is [Np, Kp], C is [Mp, Np] and every tile is in bounds.

 Args: C, A, B (fp16), Mp, Np, Kp.
 Global size: (Np / BN * SG_COLS * 16, Mp / BM * SG_ROWS), local (SG_COLS * 16, SG_ROWS).
 Build options (gemm::opencl::XmxParams): -DSG_ROWS -DSG_COLS -DRM -DRN, -DACC_T=float|half.
=============================================================================*/
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define tM 8
#define tN 16
#define tK 16
#define SG 16

#define BM (SG_ROWS * RM * tM)
#define BN (SG_COLS * RN * tN)

#define CAT_(a, b) a##b
#define CAT(a, b) CAT_(a, b)
#define ACC_T8 CAT(ACC_T, 8)
#define CONVERT_ACC_T8 CAT(convert_, ACC_T8)

__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(SG_COLS * SG, SG_ROWS, 1)))
__kernel void gemm(__global half* C, __global const half* A, __global const half* B, int Mp, int Np, int Kp)
{
    const int sgRow = get_local_id(1);
    const int sgCol = get_local_id(0) / SG;
    const int m0 = get_group_id(1) * BM + sgRow * RM * tM;   // this sub-group's first C row
    const int n0 = get_group_id(0) * BN + sgCol * RN * tN;   // ... and first C column

    // 2D block surfaces: width and pitch in bytes, height in rows.
    const int pitchA = Kp * (int)sizeof(half);
    const int pitchC = Np * (int)sizeof(half);

    ACC_T8 acc[RM][RN];
    __attribute__((opencl_unroll_hint))
    for (int r = 0; r < RM; ++r)
        __attribute__((opencl_unroll_hint))
        for (int c = 0; c < RN; ++c)
            acc[r][c] = (ACC_T8)(0);

    for (int k = 0; k < Kp; k += tK)
    {
        short8 a[RM];
        __attribute__((opencl_unroll_hint))
        for (int r = 0; r < RM; ++r)
            intel_sub_group_2d_block_read_16b_8r16x1c((__global void*)A, pitchA, Mp, pitchA,
                                                      (int2)(k, m0 + r * tM), (private ushort*)&a[r]);

        __attribute__((opencl_unroll_hint))
        for (int c = 0; c < RN; ++c)
        {
            int8 b;   // x in dwords: K pairs
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void*)B, pitchA, Np, pitchA,
                                                                (int2)(k / 2, n0 + c * tN), (private uint*)&b);
            __attribute__((opencl_unroll_hint))
            for (int r = 0; r < RM; ++r)
                acc[r][c] = intel_sub_group_f16_f16_matrix_mad_k16(a[r], b, acc[r][c]);
        }
    }

    __attribute__((opencl_unroll_hint))
    for (int r = 0; r < RM; ++r)
        __attribute__((opencl_unroll_hint))
        for (int c = 0; c < RN; ++c)
        {
            ushort8 c16 = as_ushort8(convert_half8(acc[r][c]));
            intel_sub_group_2d_block_write_16b_8r16x1c((__global void*)C, pitchC, Mp, pitchC,
                                                       (int2)(n0 + c * tN, m0 + r * tM), (private ushort*)&c16);
        }
}
