// attention-cm-xe3.comp's sweep over one key block at kb, included in its key loops: CM_TAIL 0 for the
// blocks wholly inside the keys, 1 for the block they end in.
        // S = Q K^T over the head dim.
        MAT_C s[BKT];
        [[unroll]] for (uint j = 0; j < BKT; j++)
            s[j] = MAT_C(0.0);
        [[unroll]] for (uint d = 0; d < DT; d++)
        {
            MAT_A q;
            coopMatLoad(q, bQ, q0 + d * TK, qStep, gl_CooperativeMatrixLayoutRowMajor);
            if (d == DT - 1u && dhTail)
                [[unroll]] for (uint i = 0; i < TM; i++)
                    q[i] = float16_t(0.0);
            [[unroll]] for (uint j = 0; j < BKT; j++)
            {
                MAT_B k;
                coopMatLoad(k, bK, kHead + (kb + j * TN) * kvStep + d * TK, kvStep, gl_CooperativeMatrixLayoutColumnMajor);
                s[j] = coopMatMulAdd(q, k, s[j]);
            }
        }

        // Online softmax per row against a reference m that trails the row's maximum: P = exp(v - m) may
        // pass 1 by e^SLACK, which fp16 holds. The rows of O are rescaled only when a maximum passes its
        // reference by more than that, or a row gets its first one: touching a row of an O tile makes the
        // compiler take the tile apart around every product, so the sweep must not do it as a rule.
        float v[BKT][TM], mNew[TM];
        bool move = false;
        [[unroll]] for (uint r = 0; r < TM; r++)
        {
            float bmax = -1.0e30;
            [[unroll]] for (uint j = 0; j < BKT; j++)
            {
                const uint key = kb + j * TN + lane;
                v[j][r] = (key >= first[r] && key < min(last[r], kEnd)) ? s[j][r] * scale : -1.0e30;
                bmax = max(bmax, v[j][r]);
            }
            bmax = subgroupMax(bmax);
            mNew[r] = (bmax > mRun[r] + SLACK) ? bmax : mRun[r];
            move = move || mNew[r] != mRun[r];
        }
        if (move)   // the same on every lane
            [[unroll]] for (uint r = 0; r < TM; r++)
            {
                const float f = exp(mRun[r] - mNew[r]);
                lRun[r] *= f;
                [[unroll]] for (uint t = 0; t < DT; t++)
                    acc[t][r] = acc[t][r] * f;
                mRun[r] = mNew[r];
            }

        // p[j][r] is this lane's column of P.
        float p[BKT][TM];
        [[unroll]] for (uint r = 0; r < TM; r++)
        {
            float sum = 0.0;
            [[unroll]] for (uint j = 0; j < BKT; j++)
            {
                const float16_t ph = (v[j][r] > -1.0e29) ? float16_t(exp(v[j][r] - mRun[r])) : float16_t(0.0);
                p[j][r] = float(ph);
                sum += float(ph);
            }
            lRun[r] += subgroupAdd(sum);
        }

        // O += P V.
        [[unroll]] for (uint j = 0; j < BKT; j++)
        {
#if CM_TAIL
            // The block the keys end in: a tile that runs past them reads V from d rows back, every row it
            // loads a key's, and P's columns shift with it, the first d (the tile before took those keys)
            // zero. Past the keys lies whatever the buffer holds, and a P of 0 does not cancel a NaN.
            const uint r0 = kb + j * TK;
            const uint d = (r0 + TK > keys) ? min(r0 + TK - keys, r0) : 0u;
            const uint c0 = aLane >= d ? aLane - d : 0u, c1 = aLane + 1u >= d ? aLane + 1u - d : 0u;
#else
            const uint r0 = kb + j * TK, d = 0u, c0 = aLane, c1 = aLane + 1u;
#endif
            MAT_A pa;
            [[unroll]] for (uint i = 0; i < TM / 2u; i++)
            {
                const float e0 = subgroupShuffle(p[j][2u * i], c0), e1 = subgroupShuffle(p[j][2u * i + 1u], c0);
                const float g0 = subgroupShuffle(p[j][2u * i], c1), g1 = subgroupShuffle(p[j][2u * i + 1u], c1);
#if CM_TAIL
                pa[2u * i] = aLane >= d ? float16_t(lane < 8u ? e0 : e1) : float16_t(0.0);
                pa[2u * i + 1u] = aLane + 1u >= d ? float16_t(lane < 8u ? g0 : g1) : float16_t(0.0);
#else
                pa[2u * i] = float16_t(lane < 8u ? e0 : e1);
                pa[2u * i + 1u] = float16_t(lane < 8u ? g0 : g1);
#endif
            }
            [[unroll]] for (uint t = 0; t < DT; t++)
            {
                MAT_B vb;
                coopMatLoad(vb, bV, vHead + (r0 - d) * kvStep + t * TN, kvStep, gl_CooperativeMatrixLayoutRowMajor);
                acc[t] = coopMatMulAdd(pa, vb, acc[t]);
            }
        }
