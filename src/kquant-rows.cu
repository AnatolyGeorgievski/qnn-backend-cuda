#include "set-rows.cuh"
#include "cpy.cuh"
#include "cpy-utils.cuh"

// Эталон ggml-quants.c, тот же текст. На устройстве байты совпали с CPU.
#define GROUP_MAX_EPS 1e-15f
struct q4k_lay {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[K_SCALE_SIZE];
    uint8_t qs[QK_K/2];
};
struct q6k_lay {
    uint8_t ql[QK_K/2];
    uint8_t qh[QK_K/4];
    int8_t scales[QK_K/16];
    uint16_t d;
};
__device__ static inline uint32_t kq_fp32_to_bits(float f){ uint32_t u; memcpy(&u,&f,4); return u; }
__device__ static inline float kq_fp32_from_bits(uint32_t u){ float f; memcpy(&f,&u,4); return f; }
__device__ static inline uint16_t kq_fp32_to_fp16(float f) {
    const float scale_to_inf = 0x1.0p+112f;
    const float scale_to_zero = 0x1.0p-110f;
    float base = (fabsf(f) * scale_to_inf) * scale_to_zero;
    const uint32_t w = kq_fp32_to_bits(f);
    const uint32_t shl1_w = w + w;
    const uint32_t sign = w & 0x80000000u;
    uint32_t bias = shl1_w & 0xFF000000u;
    if (bias < 0x71000000u) bias = 0x71000000u;
    base = kq_fp32_from_bits((bias >> 1) + 0x07800000u) + base;
    const uint32_t bits = kq_fp32_to_bits(base);
    const uint32_t exp_bits = (bits >> 13) & 0x00007C00u;
    const uint32_t mantissa_bits = bits & 0x00000FFFu;
    const uint32_t nonsign = exp_bits + mantissa_bits;
    return (uint16_t)((sign >> 16) | (shl1_w > 0xFF000000u ? 0x7E00u : nonsign));
}
__device__ static inline float kq_fp16_to_fp32(uint16_t h) {
    const uint32_t w = (uint32_t) h << 16;
    const uint32_t sign = w & 0x80000000u;
    const uint32_t two_w = w + w;
    const uint32_t exp_offset = 0xE0u << 23;
    const float exp_scale = 0x1.0p-112f;
    const float normalized_value = kq_fp32_from_bits((two_w >> 4) + exp_offset) * exp_scale;
    const uint32_t magic_mask = 126u << 23;
    const float denormalized_value = kq_fp32_from_bits((two_w >> 17) | magic_mask) - 0.5f;
    const uint32_t denormalized_cutoff = 1u << 27;
    const uint32_t result = sign | (two_w < denormalized_cutoff ? kq_fp32_to_bits(denormalized_value) : kq_fp32_to_bits(normalized_value));
    return kq_fp32_from_bits(result);
}

__device__ static inline int nearest_int(float fval) {
    
    float val = fval + 12582912.f;
    int i; memcpy(&i, &val, sizeof(int));
    return (i & 0x007fffff) - 0x00400000;
}

__device__ static float make_qx_quants(int n, int nmax, const float *  x, int8_t *  L, int rmse_type,
        const float *  qw) {
    float max = 0;
    float amax = 0;
    for (int i = 0; i < n; ++i) {
        float ax = fabsf(x[i]);
        if (ax > amax) { amax = ax; max = x[i]; }
    }
    if (amax < GROUP_MAX_EPS) { // all zero
        for (int i = 0; i < n; ++i) {
            L[i] = 0;
        }
        return 0.f;
    }
    float iscale = -nmax / max;
    if (rmse_type == 0) {
        for (int i = 0; i < n; ++i) {
            int l = nearest_int(iscale * x[i]);
            L[i] = nmax + MAX(-nmax, MIN(nmax-1, l));
        }
        return 1/iscale;
    }
    bool return_early = false;
    if (rmse_type < 0) {
        rmse_type = -rmse_type;
        return_early = true;
    }
    float sumlx = 0;
    float suml2 = 0;
#ifdef HAVE_BUGGY_APPLE_LINKER
    // use 'volatile' to prevent unroll and work around a bug in Apple ld64 1015.7
    for (volatile int i = 0; i < n; ++i) {
#else
    for (int i = 0; i < n; ++i) {
#endif
        int l = nearest_int(iscale * x[i]);
        l = MAX(-nmax, MIN(nmax-1, l));
        L[i] = l + nmax;
        float w = qw ? qw[i] : rmse_type == 1 ? x[i] * x[i] : rmse_type == 2 ? 1 : rmse_type == 3 ? fabsf(x[i]) : sqrtf(fabsf(x[i]));
        sumlx += w*x[i]*l;
        suml2 += w*l*l;
    }
    float scale = suml2 ? sumlx/suml2 : 0.0f;
    if (return_early) return suml2 > 0 ? 0.5f*(scale + 1/iscale) : 1/iscale;
    float best = scale * sumlx;
    for (int is = -9; is <= 9; ++is) {
        if (is == 0) {
            continue;
        }
        iscale = -(nmax + 0.1f*is) / max;
        sumlx = suml2 = 0;
        for (int i = 0; i < n; ++i) {
            int l = nearest_int(iscale * x[i]);
            l = MAX(-nmax, MIN(nmax-1, l));
            float w = qw ? qw[i] : rmse_type == 1 ? x[i] * x[i] : rmse_type == 2 ? 1 : rmse_type == 3 ? fabsf(x[i]) : sqrtf(fabsf(x[i]));
            sumlx += w*x[i]*l;
            suml2 += w*l*l;
        }
        if (suml2 > 0 && sumlx*sumlx > best*suml2) {
            for (int i = 0; i < n; ++i) {
                int l = nearest_int(iscale * x[i]);
                L[i] = nmax + MAX(-nmax, MIN(nmax-1, l));
            }
            scale = sumlx/suml2; best = scale*sumlx;
        }
    }
    return scale;
}

__device__ static float make_qkx2_quants(int n, int nmax, const float *  x, const float *  weights,
        uint8_t *  L, float *  the_min, uint8_t *  Laux,
        float rmin, float rdelta, int nstep, bool use_mad) {
    float min = x[0];
    float max = x[0];
    float sum_w = weights[0];
    float sum_x = sum_w * x[0];
#ifdef HAVE_BUGGY_APPLE_LINKER
    // use 'volatile' to prevent unroll and work around a bug in Apple ld64 1015.7
    for (volatile int i = 1; i < n; ++i) {
#else
    for (int i = 1; i < n; ++i) {
#endif
        if (x[i] < min) min = x[i];
        if (x[i] > max) max = x[i];
        float w = weights[i];
        sum_w += w;
        sum_x += w * x[i];
    }
    if (min > 0) min = 0;
    if (max == min) {
        for (int i = 0; i < n; ++i) L[i] = 0;
        *the_min = -min;
        return 0.f;
    }
    float iscale = nmax/(max - min);
    float scale = 1/iscale;
    float best_error = 0;
    for (int i = 0; i < n; ++i) {
        int l = nearest_int(iscale*(x[i] - min));
        L[i] = MAX(0, MIN(nmax, l));
        float diff = scale * L[i] + min - x[i];
        diff = use_mad ? fabsf(diff) : diff * diff;
        float w = weights[i];
        best_error += w * diff;
    }
    if (nstep < 1) {
        *the_min = -min;
        return scale;
    }
    for (int is = 0; is <= nstep; ++is) {
        iscale = (rmin + rdelta*is + nmax)/(max - min);
        float sum_l = 0, sum_l2 = 0, sum_xl = 0;
        for (int i = 0; i < n; ++i) {
            int l = nearest_int(iscale*(x[i] - min));
            l = MAX(0, MIN(nmax, l));
            Laux[i] = l;
            float w = weights[i];
            sum_l += w*l;
            sum_l2 += w*l*l;
            sum_xl += w*l*x[i];
        }
        float D = sum_w * sum_l2 - sum_l * sum_l;
        if (D > 0) {
            float this_scale = (sum_w * sum_xl - sum_x * sum_l)/D;
            float this_min   = (sum_l2 * sum_x - sum_l * sum_xl)/D;
            if (this_min > 0) {
                this_min = 0;
                this_scale = sum_xl / sum_l2;
            }
            float cur_error = 0;
            for (int i = 0; i < n; ++i) {
                float diff = this_scale * Laux[i] + this_min - x[i];
                diff = use_mad ? fabsf(diff) : diff * diff;
                float w = weights[i];
                cur_error += w * diff;
            }
            if (cur_error < best_error) {
                for (int i = 0; i < n; ++i) {
                    L[i] = Laux[i];
                }
                best_error = cur_error;
                scale = this_scale;
                min = this_min;
            }
        }
    }
    *the_min = -min;
    return scale;
}

__device__ static inline void get_scale_min_k4(int j, const uint8_t *  q, uint8_t *  d, uint8_t *  m) {
    if (j < 4) {
        *d = q[j] & 63; *m = q[j + 4] & 63;
    } else {
        *d = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4);
        *m = (q[j+4] >>  4) | ((q[j-0] >> 6) << 4);
    }
}

__device__ static void quantize_row_q4_K_ref(const float *  x, q4k_lay *  y, int64_t k) {
    
    const int nb = k / QK_K;

    uint8_t L[QK_K];
    uint8_t Laux[32];
    float   weights[32];
    float mins[QK_K/32];
    float scales[QK_K/32];

    for (int i = 0; i < nb; i++) {
        float max_scale = 0; // as we are deducting the min, scales are always positive
        float max_min = 0;
        for (int j = 0; j < QK_K/32; ++j) {
            //scales[j] = make_qkx1_quants(32, 15, x + 32*j, L + 32*j, &mins[j], 9, 0.5f);
            float sum_x2 = 0;
            for (int l = 0; l < 32; ++l) sum_x2 += x[32*j + l] * x[32*j + l];
            float av_x = sqrtf(sum_x2/32);
            for (int l = 0; l < 32; ++l) weights[l] = av_x + fabsf(x[32*j + l]);
            scales[j] = make_qkx2_quants(32, 15, x + 32*j, weights, L + 32*j, &mins[j], Laux, -1.f, 0.1f, 20, false);
            float scale = scales[j];
            if (scale > max_scale) {
                max_scale = scale;
            }
            float min = mins[j];
            if (min > max_min) {
                max_min = min;
            }
        }

        float inv_scale = max_scale > 0 ? 63.f/max_scale : 0.f;
        float inv_min   = max_min   > 0 ? 63.f/max_min   : 0.f;
        for (int j = 0; j < QK_K/32; ++j) {
            uint8_t ls = nearest_int(inv_scale*scales[j]);
            uint8_t lm = nearest_int(inv_min*mins[j]);
            ls = MIN(63, ls);
            lm = MIN(63, lm);
            if (j < 4) {
                y[i].scales[j] = ls;
                y[i].scales[j+4] = lm;
            } else {
                y[i].scales[j+4] = (ls & 0xF) | ((lm & 0xF) << 4);
                y[i].scales[j-4] |= ((ls >> 4) << 6);
                y[i].scales[j-0] |= ((lm >> 4) << 6);
            }
        }
        y[i].d = kq_fp32_to_fp16(max_scale/63.f);
        y[i].dmin = kq_fp32_to_fp16(max_min/63.f);

        uint8_t sc, m;
        for (int j = 0; j < QK_K/32; ++j) {
            get_scale_min_k4(j, y[i].scales, &sc, &m);
            const float d = kq_fp16_to_fp32(y[i].d) * sc;
            if (!d) continue;
            const float dm = kq_fp16_to_fp32(y[i].dmin) * m;
            for (int ii = 0; ii < 32; ++ii) {
                int l = nearest_int((x[32*j + ii] + dm)/d);
                l = MAX(0, MIN(15, l));
                L[32*j + ii] = l;
            }
        }

        uint8_t * q = y[i].qs;
        for (int j = 0; j < QK_K; j += 64) {
            for (int l = 0; l < 32; ++l) q[l] = L[j + l] | (L[j + l + 32] << 4);
            q += 32;
        }

        x += QK_K;
    }
}

__device__ static void quantize_row_q6_K_ref(const float *  x, q6k_lay *  y, int64_t k) {
    
    const int64_t nb = k / QK_K;

    int8_t L[QK_K];
    float   scales[QK_K/16];

    for (int i = 0; i < nb; i++) {

        float max_scale = 0;
        float max_abs_scale = 0;

        for (int ib = 0; ib < QK_K/16; ++ib) {

            const float scale = make_qx_quants(16, 32, x + 16*ib, L + 16*ib, 1, NULL);
            scales[ib] = scale;

            const float abs_scale = fabsf(scale);
            if (abs_scale > max_abs_scale) {
                max_abs_scale = abs_scale;
                max_scale = scale;
            }

        }

        if (max_abs_scale < GROUP_MAX_EPS) {
            memset(&y[i], 0, sizeof(q6k_lay));
            y[i].d = kq_fp32_to_fp16(0.f);
            x += QK_K;
            continue;
        }

        float iscale = -128.f/max_scale;
        y[i].d = kq_fp32_to_fp16(1/iscale);
        for (int ib = 0; ib < QK_K/16; ++ib) {
            y[i].scales[ib] = MIN(127, nearest_int(iscale*scales[ib]));
        }

        for (int j = 0; j < QK_K/16; ++j) {
            float d = kq_fp16_to_fp32(y[i].d) * y[i].scales[j];
            if (!d) {
                continue;
            }
            for (int ii = 0; ii < 16; ++ii) {
                int l = nearest_int(x[16*j + ii]/d);
                l = MAX(-32, MIN(31, l));
                L[16*j + ii] = l + 32;
            }
        }

        uint8_t *  ql = y[i].ql;
        uint8_t *  qh = y[i].qh;
        for (int j = 0; j < QK_K; j += 128) {
            for (int l = 0; l < 32; ++l) {
                const uint8_t q1 = L[j + l +  0] & 0xF;
                const uint8_t q2 = L[j + l + 32] & 0xF;
                const uint8_t q3 = L[j + l + 64] & 0xF;
                const uint8_t q4 = L[j + l + 96] & 0xF;
                ql[l+ 0] = q1 | (q3 << 4);
                ql[l+32] = q2 | (q4 << 4);
                qh[l] = (L[j + l] >> 4) | ((L[j + l + 32] >> 4) << 2) | ((L[j + l + 64] >> 4) << 4) | ((L[j + l + 96] >> 4) << 6);
            }
            ql += 64;
            qh += 32;
        }

        x += QK_K;
    }
}

static __device__ void quantize_f32_q4_K_block(const float * x, block_q4_K * dst) {
    q4k_lay y;
    quantize_row_q4_K_ref(x, &y, QK_K);
    memcpy(dst, &y, sizeof y);
}
static __device__ void quantize_f32_q6_K_block(const float * x, block_q6_K * dst) {
    q6k_lay y;
    quantize_row_q6_K_ref(x, &y, QK_K);
    memcpy(dst, &y, sizeof y);
}


template <typename src_t, typename idx_t, typename block_type, void (*quantize_func)(const float *, block_type *)>
static __global__ void k_set_rows_kquant(const src_t * __restrict__ src0,
                                         const idx_t * __restrict__ src1,
                                         block_type * __restrict__ dst,
                                         const int64_t ne_total,
                                         const int64_t ne10, const int64_t ne11, const int64_t ne12, const int64_t ne13,
                                         const int64_t s01, const int64_t s02, const int64_t s03,
                                         const int64_t s10, const int64_t s11, const int64_t s12,
                                         const int64_t s1, const int64_t s2, const int64_t s3,
                                         const uint3 ne00, const uint3 ne01, const uint3 ne02,
                                         const uint3 ne11_fd, const uint3 ne12_fd) {
    const int64_t i = int64_t(blockDim.x) * blockIdx.x + threadIdx.x;
    if (i >= ne_total) return;
    constexpr int qk = QK_K;
    const int64_t i_base = i * qk;
    uint32_t tmpi = (uint32_t) i_base;
    uint2 div_mod = fast_div_modulo(tmpi, ne00);
    const int64_t i00 = div_mod.y;
    tmpi = div_mod.x;
    div_mod = fast_div_modulo(tmpi, ne01);
    const int64_t i01 = div_mod.y;
    tmpi = div_mod.x;
    div_mod = fast_div_modulo(tmpi, ne02);
    const int64_t i02 = div_mod.y;
    const int64_t i03 = div_mod.x;
    const int64_t i12 = fastmodulo((uint32_t) i03, ne12_fd);
    const int64_t i11 = fastmodulo((uint32_t) i02, ne11_fd);
    const int64_t i10 = i01;
    const int64_t dst_row = *(src1 + i10*s10 + i11*s11 + i12*s12);
    const src_t * src_block = src0 + i01*s01 + i02*s02 + i03*s03 + i00;
    block_type * dst_block = dst + (dst_row*s1 + i02*s2 + i03*s3) / sizeof(block_type) + i00 / qk;
    float tmp[qk];
    const float * xp;
    if constexpr (std::is_same<src_t, float>::value) {
        xp = src_block;
    } else {
        for (int j = 0; j < qk; ++j) tmp[j] = ggml_cuda_cast<float>(src_block[j]);
        xp = tmp;
    }
    quantize_func(xp, dst_block);
    GGML_UNUSED(ne10); GGML_UNUSED(ne11); GGML_UNUSED(ne12); GGML_UNUSED(ne13);
}

template <typename src_t, typename idx_t, typename block_type, void (*quantize_func)(const float *, block_type *)>
static void launch_kquant(const src_t * src0_d, const idx_t * src1_d, block_type * dst_d,
        int64_t ne00, int64_t ne01, int64_t ne02, int64_t ne03,
        int64_t ne10, int64_t ne11, int64_t ne12, int64_t ne13,
        size_t nb01, size_t nb02, size_t nb03,
        size_t nb10, size_t nb11, size_t nb12,
        size_t nb1, size_t nb2, size_t nb3, cudaStream_t stream) {
    GGML_ASSERT(ne00 % QK_K == 0);
    const int64_t ne_total = (ne00 * ne01 * ne02 * ne03) / QK_K;
    const int blocks = (ne_total + CUDA_SET_ROWS_BLOCK_SIZE - 1) / CUDA_SET_ROWS_BLOCK_SIZE;
    const int64_t s01 = nb01/sizeof(src_t), s02 = nb02/sizeof(src_t), s03 = nb03/sizeof(src_t);
    const int64_t s10 = nb10/sizeof(idx_t), s11 = nb11/sizeof(idx_t), s12 = nb12/sizeof(idx_t);
    if (ne_total <= 0) return;
    k_set_rows_kquant<src_t, idx_t, block_type, quantize_func><<<blocks, CUDA_SET_ROWS_BLOCK_SIZE, 0, stream>>>(
        src0_d, src1_d, dst_d, ne_total, ne10, ne11, ne12, ne13,
        s01, s02, s03, s10, s11, s12, nb1, nb2, nb3,
        init_fastdiv_values((uint32_t) ne00), init_fastdiv_values((uint32_t) ne01), init_fastdiv_values((uint32_t) ne02),
        init_fastdiv_values((uint32_t) ne11), init_fastdiv_values((uint32_t) ne12));
}

void ggml_cuda_set_rows_kquant(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_TENSOR_BINARY_OP_LOCALS
    cudaStream_t stream = ctx.stream();
    const bool f16 = src0->type == GGML_TYPE_F16;
    const bool i64 = src1->type == GGML_TYPE_I64;
    const bool q6  = dst->type == GGML_TYPE_Q6_K;
    if (!f16 && i64 && !q6)
        launch_kquant<float, int64_t, block_q4_K, quantize_f32_q4_K_block>((const float*)src0->data, (const int64_t*)src1->data, (block_q4_K*)dst->data, ne00,ne01,ne02,ne03, ne10,ne11,ne12,ne13, nb01,nb02,nb03, nb10,nb11,nb12, nb1,nb2,nb3, stream);
    else if (!f16 && !i64 && !q6)
        launch_kquant<float, int32_t, block_q4_K, quantize_f32_q4_K_block>((const float*)src0->data, (const int32_t*)src1->data, (block_q4_K*)dst->data, ne00,ne01,ne02,ne03, ne10,ne11,ne12,ne13, nb01,nb02,nb03, nb10,nb11,nb12, nb1,nb2,nb3, stream);
    else if (!f16 && i64 && q6)
        launch_kquant<float, int64_t, block_q6_K, quantize_f32_q6_K_block>((const float*)src0->data, (const int64_t*)src1->data, (block_q6_K*)dst->data, ne00,ne01,ne02,ne03, ne10,ne11,ne12,ne13, nb01,nb02,nb03, nb10,nb11,nb12, nb1,nb2,nb3, stream);
    else if (!f16 && !i64 && q6)
        launch_kquant<float, int32_t, block_q6_K, quantize_f32_q6_K_block>((const float*)src0->data, (const int32_t*)src1->data, (block_q6_K*)dst->data, ne00,ne01,ne02,ne03, ne10,ne11,ne12,ne13, nb01,nb02,nb03, nb10,nb11,nb12, nb1,nb2,nb3, stream);
    else if (f16 && i64 && !q6)
        launch_kquant<half, int64_t, block_q4_K, quantize_f32_q4_K_block>((const half*)src0->data, (const int64_t*)src1->data, (block_q4_K*)dst->data, ne00,ne01,ne02,ne03, ne10,ne11,ne12,ne13, nb01,nb02,nb03, nb10,nb11,nb12, nb1,nb2,nb3, stream);
    else if (f16 && !i64 && !q6)
        launch_kquant<half, int32_t, block_q4_K, quantize_f32_q4_K_block>((const half*)src0->data, (const int32_t*)src1->data, (block_q4_K*)dst->data, ne00,ne01,ne02,ne03, ne10,ne11,ne12,ne13, nb01,nb02,nb03, nb10,nb11,nb12, nb1,nb2,nb3, stream);
    else if (f16 && i64 && q6)
        launch_kquant<half, int64_t, block_q6_K, quantize_f32_q6_K_block>((const half*)src0->data, (const int64_t*)src1->data, (block_q6_K*)dst->data, ne00,ne01,ne02,ne03, ne10,ne11,ne12,ne13, nb01,nb02,nb03, nb10,nb11,nb12, nb1,nb2,nb3, stream);
    else
        launch_kquant<half, int32_t, block_q6_K, quantize_f32_q6_K_block>((const half*)src0->data, (const int32_t*)src1->data, (block_q6_K*)dst->data, ne00,ne01,ne02,ne03, ne10,ne11,ne12,ne13, nb01,nb02,nb03, nb10,nb11,nb12, nb1,nb2,nb3, stream);
}

template <typename src_t, typename block_t, void (*quant)(const float *, block_t *)>
static __global__ void cpy_flt_kquant(const char * cx, char * cdst, const int64_t ne,
                                      const int64_t ne00, const int64_t ne01, const int64_t ne02,
                                      const int64_t nb00, const int64_t nb01, const int64_t nb02, const int64_t nb03,
                                      const int64_t ne10, const int64_t ne11, const int64_t ne12,
                                      const int64_t nb10, const int64_t nb11, const int64_t nb12, const int64_t nb13) {
    const int64_t qk = QK_K;
    const int64_t i = ((int64_t) blockDim.x * blockIdx.x + threadIdx.x) * qk;
    if (i >= ne) {
        return;
    }

    const int64_t i03 = i / (ne00 * ne01 * ne02);
    const int64_t i02 = (i - i03 * ne00 * ne01 * ne02) / (ne00 * ne01);
    const int64_t i01 = (i - i03 * ne00 * ne01 * ne02 - i02 * ne01 * ne00) / ne00;
    const int64_t i00 = i - i03 * ne00 * ne01 * ne02 - i02 * ne01 * ne00 - i01 * ne00;
    const int64_t x_offset = i00 * nb00 + i01 * nb01 + i02 * nb02 + i03 * nb03;

    const int64_t i13 = i / (ne10 * ne11 * ne12);
    const int64_t i12 = (i - i13 * ne10 * ne11 * ne12) / (ne10 * ne11);
    const int64_t i11 = (i - i13 * ne10 * ne11 * ne12 - i12 * ne10 * ne11) / ne10;
    const int64_t i10 = i - i13 * ne10 * ne11 * ne12 - i12 * ne10 * ne11 - i11 * ne10;
    const int64_t dst_offset = (i10 / qk) * nb10 + i11 * nb11 + i12 * nb12 + i13 * nb13;

    const src_t * x = (const src_t *) (cx + x_offset);
    if constexpr (std::is_same<src_t, float>::value) {
        quant(x, (block_t *) (cdst + dst_offset));
    } else {
        float tmp[QK_K];
        for (int j = 0; j < QK_K; ++j) {
            tmp[j] = ggml_cuda_cast<float>(x[j]);
        }
        quant(tmp, (block_t *) (cdst + dst_offset));
    }
}

template <typename src_t, typename block_t, void (*quant)(const float *, block_t *)>
static void launch_cpy_kquant(const char * cx, char * cdst, int64_t ne,
                              int64_t ne00, int64_t ne01, int64_t ne02,
                              int64_t nb00, int64_t nb01, int64_t nb02, int64_t nb03,
                              int64_t ne10, int64_t ne11, int64_t ne12,
                              int64_t nb10, int64_t nb11, int64_t nb12, int64_t nb13,
                              cudaStream_t stream) {
    GGML_ASSERT(ne % QK_K == 0);
    GGML_ASSERT(nb00 == (int64_t) sizeof(src_t));
    const int64_t num_blocks = (ne / QK_K + CUDA_CPY_BLOCK_SIZE - 1) / CUDA_CPY_BLOCK_SIZE;
    GGML_ASSERT(num_blocks <= INT_MAX);
    cpy_flt_kquant<src_t, block_t, quant><<<num_blocks, CUDA_CPY_BLOCK_SIZE, 0, stream>>>(
        cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13);
}

void ggml_cuda_cpy_kquant(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, ggml_tensor * src1) {
    const int64_t ne = ggml_nelements(src0);
    const int64_t ne00 = src0->ne[0], ne01 = src0->ne[1], ne02 = src0->ne[2];
    const int64_t nb00 = src0->nb[0], nb01 = src0->nb[1], nb02 = src0->nb[2], nb03 = src0->nb[3];
    const int64_t ne10 = src1->ne[0], ne11 = src1->ne[1], ne12 = src1->ne[2];
    const int64_t nb10 = src1->nb[0], nb11 = src1->nb[1], nb12 = src1->nb[2], nb13 = src1->nb[3];
    const char * cx = (const char *) src0->data;
    char * cdst = (char *) src1->data;
    cudaStream_t stream = ctx.stream();
    const bool q6 = src1->type == GGML_TYPE_Q6_K;

    if (src0->type == GGML_TYPE_F32 && !q6) {
        launch_cpy_kquant<float, block_q4_K, quantize_f32_q4_K_block>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
    } else if (src0->type == GGML_TYPE_F32 && q6) {
        launch_cpy_kquant<float, block_q6_K, quantize_f32_q6_K_block>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
    } else if (src0->type == GGML_TYPE_F16 && !q6) {
        launch_cpy_kquant<half, block_q4_K, quantize_f32_q4_K_block>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
    } else if (src0->type == GGML_TYPE_F16 && q6) {
        launch_cpy_kquant<half, block_q6_K, quantize_f32_q6_K_block>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
    } else if (src0->type == GGML_TYPE_BF16 && !q6) {
        launch_cpy_kquant<nv_bfloat16, block_q4_K, quantize_f32_q4_K_block>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
    } else {
        launch_cpy_kquant<nv_bfloat16, block_q6_K, quantize_f32_q6_K_block>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
    }
}

// Как quantize_row_q8_0 на AVX: id = 127/max, округление до чётного.
// roundf (от нуля) на bf16 попадает в .5 и даёт другой код.
static __device__ void quantize_f32_q8_0_even(const float * __restrict__ x, block_q8_0 * __restrict__ y) {
    float amax = 0.0f;
    for (int j = 0; j < QK8_0; ++j) {
        amax = fmaxf(amax, fabsf(x[j]));
    }
    const float d = amax / 127.f;
    const float id = amax != 0.0f ? 127.f / amax : 0.0f;
    y->d = d;
    for (int j = 0; j < QK8_0; ++j) {
        y->qs[j] = (int8_t) rintf(x[j] * id);
    }
}

// f16 / bf16 → q4_0, q4_1, q5_0, q5_1, q8_0. В общем файле -use_fast_math сдвигает шкалу.
template <typename src_t, typename block_t, int qk, void (*quant)(const float *, block_t *)>
static __global__ void cpy_flt_q(const char * cx, char * cdst, const int64_t ne,
                                 const int64_t ne00, const int64_t ne01, const int64_t ne02,
                                 const int64_t nb00, const int64_t nb01, const int64_t nb02, const int64_t nb03,
                                 const int64_t ne10, const int64_t ne11, const int64_t ne12,
                                 const int64_t nb10, const int64_t nb11, const int64_t nb12, const int64_t nb13) {
    const int64_t i = ((int64_t) blockDim.x * blockIdx.x + threadIdx.x) * qk;
    if (i >= ne) {
        return;
    }

    const int64_t i03 = i / (ne00 * ne01 * ne02);
    const int64_t i02 = (i - i03 * ne00 * ne01 * ne02) / (ne00 * ne01);
    const int64_t i01 = (i - i03 * ne00 * ne01 * ne02 - i02 * ne01 * ne00) / ne00;
    const int64_t i00 = i - i03 * ne00 * ne01 * ne02 - i02 * ne01 * ne00 - i01 * ne00;
    const int64_t x_offset = i00 * nb00 + i01 * nb01 + i02 * nb02 + i03 * nb03;

    const int64_t i13 = i / (ne10 * ne11 * ne12);
    const int64_t i12 = (i - i13 * ne10 * ne11 * ne12) / (ne10 * ne11);
    const int64_t i11 = (i - i13 * ne10 * ne11 * ne12 - i12 * ne10 * ne11) / ne10;
    const int64_t i10 = i - i13 * ne10 * ne11 * ne12 - i12 * ne10 * ne11 - i11 * ne10;
    const int64_t dst_offset = (i10 / qk) * nb10 + i11 * nb11 + i12 * nb12 + i13 * nb13;

    const src_t * x = (const src_t *) (cx + x_offset);
    float tmp[qk];
    for (int j = 0; j < qk; ++j) {
        tmp[j] = ggml_cuda_cast<float>(x[j]);
    }
    quant(tmp, (block_t *) (cdst + dst_offset));
}

template <typename src_t, typename block_t, int qk, void (*quant)(const float *, block_t *)>
static void launch_cpy_flt_q(const char * cx, char * cdst, int64_t ne,
                             int64_t ne00, int64_t ne01, int64_t ne02,
                             int64_t nb00, int64_t nb01, int64_t nb02, int64_t nb03,
                             int64_t ne10, int64_t ne11, int64_t ne12,
                             int64_t nb10, int64_t nb11, int64_t nb12, int64_t nb13,
                             cudaStream_t stream) {
    GGML_ASSERT(ne % qk == 0);
    GGML_ASSERT(nb00 == (int64_t) sizeof(src_t));
    const int64_t num_blocks = (ne / qk + CUDA_CPY_BLOCK_SIZE - 1) / CUDA_CPY_BLOCK_SIZE;
    GGML_ASSERT(num_blocks <= INT_MAX);
    cpy_flt_q<src_t, block_t, qk, quant><<<num_blocks, CUDA_CPY_BLOCK_SIZE, 0, stream>>>(
        cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13);
}

void ggml_cuda_cpy_flt_q(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, ggml_tensor * src1) {
    const int64_t ne = ggml_nelements(src0);
    const int64_t ne00 = src0->ne[0], ne01 = src0->ne[1], ne02 = src0->ne[2];
    const int64_t nb00 = src0->nb[0], nb01 = src0->nb[1], nb02 = src0->nb[2], nb03 = src0->nb[3];
    const int64_t ne10 = src1->ne[0], ne11 = src1->ne[1], ne12 = src1->ne[2];
    const int64_t nb10 = src1->nb[0], nb11 = src1->nb[1], nb12 = src1->nb[2], nb13 = src1->nb[3];
    const char * cx = (const char *) src0->data;
    char * cdst = (char *) src1->data;
    cudaStream_t stream = ctx.stream();
    const bool f16 = src0->type == GGML_TYPE_F16;

    if (f16 && src1->type == GGML_TYPE_Q4_0) {
        launch_cpy_flt_q<half, block_q4_0, QK4_0, quantize_f32_q4_0_block>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
    } else if (f16 && src1->type == GGML_TYPE_Q4_1) {
        launch_cpy_flt_q<half, block_q4_1, QK4_1, quantize_f32_q4_1_block>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
    } else if (f16 && src1->type == GGML_TYPE_Q5_0) {
        launch_cpy_flt_q<half, block_q5_0, QK5_0, quantize_f32_q5_0_block>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
    } else if (f16 && src1->type == GGML_TYPE_Q5_1) {
        launch_cpy_flt_q<half, block_q5_1, QK5_1, quantize_f32_q5_1_block>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
    } else if (f16 && src1->type == GGML_TYPE_Q8_0) {
        launch_cpy_flt_q<half, block_q8_0, QK8_0, quantize_f32_q8_0_even>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
    } else if (src1->type == GGML_TYPE_Q4_0) {
        launch_cpy_flt_q<nv_bfloat16, block_q4_0, QK4_0, quantize_f32_q4_0_block>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
    } else if (src1->type == GGML_TYPE_Q4_1) {
        launch_cpy_flt_q<nv_bfloat16, block_q4_1, QK4_1, quantize_f32_q4_1_block>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
    } else if (src1->type == GGML_TYPE_Q5_0) {
        launch_cpy_flt_q<nv_bfloat16, block_q5_0, QK5_0, quantize_f32_q5_0_block>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
    } else if (src1->type == GGML_TYPE_Q5_1) {
        launch_cpy_flt_q<nv_bfloat16, block_q5_1, QK5_1, quantize_f32_q5_1_block>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
    } else {
        launch_cpy_flt_q<nv_bfloat16, block_q8_0, QK8_0, quantize_f32_q8_0_even>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
    }
}
