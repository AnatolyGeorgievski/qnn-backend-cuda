#include "out-prod.cuh"
#include "convert.cuh"

#include <cstdint>

static bool ggml_cuda_out_prod_own_on(void) {
    const char * e = getenv("GGML_CUDA_OWN_GEMM");
    return e != nullptr && e[0] != '\0' && e[0] != '0';
}

// C[m, n] = sum_k A[m, k] B[n, k]. K у A идёт столбцом: A[m + k*lda].
// k_inner_b: у B индекс n*ldb + k. Иначе B[n + k*ldb].
// Плитка 32×8, накопление f32.
template<bool k_inner_b>
static __global__ void ggml_cuda_out_prod_f32(
        const float * __restrict__ A, const float * __restrict__ B, float * __restrict__ C,
        int M, int N, int K, int lda, int ldb, int ldc) {
    constexpr int BM = 32;
    constexpr int BN = 8;
    constexpr int BK = 32;
    __shared__ float As[BM][BK + 1];
    __shared__ float Bs[BN][BK + 1];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * BM + tx;
    const int nthreads = BM * BN;
    const int m0 = blockIdx.x * BM;
    const int n0 = blockIdx.y * BN;
    float acc = 0.f;

    for (int k0 = 0; k0 < K; k0 += BK) {
        for (int e = tid; e < BM * BK; e += nthreads) {
            const int rm = e / BK;
            const int rk = e - rm * BK;
            const int gm = m0 + rm;
            const int gk = k0 + rk;
            As[rm][rk] = (gm < M && gk < K) ? A[(int64_t) gm + (int64_t) gk * lda] : 0.f;
        }
        for (int e = tid; e < BN * BK; e += nthreads) {
            const int rn = e / BK;
            const int rk = e - rn * BK;
            const int gn = n0 + rn;
            const int gk = k0 + rk;
            float bv = 0.f;
            if (gn < N && gk < K) {
                if constexpr (k_inner_b) {
                    bv = B[(int64_t) gn * ldb + gk];
                } else {
                    bv = B[(int64_t) gn + (int64_t) gk * ldb];
                }
            }
            Bs[rn][rk] = bv;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < BK; ++k) {
            acc += As[tx][k] * Bs[ty][k];
        }
        __syncthreads();
    }
    if (m0 + tx < M && n0 + ty < N) {
        C[(int64_t) (n0 + ty) * ldc + (m0 + tx)] = acc;
    }
}

template<bool k_inner_b>
static bool ggml_cuda_out_prod_f32_launch(
        const float * A, const float * B, float * C,
        int64_t M, int64_t N, int64_t K, int64_t lda, int64_t ldb, int64_t ldc,
        cudaStream_t stream) {
    if (M > INT_MAX || N > INT_MAX || K > INT_MAX || lda > INT_MAX || ldb > INT_MAX || ldc > INT_MAX) {
        return false;
    }
    if (M == 0 || N == 0) {
        return true;
    }
    const dim3 block(32, 8);
    const dim3 grid(((int) M + 31) / 32, ((int) N + 7) / 8);
    ggml_cuda_out_prod_f32<k_inner_b><<<grid, block, 0, stream>>>(
        A, B, C, (int) M, (int) N, (int) K, (int) lda, (int) ldb, (int) ldc);
    return true;
}

static __global__ void k_compute_out_prod_ptrs(
        const float * src0_d, const float * src1_d, float * dst_d,
        const float ** ptrs_a, const float ** ptrs_b, float ** ptrs_c,
        const int64_t ne2, const int64_t ne3,
        const int64_t dps2, const int64_t dps3,
        const size_t s02, const size_t s03,
        const size_t s12, const size_t s13,
        const size_t s2,  const size_t s3) {
    const int64_t i2 = blockIdx.x*blockDim.x + threadIdx.x;
    const int64_t i3 = blockIdx.y*blockDim.y + threadIdx.y;

    if (i2 >= ne2 || i3 >= ne3) {
        return;
    }

    const int64_t idx = i3*ne2 + i2;

    ptrs_a[idx] = src0_d + (i3/dps3)*s03 + (i2/dps2)*s02;
    ptrs_b[idx] = src1_d +  i3      *s13 +  i2      *s12;
    ptrs_c[idx] = dst_d  +  i3      *s3  +  i2      *s2;
}

void ggml_cuda_out_prod(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    GGML_ASSERT(ne01 == ne11);
    GGML_ASSERT(ne0 == ne00);
    GGML_ASSERT(ne1 == ne10);

    GGML_ASSERT(ne2 % src0->ne[2] == 0);
    GGML_ASSERT(ne3 % src0->ne[3] == 0);

    GGML_ASSERT(ne2 == src1->ne[2]);
    GGML_ASSERT(ne3 == src1->ne[3]);

    const float * src1_d = (const float *) src1->data;
    float       *  dst_d = (float       *)  dst->data;

    cudaStream_t   stream = ctx.stream();
    cublasHandle_t handle = ctx.cublas_handle();

    // Вес не f32 переводится в сплошной f32. Дальше тот же sgemm.
    ggml_cuda_pool_alloc<float> src0_as_f32(ctx.pool());
    const float * src0_d;
    int64_t lda_src0;
    size_t s02_src0;
    size_t s03_src0;
    if (src0->type == GGML_TYPE_F32) {
        src0_d   = (const float *) src0->data;
        lda_src0 = nb01 / (int64_t) sizeof(float);
        s02_src0 = nb02 / sizeof(float);
        s03_src0 = nb03 / sizeof(float);
    } else {
        const to_fp32_cuda_t conv = ggml_get_to_fp32_cuda(src0->type);
        GGML_ASSERT(conv != nullptr);
        GGML_ASSERT(ggml_is_contiguous(src0));
        src0_as_f32.alloc(ggml_nelements(src0));
        conv(src0->data, src0_as_f32.get(), ggml_nelements(src0), stream);
        src0_d   = src0_as_f32.get();
        lda_src0 = ne00;
        s02_src0 = (size_t) (ne00 * ne01);
        s03_src0 = s02_src0 * (size_t) ne02;
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;

    const int64_t lda = lda_src0;
    const int64_t ldc = nb1  / sizeof(float);

    const bool src1_T = ggml_is_transposed(src1);
    const cublasOperation_t src1_cublas_op =  src1_T ? CUBLAS_OP_N : CUBLAS_OP_T;
    const int64_t           ldb            = (src1_T ?        nb10 :        nb11) /  sizeof(float);
    GGML_ASSERT(                             (src1_T ?        nb11 :        nb10) == sizeof(float));

    // data strides in dimensions 2/3
    const size_t s02 = s02_src0;
    const size_t s03 = s03_src0;
    const size_t s12 = nb12 / sizeof(float);
    const size_t s13 = nb13 / sizeof(float);
    const size_t s2  = nb2  / sizeof(float);
    const size_t s3  = nb3  / sizeof(float);

    // dps == dst per src0, used for group query attention
    const int64_t dps2 = ne2 / ne02;
    const int64_t dps3 = ne3 / ne03;

    if (ggml_cuda_out_prod_own_on() &&
            ne0 <= INT_MAX && ne1 <= INT_MAX && ne01 <= INT_MAX &&
            lda <= INT_MAX && ldb <= INT_MAX && ldc <= INT_MAX &&
            ne2 <= INT_MAX && ne3 <= INT_MAX) {
        bool own = true;
        for (int64_t i3 = 0; own && i3 < ne3; ++i3) {
            for (int64_t i2 = 0; i2 < ne2; ++i2) {
                const float * A = src0_d + (i3 / dps3) * s03 + (i2 / dps2) * s02;
                const float * B = src1_d + i3 * s13 + i2 * s12;
                float * C = dst_d + i3 * s3 + i2 * s2;
                const bool launched = src1_T
                    ? ggml_cuda_out_prod_f32_launch<true>(A, B, C, ne0, ne1, ne01, lda, ldb, ldc, stream)
                    : ggml_cuda_out_prod_f32_launch<false>(A, B, C, ne0, ne1, ne01, lda, ldb, ldc, stream);
                if (!launched) {
                    own = false;
                    break;
                }
            }
        }
        if (own) {
            return;
        }
    }

    if (dps2 == 1 && ne2 > 1) {
        // src0 has uniform stride s02 along dim 2; batch the inner loop with a strided GEMM
        GGML_ASSERT(ne2 <= std::numeric_limits<int>::max());
        const int batch_count = (int) ne2;
        for (int64_t i3 = 0; i3 < ne3; ++i3) {
            CUBLAS_CHECK(
                cublasSgemmStridedBatched(handle, CUBLAS_OP_N, src1_cublas_op,
                        ne0, ne1, ne01,
                        &alpha, src0_d + (i3/dps3)*s03, lda, s02,
                                src1_d +  i3     *s13, ldb, s12,
                        &beta,  dst_d  +  i3     *s3,  ldc, s2,
                        batch_count));
        }
    } else if (ne2 > 1 || ne3 > 1) {
        // dps2 > 1 (src0 broadcast along dim 2 with non-uniform stride) or multiple GEMMs
        // along dim 3: compute per-GEMM pointers on the device and use a single batched GEMM.
        GGML_ASSERT(ne3 > 0);
        GGML_ASSERT(ne2 <= (int64_t) std::numeric_limits<int>::max() / ne3);
        const int batch_count = (int) (ne2 * ne3);

        ggml_cuda_pool_alloc<const float *> ptrs_a(ctx.pool(), batch_count);
        ggml_cuda_pool_alloc<const float *> ptrs_b(ctx.pool(), batch_count);
        ggml_cuda_pool_alloc<      float *> ptrs_c(ctx.pool(), batch_count);

        const dim3 block_dims(16, 16);
        const dim3 grid_dims((ne2 + block_dims.x - 1)/block_dims.x, (ne3 + block_dims.y - 1)/block_dims.y);
        k_compute_out_prod_ptrs<<<grid_dims, block_dims, 0, stream>>>(
            src0_d, src1_d, dst_d,
            ptrs_a.get(), ptrs_b.get(), ptrs_c.get(),
            ne2, ne3, dps2, dps3, s02, s03, s12, s13, s2, s3);
        CUDA_CHECK(cudaGetLastError());

        CUBLAS_CHECK(
            cublasSgemmBatched(handle, CUBLAS_OP_N, src1_cublas_op,
                    ne0, ne1, ne01,
                    &alpha, ptrs_a.get(), lda,
                            ptrs_b.get(), ldb,
                    &beta,  ptrs_c.get(), ldc,
                    batch_count));
    } else {
        // ne2 == 1 && ne3 == 1: single GEMM
        CUBLAS_CHECK(
            cublasSgemm(handle, CUBLAS_OP_N, src1_cublas_op,
                    ne0, ne1, ne01,
                    &alpha, src0_d, lda,
                            src1_d, ldb,
                    &beta,  dst_d,  ldc));
    }
}
