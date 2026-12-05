#include "sum.cuh"
#include "sumrows.cuh"

#ifdef GGML_CUDA_USE_CUB
#include <cub/cub.cuh>
using namespace cub;
#endif  // GGML_CUDA_USE_CUB

#include <cstdint>

static __global__ void sum_f32_strided(const char * x, float * dst,
        const int64_t ne0, const int64_t ne1, const int64_t ne2, const int64_t ne3,
        const int64_t nb0, const int64_t nb1, const int64_t nb2, const int64_t nb3) {
    const int64_t n = ne0 * ne1 * ne2 * ne3;
    float acc = 0.f;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) blockDim.x * gridDim.x) {
        int64_t t = i;
        const int64_t i0 = t % ne0; t /= ne0;
        const int64_t i1 = t % ne1; t /= ne1;
        const int64_t i2 = t % ne2;
        const int64_t i3 = t / ne2;
        acc += *reinterpret_cast<const float *>(x + i0 * nb0 + i1 * nb1 + i2 * nb2 + i3 * nb3);
    }
    __shared__ float sm[256];
    sm[threadIdx.x] = acc;
    __syncthreads();
    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (threadIdx.x < offset) {
            sm[threadIdx.x] += sm[threadIdx.x + offset];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        atomicAdd(dst, sm[0]);
    }
}

void sum_f32_cuda(ggml_cuda_pool & pool, const float * x, float * dst, const int64_t ne, cudaStream_t stream) {
#ifdef GGML_CUDA_USE_CUB
    size_t tmp_size = 0;
    DeviceReduce::Sum(nullptr,       tmp_size, x, dst, ne, stream);
    ggml_cuda_pool_alloc<uint8_t> tmp_alloc(pool, tmp_size);
    DeviceReduce::Sum(tmp_alloc.ptr, tmp_size, x, dst, ne, stream);
#else
    // Use (inefficient) sum_rows implementation as a fallback.
    // For AMD there is rocPRIM which could be used as a drop-in replacement via hipcub but this would require C++11 -> C++14.
    sum_rows_f32_cuda(x, dst, ne, 1, stream);
    GGML_UNUSED(pool);
#endif // GGML_CUDA_USE_CUB
}

void ggml_cuda_op_sum(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);
    GGML_ASSERT(src0->nb[0] % sizeof(float) == 0);

    float * dst_d = (float *) dst->data;
    cudaStream_t stream = ctx.stream();

    if (ggml_is_contiguous(src0)) {
        const float * src0_d = (const float *) src0->data;
        const int64_t ne = ggml_nelements(src0);
        ggml_cuda_pool & pool = ctx.pool();
        sum_f32_cuda(pool, src0_d, dst_d, ne, stream);
        return;
    }

    CUDA_CHECK(cudaMemsetAsync(dst_d, 0, sizeof(float), stream));
    const int64_t ne = ggml_nelements(src0);
    const int threads = 256;
    int blocks = (int) ((ne + threads - 1) / threads);
    if (blocks < 1) {
        blocks = 1;
    }
    if (blocks > 128) {
        blocks = 128;
    }
    sum_f32_strided<<<blocks, threads, 0, stream>>>(
        (const char *) src0->data, dst_d,
        src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3],
        (int64_t) src0->nb[0], (int64_t) src0->nb[1], (int64_t) src0->nb[2], (int64_t) src0->nb[3]);
}
