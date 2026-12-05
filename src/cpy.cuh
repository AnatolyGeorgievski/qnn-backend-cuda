#include "common.cuh"

#define CUDA_CPY_BLOCK_SIZE 64

void ggml_cuda_cpy(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, ggml_tensor * src1);

void ggml_cuda_dup(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// f32, f16, bf16 → q4_K или q6_K. Квантователь в kquant-rows.cu, без fast-math.
void ggml_cuda_cpy_kquant(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, ggml_tensor * src1);

// f16, bf16 → q4_0, q4_1, q5_0, q5_1, q8_0. Там же: fast-math сдвигает шкалу.
void ggml_cuda_cpy_flt_q(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, ggml_tensor * src1);
