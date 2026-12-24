#pragma once

#include "common.cuh"

// multiplication with trellis-coded experts, see ggml_mul_mat_id_tb
bool ggml_cuda_mul_mat_id_tb_supported(const ggml_tensor * op);
void ggml_cuda_op_mul_mat_id_tb(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
