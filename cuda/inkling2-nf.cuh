#pragma once

#include "common.cuh"

// the internal ops of the packed Neutrino-2 model, see ggml-cpu/ops.cpp for what they compute
bool ggml_cuda_inkling2_supported(const ggml_tensor * op);
void ggml_cuda_op_inkling2(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
