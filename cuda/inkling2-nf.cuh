#pragma once

#include "common.cuh"

#include <unordered_set>

// the internal ops of the packed Neutrino-2 model, see ggml-cpu/ops.cpp for what they compute
bool ggml_cuda_inkling2_supported(const ggml_tensor * op);
void ggml_cuda_op_inkling2(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// compute node i of a graph in one launch with later nodes of the same op that do not depend on what is in between.
// These are added to done, for the caller to skip them. False if nothing was computed
bool ggml_cuda_inkling2_batch(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i,
        std::unordered_set<const ggml_tensor *> & done);
