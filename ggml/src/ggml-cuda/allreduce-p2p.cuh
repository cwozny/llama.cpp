#pragma once

#include "common.cuh"
#include "ggml-backend-impl.h"

#include <cstddef>

// One-shot AllReduce (sum) of small F32 tensors over CUDA peer-to-peer access, for tensor parallelism within one process.
// Each GPU writes its tensor into a receive buffer on every other GPU, then adds the values of all GPUs in rank order, so every GPU gets the same result.

struct ggml_cuda_ar_p2p;

// Returns nullptr unless there are 2 to 8 GPUs, every pair of them is connected by NVLink with peer access, and the receive buffers can be allocated.
ggml_cuda_ar_p2p * ggml_cuda_ar_p2p_init(const int * devices, size_t n_devices);

void ggml_cuda_ar_p2p_free(ggml_cuda_ar_p2p * ar);

// In-place sum of tensors[i], which is on the device of backends[i], enqueued on the stream of backends[i].
// Returns false and does nothing if the tensors are not F32 or are too large.
bool ggml_cuda_ar_p2p_allreduce(ggml_cuda_ar_p2p * ar, ggml_backend_t * backends, ggml_tensor ** tensors);
