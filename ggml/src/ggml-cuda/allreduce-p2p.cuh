#pragma once

#include "common.cuh"
#include "ggml-backend-impl.h"

#include <cstddef>

// One-shot AllReduce (sum) of small F32 tensors over peer-to-peer memory access (NVLink or PCIe), for tensor
// parallelism within one process. Each GPU copies its tensor to a staging buffer and tells the other GPUs. Then each
// GPU reads the staging buffers of all GPUs and adds them in rank order, so every GPU gets the same result.
// It needs one step, where the NCCL ring needs 2 * (n_devices - 1), so it has less latency for small tensors.

struct ggml_cuda_ar_p2p;

// Returns nullptr if the GPUs cannot all access the memory of each other.
ggml_cuda_ar_p2p * ggml_cuda_ar_p2p_init(const int * devices, size_t n_devices);

void ggml_cuda_ar_p2p_free(ggml_cuda_ar_p2p * ar);

// In-place sum of tensors[i], which is on the device of backends[i], enqueued on the stream of backends[i].
// Returns false and does nothing if the tensors are not contiguous F32 or are too large.
bool ggml_cuda_ar_p2p_allreduce(ggml_cuda_ar_p2p * ar, ggml_backend_t * backends, ggml_tensor ** tensors);

// The same for the tensor of one rank, for the thread that drives that rank's GPU. All ranks must make the same calls
// in the same order.
bool ggml_cuda_ar_p2p_allreduce_rank(ggml_cuda_ar_p2p * ar, int rank, ggml_backend_t backend, ggml_tensor * tensor);
