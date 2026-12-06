#include "allreduce-p2p.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdlib>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static constexpr int    GGML_CUDA_AR_P2P_MAX_RANKS         = 8;
static constexpr int    GGML_CUDA_AR_P2P_MAX_BLOCKS        = 64;
static constexpr int    GGML_CUDA_AR_P2P_THREADS           = 256;
static constexpr size_t GGML_CUDA_AR_P2P_MAX_BYTES_DEFAULT = 64 * 1024; // larger tensors use NCCL

// Each value travels with the number of its call in one 8-byte store (like the LL protocol of NCCL): a GPU that sees
// the expected number next to a value knows the value is valid, so no memory fence and no separate flag are needed.
// The receive buffer of a rank has two halves, for alternate calls, of n_ranks slots of max_ne values each.
// A rank can be at most one call ahead of another one, so a half is never written while a slower rank reads it.

struct ggml_cuda_ar_p2p_args {
    unsigned long long * recv[GGML_CUDA_AR_P2P_MAX_RANKS]; // the half of this call in the receive buffer of each rank
};

struct ggml_cuda_ar_p2p {
    int      n_devices = 0;
    int      devices[GGML_CUDA_AR_P2P_MAX_RANKS] = {};
    size_t   max_ne    = 0;
    unsigned long long * recv[GGML_CUDA_AR_P2P_MAX_RANKS] = {}; // value bits in the low half, tag in the high half
    // calls so far, per rank: with one thread per GPU, each rank counts its own calls
    uint64_t n_calls[GGML_CUDA_AR_P2P_MAX_RANKS] = {};
};

// ne_send > ne refreshes the tags of the slots that small calls do not write: a slot that keeps a tag for 2^32 uses
// of its half would hold the expected tag before the new value arrives.
template <int n_ranks>
static __global__ void ggml_cuda_ar_p2p_kernel(
        float * __restrict__ data, const int ne, const int ne_send, const int max_ne, const int rank, const uint32_t tag,
        const ggml_cuda_ar_p2p_args args) {
    const int i_start = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride  = gridDim.x * blockDim.x;

    // send this rank's values to the slot of this rank on every other rank, value and tag in one 8-byte store
    for (int i = i_start; i < ne_send; i += stride) {
        const unsigned long long packed = ((unsigned long long) tag << 32) | (i < ne ? __float_as_uint(data[i]) : 0u);
#pragma unroll
        for (int k = 0; k < n_ranks; ++k) {
            if (k != rank) {
                *((volatile unsigned long long *) (args.recv[k] + (size_t) rank * max_ne + i)) = packed;
            }
        }
    }

    // add the values of all ranks in rank order, so every rank gets the same result
    const unsigned long long * recv_mine = args.recv[rank];
    for (int i = i_start; i < ne; i += stride) {
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < n_ranks; ++k) {
            if (k == rank) {
                sum += data[i];
                continue;
            }
            const volatile unsigned long long * p = (const volatile unsigned long long *) (recv_mine + (size_t) k * max_ne + i);
            unsigned long long packed;
            do {
                packed = *p;
            } while ((uint32_t) (packed >> 32) != tag);
            sum += __uint_as_float((uint32_t) packed);
        }
        data[i] = sum;
    }
}

static const void * ggml_cuda_ar_p2p_kernel_ptr(const int n_ranks) {
    switch (n_ranks) {
        case 2: return (const void *) ggml_cuda_ar_p2p_kernel<2>;
        case 3: return (const void *) ggml_cuda_ar_p2p_kernel<3>;
        case 4: return (const void *) ggml_cuda_ar_p2p_kernel<4>;
        case 5: return (const void *) ggml_cuda_ar_p2p_kernel<5>;
        case 6: return (const void *) ggml_cuda_ar_p2p_kernel<6>;
        case 7: return (const void *) ggml_cuda_ar_p2p_kernel<7>;
        case 8: return (const void *) ggml_cuda_ar_p2p_kernel<8>;
        default: GGML_ABORT("unsupported number of ranks: %d", n_ranks);
    }
}

void ggml_cuda_ar_p2p_free(ggml_cuda_ar_p2p * ar) {
    if (ar == nullptr) {
        return;
    }

    for (int r = 0; r < ar->n_devices; ++r) {
        if (ar->recv[r] != nullptr) {
            ggml_cuda_set_device(ar->devices[r]);
            CUDA_CHECK(cudaFree(ar->recv[r]));
        }
    }
    delete ar;
}

ggml_cuda_ar_p2p * ggml_cuda_ar_p2p_init(const int * devices, size_t n_devices) {
    if (n_devices < 2 || n_devices > GGML_CUDA_AR_P2P_MAX_RANKS) {
        return nullptr;
    }

    for (size_t i = 0; i < n_devices; ++i) {
        for (size_t j = 0; j < n_devices; ++j) {
            int can_access = 0;
            if (i != j && (cudaDeviceCanAccessPeer(&can_access, devices[i], devices[j]) != cudaSuccess || !can_access)) {
                (void) cudaGetLastError();
                GGML_LOG_DEBUG("%s: device %d cannot access device %d, no P2P AllReduce\n", __func__, devices[i], devices[j]);
                return nullptr;
            }
        }
    }

    auto * ar = new ggml_cuda_ar_p2p;
    ar->n_devices = (int) n_devices;
    const char * env_kib = getenv("GGML_CUDA_AR_P2P_MAX_KIB");
    const size_t max_bytes = env_kib != nullptr ? (size_t) std::max(1, atoi(env_kib)) * 1024 : GGML_CUDA_AR_P2P_MAX_BYTES_DEFAULT;
    ar->max_ne = max_bytes / sizeof(float);

    const size_t recv_size = 2 * n_devices * ar->max_ne * sizeof(unsigned long long);
    for (size_t i = 0; i < n_devices; ++i) {
        ar->devices[i] = devices[i];
        ggml_cuda_set_device(devices[i]);
        for (size_t j = 0; j < n_devices; ++j) {
            if (i == j) {
                continue;
            }
            // NCCL may have enabled some of these already
            const cudaError_t err = cudaDeviceEnablePeerAccess(devices[j], 0);
            if (err == cudaErrorPeerAccessAlreadyEnabled) {
                (void) cudaGetLastError();
            } else if (err != cudaSuccess) {
                (void) cudaGetLastError();
                GGML_LOG_WARN("%s: enabling access from device %d to device %d failed (%s), no P2P AllReduce\n",
                    __func__, devices[i], devices[j], cudaGetErrorString(err));
                ggml_cuda_ar_p2p_free(ar);
                return nullptr;
            }
        }

        CUDA_CHECK(cudaMalloc((void **) &ar->recv[i], recv_size));
        CUDA_CHECK(cudaMemset(ar->recv[i], 0, recv_size)); // tag 0 is never used

        // load the kernel now: lazy loading during a call could wait for a device that waits for this one
        cudaFuncAttributes attr;
        CUDA_CHECK(cudaFuncGetAttributes(&attr, ggml_cuda_ar_p2p_kernel_ptr((int) n_devices)));
    }

    for (size_t i = 0; i < n_devices; ++i) {
        ggml_cuda_set_device(devices[i]);
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    GGML_LOG_INFO("%s: P2P AllReduce for tensors up to %zu KiB on %zu GPUs\n", __func__, max_bytes / 1024, n_devices);
    return ar;
}

// Whether the P2P path takes the tensor. It must decide the same way on every rank, so it only looks at properties
// that are the same on all ranks.
static bool ggml_cuda_ar_p2p_supports(const ggml_cuda_ar_p2p * ar, const ggml_tensor * tensor) {
    return tensor->type == GGML_TYPE_F32 && ggml_nelements(tensor) <= (int64_t) ar->max_ne && ggml_is_contiguously_allocated(tensor);
}

static void ggml_cuda_ar_p2p_launch(ggml_cuda_ar_p2p * ar, int rank, ggml_backend_t backend, ggml_tensor * tensor) {
    const int n = ar->n_devices;

    // the two halves alternate, and the tag of each half grows by one per use, never 0
    const uint64_t n_calls = ar->n_calls[rank]++;
    const int      half    = (int) (n_calls & 1);
    uint32_t       tag     = (uint32_t) (n_calls >> 1) + 1;

    ggml_cuda_ar_p2p_args args = {};
    for (int r = 0; r < n; ++r) {
        args.recv[r] = ar->recv[r] + (size_t) half * n * ar->max_ne;
    }

    int ne      = (int) ggml_nelements(tensor);
    int max_ne  = (int) ar->max_ne;
    int ne_send = (tag & 0x3FFFFFFFu) == 1 ? max_ne : ne; // every 2^30 uses of a half, see the kernel
    const int n_blocks = std::max(1, std::min(GGML_CUDA_AR_P2P_MAX_BLOCKS, (ne + GGML_CUDA_AR_P2P_THREADS - 1) / GGML_CUDA_AR_P2P_THREADS));

    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    GGML_ASSERT(cuda_ctx->device == ar->devices[rank]);
    ggml_cuda_set_device(cuda_ctx->device);
    cudaStream_t stream = cuda_ctx->stream();

    // a tensor that the meta backend did not compute holds no part of the sum
    if ((tensor->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        CUDA_CHECK(cudaMemsetAsync(tensor->data, 0, ne * sizeof(float), stream));
    }

    float * data = (float *) tensor->data;
    void *  kernel_args[] = { &data, &ne, &ne_send, &max_ne, &rank, &tag, &args };
    CUDA_CHECK(cudaLaunchKernel(ggml_cuda_ar_p2p_kernel_ptr(n), dim3(n_blocks), dim3(GGML_CUDA_AR_P2P_THREADS), kernel_args, 0, stream));
}

bool ggml_cuda_ar_p2p_allreduce(ggml_cuda_ar_p2p * ar, ggml_backend_t * backends, ggml_tensor ** tensors) {
    if (!ggml_cuda_ar_p2p_supports(ar, tensors[0])) {
        return false;
    }

    for (int r = 0; r < ar->n_devices; ++r) {
        ggml_cuda_ar_p2p_launch(ar, r, backends[r], tensors[r]);
    }
    return true;
}

bool ggml_cuda_ar_p2p_allreduce_rank(ggml_cuda_ar_p2p * ar, int rank, ggml_backend_t backend, ggml_tensor * tensor) {
    if (!ggml_cuda_ar_p2p_supports(ar, tensor)) {
        return false;
    }

    ggml_cuda_ar_p2p_launch(ar, rank, backend, tensor);
    return true;
}

#else

ggml_cuda_ar_p2p * ggml_cuda_ar_p2p_init(const int * devices, size_t n_devices) {
    GGML_UNUSED(devices);
    GGML_UNUSED(n_devices);
    return nullptr;
}

void ggml_cuda_ar_p2p_free(ggml_cuda_ar_p2p * ar) {
    GGML_UNUSED(ar);
}

bool ggml_cuda_ar_p2p_allreduce(ggml_cuda_ar_p2p * ar, ggml_backend_t * backends, ggml_tensor ** tensors) {
    GGML_UNUSED(ar);
    GGML_UNUSED(backends);
    GGML_UNUSED(tensors);
    return false;
}

bool ggml_cuda_ar_p2p_allreduce_rank(ggml_cuda_ar_p2p * ar, int rank, ggml_backend_t backend, ggml_tensor * tensor) {
    GGML_UNUSED(ar);
    GGML_UNUSED(rank);
    GGML_UNUSED(backend);
    GGML_UNUSED(tensor);
    return false;
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
