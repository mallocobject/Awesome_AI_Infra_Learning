// #include <cmath>
// #include <cstddef>
// #include <cuda_runtime.h>
// #include <limits>

// #define CEIL(x, y) (((x) + (y) - 1) / (y))

// __device__ __forceinline__ float max_shfl(float val) {
// #pragma unroll
//     for (int offset = 16; offset > 0; offset >>= 1) {
//         val = max(val, __shfl_down_sync(0xffffffff, val, offset));
//     }
//     return val;
// }

// __global__ void max_kernel(const float *input, float *output, int N) {
//     extern __shared__ float tmp[]; // size: num_warps per block

//     size_t tid = threadIdx.x;
//     size_t stride = blockDim.x * gridDim.x;
//     size_t gtid = blockIdx.x * blockDim.x + tid;

//     float _max = -INFINITY;
//     for (size_t i = gtid; i < N; i += stride) {
//         _max = max(_max, input[i]);
//     }

//     _max = max_shfl(_max);

//     int lane = tid % 32;
//     int warp_id = tid / 32;
//     if (lane == 0) {
//         tmp[warp_id] = _max;
//     }

//     __syncthreads();

//     if (warp_id == 0) {
//         _max = (tid < blockDim.x / 32) ? tmp[lane] : -INFINITY;
//         _max = max_shfl(_max);
//         if (tid == 0) {
//             output[blockIdx.x] = _max;
//         }
//     }
// }

// __device__ __forceinline__ auto vec4_exp_sub(float4 a, float m) -> float4 {
//     return make_float4(
//         expf(a.x - m), expf(a.y - m), expf(a.z - m), expf(a.w - m));
// }

// __global__ void exp_sub_vectorized(
//     const float *input, float *output, int N, float *max_value, int head) {
//     size_t tid = threadIdx.x + blockIdx.x * blockDim.x;
//     size_t stride = blockDim.x * gridDim.x;

//     float m = *max_value;

//     // 1. Scalar Prologue
//     for (size_t i = tid; i < head; i += stride) {
//         output[i] = expf(input[i] - m);
//     }

//     // 2. Vectorized Body
//     size_t n4 = (N - head) / 4;

//     const float4 *input4 = reinterpret_cast<const float4 *>(input + head);
//     float4 *output4 = reinterpret_cast<float4 *>(output + head);

//     for (size_t i = tid; i < n4; i += stride) {
//         output4[i] = vec4_exp_sub(input4[i], m);
//     }

//     for (size_t i = n4 * 4 + head + tid; i < N; i += stride) {
//         output[i] = expf(input[i] - m);
//     }
// }

// __global__ void
// exp_sub_scalar(const float *input, float *output, int N, float *max_value) {
//     size_t tid = threadIdx.x + blockIdx.x * blockDim.x;
//     size_t stride = blockDim.x * gridDim.x;

//     float m = *max_value;

//     for (size_t i = tid; i < N; i += stride) {
//         output[i] = expf(input[i] - m);
//     }
// }

// __device__ __forceinline__ auto reduce_shfl(float val) -> float {
// #pragma unroll
//     for (int offset = 16; offset > 0; offset >>= 1) {
//         val += __shfl_down_sync(0xffffffff, val, offset);
//     }

//     return val;
// }

// __global__ void reduce_kernel(const float *input, float *partial, int N) {
//     extern __shared__ float tmp[];

//     size_t tid = threadIdx.x;
//     size_t stride = blockDim.x * gridDim.x;
//     size_t gtid = blockIdx.x * blockDim.x + tid;

//     float sum = 0.f;
//     for (size_t i = gtid; i < N; i += stride) {
//         sum += input[i];
//     }

//     sum = reduce_shfl(sum);

//     int lane = tid % 32;
//     int warp_id = tid / 32;

//     if (lane == 0) {
//         tmp[warp_id] = sum;
//     }

//     __syncthreads();

//     if (warp_id == 0) {
//         sum = (tid < blockDim.x / 32) ? tmp[lane] : 0.f;
//         sum = reduce_shfl(sum);
//         if (tid == 0) {
//             partial[blockIdx.x] = sum;
//         }
//     }
// }

// __device__ __forceinline__ auto vec4_div(float4 a, float s) -> float4 {
//     return make_float4(a.x / s, a.y / s, a.z / s, a.w / s);
// }

// __global__ void
// div_vectorized(const float *input, float *output, int N, float *s, int head)
// {
//     size_t tid = threadIdx.x + blockIdx.x * blockDim.x;
//     size_t stride = blockDim.x * gridDim.x;

//     float sum = *s;

//     for (size_t i = tid; i < head; i += stride) {
//         output[i] = input[i] / sum;
//     }

//     size_t n4 = (N - head) / 4;

//     const float4 *input4 = reinterpret_cast<const float4 *>(input + head);
//     float4 *output4 = reinterpret_cast<float4 *>(output + head);

//     for (size_t i = tid; i < n4; i += stride) {
//         output4[i] = vec4_div(input4[i], sum);
//     }

//     for (size_t i = n4 * 4 + head + tid; i < N; i += stride) {
//         output[i] = input[i] / sum;
//     }
// }

// __global__ void div_scalar(const float *input, float *output, int N, float
// *s) {
//     size_t tid = threadIdx.x + blockIdx.x * blockDim.x;
//     size_t stride = blockDim.x * gridDim.x;

//     float sum = *s;

//     for (size_t i = tid; i < N; i += stride) {
//         output[i] = input[i] / sum;
//     }
// }

// void solve(const float *input, float *output, int N) {
//     // TODO

//     if (N <= 0) {
//         return;
//     }

//     int threads = 256;
//     int blocks = CEIL(N, threads);

//     if (blocks > 1024) {
//         blocks = 1024;
//     }

//     float *partial = nullptr;
//     float *one_value = nullptr;
//     cudaMalloc(&partial, sizeof(float) * blocks);
//     cudaMalloc(&one_value, sizeof(float));

//     size_t shmem = sizeof(float) * threads / 32;
//     max_kernel<<<blocks, threads, shmem>>>(input, partial, N);
//     max_kernel<<<1, threads, shmem>>>(partial, one_value, blocks);

//     float *tmp_base = nullptr;
//     uintptr_t in_addr = reinterpret_cast<uintptr_t>(input);
//     int tmp_offset = (in_addr & 15) / sizeof(float);
//     cudaMalloc(&tmp_base, sizeof(float) * (N + tmp_offset));
//     float *tmp = tmp_base + tmp_offset;

//     uintptr_t out_addr = reinterpret_cast<uintptr_t>(output);
//     int head = ((16 - (in_addr & 15)) & 15) / 4;
//     if (head > N) {
//         head = N;
//     }

//     bool aligned = (in_addr & 15) == (out_addr & 15);

//     if (aligned) {

//         int elementwise_blocks = CEIL(N, threads * 4);
//         if (elementwise_blocks > 1024) {
//             elementwise_blocks = 1024;
//         }
//         exp_sub_vectorized<<<elementwise_blocks, threads>>>(
//             input, tmp, N, one_value, head);
//     } else {
//         exp_sub_scalar<<<blocks, threads>>>(input, tmp, N, one_value);
//     }

//     reduce_kernel<<<blocks, threads, shmem>>>(tmp, partial, N);
//     reduce_kernel<<<1, threads, shmem>>>(partial, one_value, blocks);

//     if (aligned) {
//         int elementwise_blocks = CEIL(N, threads * 4);
//         if (elementwise_blocks > 1024) {
//             elementwise_blocks = 1024;
//         }
//         div_vectorized<<<elementwise_blocks, threads>>>(
//             tmp, output, N, one_value, head);
//     } else {
//         div_scalar<<<blocks, threads>>>(tmp, output, N, one_value);
//     }

//     cudaFree(partial);
//     cudaFree(one_value);
//     cudaFree(tmp_base);
// }

#include <cuda_runtime.h>

#include "../reduce.cuh"

constexpr int WARP_SIZE = 32;
constexpr int TILE_THREADS = 256;
constexpr int MAX_FUSED_THREADS = 512;
constexpr int TILE_ITEMS = 8;
constexpr int TILE_SIZE = TILE_THREADS * TILE_ITEMS;
constexpr int MAX_N = 500000;

constexpr int ceil_div(int n, int d) {
    return (n + d - 1) / d;
}

constexpr int MAX_TILES = ceil_div(MAX_N, TILE_SIZE);
static_assert(MAX_TILES <= TILE_THREADS);

struct SoftmaxStats {
    float maximum;
    float exp_sum; // Sum of exp(x - maximum) within the tile.
};

template <int Items>
__global__ __launch_bounds__(MAX_FUSED_THREADS) void softmax_tile(
    const float *input, float *output, SoftmaxStats *partial, int N) {
    const int start = blockIdx.x * blockDim.x * Items + threadIdx.x;
    float values[Items];
    float maximum = -CUDART_INF_F;
#pragma unroll
    for (int k = 0; k < Items; ++k) {
        const int i = start + k * blockDim.x;
        values[k] = i < N ? input[i] : -CUDART_INF_F;
        maximum = fmaxf(maximum, values[k]);
    }
    maximum = block_max(maximum);

    float exp_sum = 0.0f;
#pragma unroll
    for (int k = 0; k < Items; ++k) {
        values[k] = __expf(values[k] - maximum);
        exp_sum += values[k];
    }
    exp_sum = block_sum(exp_sum);

    if (partial) {
        if (threadIdx.x == 0)
            partial[blockIdx.x] = {maximum, exp_sum};
        return;
    }
    const float inv_sum = 1.0f / exp_sum;
#pragma unroll
    for (int k = 0; k < Items; ++k) {
        const int i = start + k * blockDim.x;
        if (i < N)
            output[i] = values[k] * inv_sum;
    }
}

__global__ void normalize_tiles(const float *input,
                                float *output,
                                const SoftmaxStats *partial,
                                int N,
                                int tiles) {
    const int tid = threadIdx.x;
    const SoftmaxStats local =
        tid < tiles ? partial[tid] : SoftmaxStats{-CUDART_INF_F, 0.0f};
    const float maximum = block_max(local.maximum);
    const float exp_sum =
        block_sum(local.exp_sum * __expf(local.maximum - maximum));
    const float inv_sum = 1.0f / exp_sum;

    const int start = blockIdx.x * TILE_SIZE + tid;
#pragma unroll
    for (int k = 0; k < TILE_ITEMS; ++k) {
        const int i = start + k * TILE_THREADS;
        if (i < N)
            output[i] = __expf(input[i] - maximum) * inv_sum;
    }
}

struct TileWorkspace {
    SoftmaxStats *data = nullptr;
    TileWorkspace() {
        cudaMalloc(&data, MAX_TILES * sizeof(SoftmaxStats));
    }
    ~TileWorkspace() {
        cudaFree(data);
    }
};

// One GPU, default stream, 1 <= N <= MAX_N.
void solve(const float *input, float *output, int N) {
    constexpr int SHORT_ITEMS = 4;
    constexpr int FUSED_ITEMS = 16;
    if (N <= 1024) {
        const int threads = WARP_SIZE * ceil_div(N, WARP_SIZE * SHORT_ITEMS);
        softmax_tile<SHORT_ITEMS><<<1, threads>>>(input, output, nullptr, N);
        return;
    }
    if (N <= MAX_FUSED_THREADS * FUSED_ITEMS) {
        const int threads = WARP_SIZE * ceil_div(N, WARP_SIZE * FUSED_ITEMS);
        softmax_tile<FUSED_ITEMS><<<1, threads>>>(input, output, nullptr, N);
        return;
    }

    const int tiles = ceil_div(N, TILE_SIZE);
    static thread_local TileWorkspace scratch;
    softmax_tile<TILE_ITEMS>
        <<<tiles, TILE_THREADS>>>(input, nullptr, scratch.data, N);
    normalize_tiles<<<tiles, TILE_THREADS>>>(
        input, output, scratch.data, N, tiles);
}
