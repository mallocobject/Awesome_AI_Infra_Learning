#include <cmath>
#include <cstddef>

#include "../reduce.cuh"

constexpr int TILE_THREADS = 256;
constexpr int MAX_FUSED_THREADS = 512;
constexpr int TILE_ITEMS = 8;
constexpr int TILE_SIZE = TILE_THREADS * TILE_ITEMS;
constexpr int MAX_N = 500000;

constexpr int MAX_TILES = reduce::ceil(MAX_N, TILE_SIZE);

struct SoftmaxStats {
    float maximum;
    float exp_sum;
};

template <size_t Items>
__global__ __launch_bounds__(MAX_FUSED_THREADS) void tile_softmax(
    const float *input, float *output, SoftmaxStats *partial, int N) {
    float values[Items];
    float maximum = -CUDART_INF_F;
    size_t idx = threadIdx.x + blockIdx.x * blockDim.x * Items;

#pragma unroll
    for (int k = 0; k < Items; k++) {
        int i = idx + k * blockDim.x;
        values[k] = i < N ? input[i] : -CUDART_INF_F; // 每个线程的
        maximum = fmaxf(maximum, values[k]);
    }

    // 计算整个block的最大值
    maximum = reduce::block_max(maximum);

    float exp_sum = 0.f;
#pragma unroll
    for (int k = 0; k < Items; k++) {
        values[k] = expf(values[k] - maximum);
        exp_sum += values[k];
    }

    exp_sum = reduce::block_sum(exp_sum);

    if (partial) {
        if (threadIdx.x == 0) {
            partial[blockIdx.x] = {maximum, exp_sum};
        }
        return;
    }

    float inv_sum = 1.f / exp_sum;
#pragma unroll
    for (int k = 0; k < Items; k++) {
        int i = idx + k * blockDim.x;
        if (i < N) {
            output[i] = values[k] * inv_sum;
        }
    }
}

__global__ void normalize(const float *input,
                          float *output,
                          const SoftmaxStats *partial,
                          int N,
                          int tiles) {
    size_t tid = threadIdx.x;
    const SoftmaxStats local_stats =
        (tid < tiles) ? partial[tid] : SoftmaxStats{-CUDART_INF_F, 0.f};

    float maximum = reduce::block_max(local_stats.maximum);
    float exp_sum = reduce::block_sum(local_stats.exp_sum *
                                      expf(local_stats.maximum - maximum));

    float inv_sum = 1.f / exp_sum;

    size_t idx = blockIdx.x * blockDim.x * TILE_ITEMS + threadIdx.x;
#pragma unroll
    for (int k = 0; k < TILE_ITEMS; k++) {
        size_t i = idx + k * blockDim.x;
        if (i < N) {
            output[i] = expf(input[i] - maximum) * inv_sum;
        }
    }
}

struct Storage {
    SoftmaxStats *data;

    Storage() {
        cudaMalloc(&data, sizeof(SoftmaxStats) * MAX_TILES);
    }

    ~Storage() {
        cudaFree(data);
    }
};

// One GPU, default stream, 1 <= N <= MAX_N.
void solve(const float *input, float *output, int N) {
    constexpr int SHORT_ITEMS = 4;
    constexpr int FUSED_ITEMS = 16;

    if (N <= 1024) {
        const int threads = 32 * reduce::ceil(N, 32 * SHORT_ITEMS);
        tile_softmax<SHORT_ITEMS><<<1, threads>>>(input, output, nullptr, N);
        return;
    } else if (N <= MAX_FUSED_THREADS * FUSED_ITEMS) {
        const int threads = 32 * reduce::ceil(N, 32 * FUSED_ITEMS);
        tile_softmax<FUSED_ITEMS><<<1, threads>>>(input, output, nullptr, N);
        return;
    }

    thread_local Storage storage;

    const int tiles = reduce::ceil(N, TILE_SIZE);
    tile_softmax<TILE_ITEMS>
        <<<tiles, TILE_THREADS>>>(input, nullptr, storage.data, N);
    normalize<<<tiles, TILE_THREADS>>>(input, output, storage.data, N, tiles);
}