#include "../reduce.cuh"
#include <algorithm>
#include <cstddef>

constexpr int THREADS = 256;
constexpr int MAX_BLOCKS = 512;

__global__ void reduce_sum(const float *input, float *output, int N) {
    size_t tid = threadIdx.x;
    size_t idx = blockIdx.x * blockDim.x + tid;
    size_t stride = blockDim.x * gridDim.x;

    float sum = 0.f;
    for (size_t i = idx; i < N; i += stride) {
        sum += input[i];
    }

    float total = reduce::block_sum(sum);

    if (tid == 0) {
        atomicAdd(output, total);
    }
}

void solve(const float *input, float *output, int N) {
    const int blocks = std::min(reduce::ceil(N, THREADS), MAX_BLOCKS);
    cudaMemsetAsync(output, 0, sizeof(float));
    reduce_sum<<<blocks, THREADS>>>(input, output, N);
}