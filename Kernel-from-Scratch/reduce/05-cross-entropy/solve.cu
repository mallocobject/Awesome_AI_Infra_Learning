#include "../reduce.cuh"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cuda_runtime.h>

#define CEIL(x, y) (((x) + (y) - 1) / (y))

constexpr int THREADS = 256;
constexpr int MAX_BLOCKS = 512;
constexpr int ITEMS = 8;

__global__ void cross_entropy_kernel(
    const float *logits, const int *true_labels, float *loss, int N, int C) {
    size_t tid = threadIdx.x;
    float loss_sum = 0.f;
    for (size_t row = blockIdx.x; row < N; row += gridDim.x) {
        const float *row_logits = logits + row * C;
        float values[ITEMS]{};

        float maximum = -CUDART_INF_F;

        for (size_t k = 0; k < ITEMS; k++) {
            size_t i = tid + k * blockDim.x;
            values[k] = (i < C) ? row_logits[i] : -CUDART_INF_F;
            maximum = fmaxf(maximum, values[k]);
        }

        maximum = reduce::block_max(maximum);

        float sum_exp = 0.f;
        for (size_t k = 0; k < ITEMS; k++) {
            sum_exp += expf(values[k] - maximum);
        }

        sum_exp = reduce::block_sum(sum_exp);
        if (tid == 0) {
            loss_sum += maximum - row_logits[true_labels[row]] + logf(sum_exp);
        }
    }

    if (tid == 0) {
        atomicAdd(loss, loss_sum / N);
    }
}

void solve(
    const float *logits, const int *true_labels, float *loss, int N, int C) {
    // TODO
    int blocks = std::min(MAX_BLOCKS, N);
    cudaMemsetAsync(loss, 0, sizeof(float));
    cross_entropy_kernel<<<blocks, THREADS>>>(logits, true_labels, loss, N, C);
}
