#include "../reduce.cuh"
#include <cmath>
#include <cstddef>
#include <cuda_runtime.h>

#define CEIL(x, y) (((x) + (y) - 1) / (y))

__global__ void row_reduce_kernel(
    const float *input, float *row_sum, float *row_max, int M, int N) {
    size_t tid = threadIdx.x;

    size_t items = reduce::ceil<int>(N, blockDim.x); // 每个线程处理多少个元素

    float sum = 0.f;
    float maximum = -CUDART_INF;
    for (int k = 0; k < items; k++) {
        int j = tid + k * blockDim.x;
        size_t i = blockIdx.x * N + j;

        if (i < M * N && j < N) {
            sum += input[i];
            maximum = fmaxf(maximum, input[i]);
        }
    }

    sum = reduce::block_sum(sum);
    maximum = reduce::block_max(maximum);

    if (tid == 0) {
        row_sum[blockIdx.x] = sum;
        row_max[blockIdx.x] = maximum;
    }
}

void solve(const float *input, float *row_sum, float *row_max, int M, int N) {
    row_reduce_kernel<<<M, 256>>>(input, row_sum, row_max, M, N);
}
