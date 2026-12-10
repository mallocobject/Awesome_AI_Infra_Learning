#include "../reduce.cuh"
#include <cmath>
#include <cstddef>
#include <cuda_runtime.h>

#define CEIL(x, y) (((x) + (y) - 1) / (y))

__global__ void
row_softmax_kernel(const float *input, float *output, int M, int N) {
    size_t tid = threadIdx.x;

    const float *row_input = input + N * blockIdx.x;
    float *row_output = output + N * blockIdx.x;

    float maximum = -CUDART_INF_F;
#pragma unroll
    for (int i = tid; i < N; i += blockDim.x) {
        maximum = fmaxf(maximum, row_input[i]);
    }

    maximum = reduce::block_max(maximum);

    float exp_sum = 0.f;
#pragma unroll
    for (int i = tid; i < N; i += blockDim.x) {
        exp_sum += expf(row_input[i] - maximum);
    }

    float inv_exp_sum = 1.f / reduce::block_sum(exp_sum);

#pragma unroll
    for (int i = tid; i < N; i += blockDim.x) {
        row_output[i] = expf(row_input[i] - maximum) * inv_exp_sum;
    }
}

void solve(const float *input, float *output, int M, int N) {
    row_softmax_kernel<<<M, 256>>>(input, output, M, N);
}
