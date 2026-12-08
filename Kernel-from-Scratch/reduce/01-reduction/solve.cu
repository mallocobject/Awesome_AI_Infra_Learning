#include <cstddef>
#include <cuda_runtime.h>

#define CEIL(x, y) (((x) + (y) - 1) / (y))

constexpr int NUM_THREADS = 256;

__global__ void reduction_stage1(const float *input, float *partial, int N) {
    extern __shared__ float tmp[];

    size_t tid = threadIdx.x;
    size_t stride = blockDim.x * gridDim.x;
    size_t gtid = blockIdx.x * blockDim.x + tid;

    float sum = 0.f;
    for (size_t i = gtid; i < N; i += stride) {
        sum += input[i];
    }

    tmp[tid] = sum;

    __syncthreads();

    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            tmp[tid] += tmp[tid + s];
        }

        __syncthreads();
    }

    if (tid == 0) {
        partial[blockIdx.x] = tmp[0];
    }
}

__global__ void reduction(const float *partial, float *output, int blocks) {
    extern __shared__ float tmp[];

    size_t tid = threadIdx.x;
    size_t stride = blockDim.x;

    float sum = 0.f;
    for (size_t i = tid; i < blocks; i += stride) {
        sum += partial[i];
    }

    tmp[tid] = sum;

    __syncthreads();

    for (int s = stride >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            tmp[tid] += tmp[tid + s];
        }

        __syncthreads();
    }

    if (tid == 0) {
        *output = tmp[0];
    }
}

void solve(const float *input, float *output, int N) {
    // TODO

    if (N <= 0) {
        return;
    }

    int threads = NUM_THREADS;
    int blocks = CEIL(N, threads);
    if (blocks > 1024) {
        blocks = 1024;
    }

    size_t shmem = sizeof(float) * threads;

    float *partial;
    cudaMalloc(&partial, sizeof(float) * blocks);

    reduction_stage1<<<blocks, threads, shmem>>>(input, partial, N);

    reduction<<<1, threads, shmem>>>(partial, output, blocks);

    cudaFree(partial);
}
