#include <cstddef>
#include <cuda_runtime.h>

#define CEIL(x, y) (((x) + (y) - 1) / (y))

constexpr int NUM_THREADS = 256;

__device__ __forceinline__ auto vector4_add(float4 a, float4 b) -> float4 {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

__global__ void vector_add(const float *A, const float *B, float *C, int N) {
    size_t idx = threadIdx.x + blockIdx.x * blockDim.x;
    size_t stride = blockDim.x * gridDim.x;

    const float4 *A4 = reinterpret_cast<const float4 *>(A);
    const float4 *B4 = reinterpret_cast<const float4 *>(B);
    float4 *C4 = reinterpret_cast<float4 *>(C);

    size_t n4 = static_cast<size_t>(N) >> 2;

    for (size_t i = idx; i < n4; i += stride) {
        C4[i] = vector4_add(A4[i], B4[i]);
    }

    for (size_t i = n4 * 4 + idx; i < N; i += stride) {
        C[i] = A[i] + B[i];
    }
}

void solve(const float *A, const float *B, float *C, int N) {
    if (N <= 0) {
        return;
    }

    int n4 = static_cast<size_t>(N) >> 2;

    vector_add<<<CEIL(n4, NUM_THREADS), NUM_THREADS>>>(A, B, C, N);
}
