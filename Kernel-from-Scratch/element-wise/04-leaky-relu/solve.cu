#include <cmath>
#include <cstddef>
#include <cuda_runtime.h>

#define CEIL(x, y) (((x) + (y) - 1) / (y))

constexpr int NUM_THREADS = 256;
constexpr float ALPHA = 0.01f;

__device__ __forceinline__ auto vector4_leaky_relu(float4 a) -> float4 {
    return make_float4(fmaxf(a.x, ALPHA * a.x),
                       fmaxf(a.y, ALPHA * a.y),
                       fmaxf(a.z, ALPHA * a.z),
                       fmaxf(a.w, ALPHA * a.w));
}

__global__ void leaky_relu(const float *input, float *output, int N) {
    size_t idx = threadIdx.x + blockIdx.x * blockDim.x;
    size_t stride = blockDim.x * gridDim.x;

    auto input4 = reinterpret_cast<const float4 *>(input);
    auto output4 = reinterpret_cast<float4 *>(output);

    size_t n4 = static_cast<size_t>(N) >> 2;

    for (size_t i = idx; i < n4; i += stride) {
        output4[i] = vector4_leaky_relu(input4[i]);
    }

    for (size_t i = n4 * 4 + idx; i < N; i += stride) {
        output[i] = fmaxf(input[i], ALPHA * input[i]);
    }
}

void solve(const float *input, float *output, int N) {
    if (N <= 0) {
        return;
    }

    int n4 = static_cast<size_t>(N) >> 2;

    leaky_relu<<<CEIL(n4, NUM_THREADS), NUM_THREADS>>>(input, output, N);
}
