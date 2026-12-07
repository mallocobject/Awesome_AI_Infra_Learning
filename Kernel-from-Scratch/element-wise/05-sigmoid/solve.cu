#include <cstddef>
#include <cuda_runtime.h>

#define CEIL(x, y) (((x) + (y) - 1) / (y))

constexpr int NUM_THREADS = 256;

__device__ __forceinline__ auto vector4_sigmoid(float4 a) -> float4 {
    return make_float4(1.f / (1.f + expf(-a.x)),
                       1.f / (1.f + expf(-a.y)),
                       1.f / (1.f + expf(-a.z)),
                       1.f / (1.f + expf(-a.w)));
}

__global__ void sigmoid(const float *input, float *output, int N) {
    size_t tid = threadIdx.x + blockIdx.x * blockDim.x;
    size_t stride = blockDim.x * gridDim.x;

    auto input4 = reinterpret_cast<const float4 *>(input);
    auto output4 = reinterpret_cast<float4 *>(output);

    size_t n4 = static_cast<size_t>(N) >> 2;

    for (size_t i = tid; i < n4; i += stride) {
        output4[i] = vector4_sigmoid(input4[i]);
    }

    for (size_t i = n4 + tid; i < N; i += stride) {
        output[i] = 1.f / (1.f + expf(-input[i]));
    }
}

void solve(const float *input, float *output, int N) {
    // TODO
    if (N <= 0) {
        return;
    }

    int n4 = static_cast<size_t>(N) >> 2;
    sigmoid<<<CEIL(n4, NUM_THREADS), NUM_THREADS>>>(input, output, N);
}
