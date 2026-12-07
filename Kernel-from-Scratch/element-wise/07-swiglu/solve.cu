#include <cstddef>
#include <cuda_runtime.h>

#define CEIL(x, y) (((x) + (y) - 1) / (y))

constexpr int NUM_THREADS = 256;

__device__ __forceinline__ auto vector4_swiglu(float4 a, float4 b) -> float4 {
    return make_float4(a.x / (1.f + expf(-a.x)) * b.x,
                       a.y / (1.f + expf(-a.y)) * b.y,
                       a.z / (1.f + expf(-a.z)) * b.z,
                       a.w / (1.f + expf(-a.w)) * b.w);
}

__global__ void swiglu(const float *input, float *output, int N) {
    size_t tid = threadIdx.x + blockIdx.x * blockDim.x;
    size_t stride = blockDim.x * gridDim.x;

    int half = N >> 1;

    auto A4 = reinterpret_cast<const float4 *>(input);
    auto B4 = reinterpret_cast<const float4 *>(input + half);
    auto output4 = reinterpret_cast<float4 *>(output);

    size_t n4 = (half & 3) == 0 ? half >> 2 : 0;

    for (size_t i = tid; i < n4; i += stride) {
        output4[i] = vector4_swiglu(A4[i], B4[i]);
    }

    for (size_t i = n4 * 4 + tid; i < half; i += stride) {
        output[i] = input[i] / (1.f + expf(-input[i])) * input[i + half];
    }
}

void solve(const float *input, float *output, int N) {
    // TODO
    int half = N >> 1;
    if (N <= 0) {
        return;
    }

    int count = (half & 3) == 0 ? half >> 2 : half;

    swiglu<<<CEIL(count, NUM_THREADS), NUM_THREADS>>>(input, output, N);
}
