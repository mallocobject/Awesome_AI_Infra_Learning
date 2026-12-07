#include <cstddef>
#include <cuda_runtime.h>
#include <tuple>
#include <utility>

#define CEIL(x, y) (((x) + (y) - 1) / (y))

constexpr int NUM_THREADS = 256;

template <char OP>
__device__ __forceinline__ auto vector4_op(float4 a, float4 b) -> float4 {
    if constexpr (OP == '*') {
        return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
    } else if (OP == '+') {
        return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    } else if (OP == '-') {
        return make_float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w);
    }

    return float4{};
}

__device__ __forceinline__ auto vector4_rope(
    float4 Q1, float4 Q2, float4 cos1, float4 cos2, float4 sin1, float4 sin2)
    -> std::pair<float4, float4> {
    float4 q1_cos = vector4_op<'*'>(Q1, cos1);
    float4 q1_sin = vector4_op<'*'>(Q1, sin1);
    float4 q2_cos = vector4_op<'*'>(Q2, cos2);
    float4 q2_sin = vector4_op<'*'>(Q2, sin2);

    return {
        vector4_op<'-'>(q1_cos, q2_sin),
        vector4_op<'+'>(q1_sin, q2_cos),
    };
}

__global__ void
rope(float *Q, float *cos, float *sin, float *output, int M, int half_D) {
    size_t col = threadIdx.x + blockIdx.x * blockDim.x;
    size_t row_begin = threadIdx.y + blockIdx.y * blockDim.y;
    size_t row_stride = blockDim.y * gridDim.y;

    int n4 = (half_D & 3) == 0 ? half_D >> 2 : 0;

    // // 无关人员立即撤离现场
    // if (col >= (n4 ? n4 : half_D)) {
    //     return;
    // }

    auto Q4 = reinterpret_cast<const float4 *>(Q);
    auto sin4 = reinterpret_cast<const float4 *>(sin);
    auto cos4 = reinterpret_cast<const float4 *>(cos);
    auto output4 = reinterpret_cast<float4 *>(output);

    for (size_t row = row_begin; col < n4 && row < M; row += row_stride) {
        size_t idx1 = row * (n4 * 2) + col;
        size_t idx2 = idx1 + n4;
        std::tie(output4[idx1], output4[idx2]) = vector4_rope(
            Q4[idx1], Q4[idx2], cos4[idx1], cos4[idx2], sin4[idx1], sin4[idx2]);
    }

    size_t tail = n4 * 4 + col;
    for (size_t row = row_begin; tail < half_D && row < M; row += row_stride) {
        size_t idx1 = row * (half_D * 2) + tail;
        size_t idx2 = idx1 + half_D;
        output[idx1] = Q[idx1] * cos[idx1] - Q[idx2] * sin[idx2];
        output[idx2] = Q[idx1] * sin[idx1] + Q[idx2] * cos[idx2];
    }
}

void solve(float *Q, float *cos, float *sin, float *output, int M, int D) {
    // TODO

    if (M <= 0 || D <= 0 || D % 2 != 0) {
        return;
    }

    int half_D = D >> 1;

    dim3 threads{};
    dim3 blocks{};

    while (threads.x < half_D && threads.x < 128) {
        threads.x <<= 1;
    }
    blocks.x = CEIL(half_D, threads.x);

    threads.y = NUM_THREADS / threads.x;

    blocks.y = CEIL(M, threads.y);

    if (blocks.y > 65535) {
        blocks.y = 65535;
    }

    rope<<<blocks, threads>>>(Q, cos, sin, output, M, half_D);
}
