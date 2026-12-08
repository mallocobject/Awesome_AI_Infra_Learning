#pragma once
#include <cmath>
#include <cuda_runtime.h>
#include <functional>
#include <math_constants.h>
#include <utility>

namespace reduce_detail {
template <typename F>
__device__ __forceinline__ float warp_reduce(float value, F func) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value = func(value, __shfl_xor_sync(0xffffffffu, value, offset));
    }
    return value;
}

template <typename F>
__device__ __forceinline__ float
block_reduce(float value, float identity, F func) {
    __shared__ float warp_totals[32];
    __shared__ float block_total;

    value = warp_reduce(value, func);
    if (blockDim.x == 32) {
        return value;
    }

    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    if (lane == 0) {
        warp_totals[warp] = value;
    }
    __syncthreads();

    if (warp == 0) {
        const float partial =
            (lane < blockDim.x / 32) ? warp_totals[lane] : identity;
        const float total = warp_reduce(partial, func);
        if (lane == 0) {
            block_total = total;
        }
    }
    __syncthreads();

    return block_total;
}

} // namespace reduce_detail

// Every thread receives the FP32 block result.
__device__ __forceinline__ float block_sum(float value) {
    return reduce_detail::block_reduce(
        value, 0.0f, [](float a, float b) { return a + b; });
}

__device__ __forceinline__ float block_max(float value) {
    return reduce_detail::block_reduce(
        value, -CUDART_INF_F, [](float a, float b) { return fmaxf(a, b); });
}
