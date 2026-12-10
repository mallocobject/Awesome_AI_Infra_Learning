#pragma once

#include <cmath>
#include <concepts>
#include <cstddef>
#include <cuda_runtime.h>
#include <functional>
#include <math_constants.h>
#include <type_traits>
#include <utility>

namespace reduce {
template <std::integral T>
__device__ __host__ __forceinline__ constexpr T ceil(T a, T b) {
    return (a + b - 1) / b;
}

template <typename Callable>
    requires std::
        is_invocable_r_v<float, std::remove_cvref_t<Callable>, float, float>
    __device__ __forceinline__ float warp_reduce(float value, Callable &&fn) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value = fn(value, __shfl_xor_sync(0xffffffffu, value, offset));
    }

    return value;
}

template <typename Callable>
    requires std::
        is_invocable_r_v<float, std::remove_cvref_t<Callable>, float, float>
    __device__ __forceinline__ float
    block_reduce(float value, float indentity, Callable &&fn) {
    __shared__ float total_warp[32];
    __shared__ float total_block;

    value = warp_reduce(value, std::forward<Callable>(fn));

    if (blockDim.x == 32) {
        return value;
    }

    std::size_t tid = threadIdx.x;
    std::size_t lane_id = tid & 31;
    std::size_t warp_id = tid >> 5;

    if (lane_id == 0) {
        total_warp[warp_id] = value;
    }

    __syncthreads();

    if (warp_id == 0) {
        value = (lane_id < (blockDim.x >> 5)) ? total_warp[lane_id] : indentity;
        value = warp_reduce(value, std::forward<Callable>(fn));
        if (lane_id == 0) {
            total_block = value;
        }
    }

    __syncthreads();

    return total_block;
}

__device__ __forceinline__ float block_max(float value) {
    return block_reduce(value, -CUDART_INF_F, [](float a, float b) {
        return std::fmaxf(a, b);
    });
}

__device__ __forceinline__ float block_sum(float value) {
    return block_reduce(value, 0.f, [](float a, float b) { return a + b; });
}
} // namespace reduce