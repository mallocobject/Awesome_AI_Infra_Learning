#pragma once

#include <cmath>
#include <cstddef>
#include <functional>
#include <math_constants.h>
#include <type_traits>
#include <utility>
namespace reduce {
namespace detail {
template <typename Callable>
    requires std::is_invocable_r_v<float, Callable, float, float>
__device__ __forceinline__ auto warp_reduce(float value, Callable &&fn)
    -> float {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value = std::invoke(std::forward<Callable>(fn),
                            value,
                            __shfl_xor_sync(0xffffffffu, value, offset));
    }

    return value;
}

template <typename Callable>
    requires std::is_invocable_r_v<float, Callable, float, float>
__device__ __forceinline__ auto
block_reduce(float value, float identity, Callable &&fn) -> float {
    __shared__ float total_warps[32];
    __shared__ float total_block;

    value = warp_reduce(value, std::forward<Callable>(fn));

    if (blockDim.x == 32) {
        return value;
    }

    size_t lane = threadIdx.x % 32;
    size_t warp = threadIdx.x / 32;

    if (lane == 0) {
        total_warps[warp] = value;
    }

    __syncthreads();

    if (warp == 0) {
        value = (lane < blockDim.x / 32) ? total_warps[lane] : identity;
        value = warp_reduce(value, std::forward<Callable>(fn));
        if (lane == 0) {
            total_block = value;
        }
    }

    __syncthreads();

    return total_block;
}
} // namespace detail

__device__ __forceinline__ auto block_sum(float value) -> float {
    return detail::block_reduce(
        value, 0.f, [](float a, float b) { return a + b; });
}

__device__ __forceinline__ auto block_max(float value) -> float {
    return detail::block_reduce(
        value, -CUDART_INF_F, [](float a, float b) { return fmaxf(a, b); });
}

} // namespace reduce