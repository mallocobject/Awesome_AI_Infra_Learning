#include <cstddef>
#include <cuda_runtime.h>

#define CEIL(x, y) (((x) + (y) - 1) / (y))

__global__ void weight_dequantization(const float *X,
                                      const float *S,
                                      float *Y,
                                      int M,
                                      int N,
                                      int TILE,
                                      int tile_cols) {
    const size_t col = threadIdx.x + blockIdx.x * blockDim.x;
    const size_t row_begin = threadIdx.y + blockIdx.y * blockDim.y;
    const size_t row_stride = blockDim.y * gridDim.y;

    const int tile_col = col / TILE;
    for (size_t row = row_begin; row < M && col < N; row += row_stride) {
        const size_t idx = row * N + col;
        const size_t tile_idx = (row / TILE) * tile_cols + tile_col;
        const float tile_factor = S[tile_idx];

        Y[idx] = X[idx] * tile_factor;
    }
}

void solve(const float *X, const float *S, float *Y, int M, int N, int TILE) {
    // TODO
    dim3 threads{};
    while (threads.x < 128 && threads.x < N) {
        threads.x <<= 1;
    }

    threads.y = CEIL(256, threads.x);

    dim3 blocks{};
    blocks.x = CEIL(N, threads.x);

    blocks.y = CEIL(M, threads.y);
    if (blocks.y > 65535) {
        blocks.y = 65535;
    }

    weight_dequantization<<<blocks, threads>>>(
        X, S, Y, M, N, TILE, CEIL(N, TILE));
}
