#include <cstddef>
#include <cuda_runtime.h>

#define CEIL(x, y) (((x) + (y) - 1) / (y))

constexpr int NUM_THREADS = 256;

__device__ __forceinline__ auto uchar4_inversion(uchar4 a) -> uchar4 {
    return make_uchar4(255 - a.x, 255 - a.y, 255 - a.z, a.w);
}

__global__ void color_inversion(unsigned char *image, int N) {
    size_t idx = threadIdx.x + blockIdx.x * blockDim.x;
    size_t stride = blockDim.x * gridDim.x;

    uchar4 *image4 = reinterpret_cast<uchar4 *>(image);

    for (size_t i = idx; i < N; i += stride) {
        image4[i] = uchar4_inversion(image4[i]);
    }
}

void solve(unsigned char *image, int width, int height) {
    int N = width * height;

    if (N <= 0) {
        return;
    }

    color_inversion<<<CEIL(N, NUM_THREADS), NUM_THREADS>>>(image, N);
}
