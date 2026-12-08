#include <cmath>
#include <cstddef>
#include <cuda_runtime.h>

#define CEIL(x, y) (((x) + (y) - 1) / (y))

constexpr int NUM_THREADS = 256;

__device__ __forceinline__ void vec4_fuse_adamw(float4 &params,
                                                float4 grad,
                                                float4 &m,
                                                float4 &v,
                                                float decay_factor,
                                                float denom_scale,
                                                float scaled_eps,
                                                float lr,
                                                float beta1,
                                                float beta2) {
    m.x = beta1 * m.x + (1 - beta1) * grad.x;
    v.x = beta2 * v.x + (1 - beta2) * grad.x * grad.x;
    params.x = params.x * decay_factor -
               lr * m.x / (denom_scale * sqrtf(v.x) + scaled_eps);

    m.y = beta1 * m.y + (1 - beta1) * grad.y;
    v.y = beta2 * v.y + (1 - beta2) * grad.y * grad.y;
    params.y = params.y * decay_factor -
               lr * m.y / (denom_scale * sqrtf(v.y) + scaled_eps);

    m.z = beta1 * m.z + (1 - beta1) * grad.z;
    v.z = beta2 * v.z + (1 - beta2) * grad.z * grad.z;
    params.z = params.z * decay_factor -
               lr * m.z / (denom_scale * sqrtf(v.z) + scaled_eps);

    m.w = beta1 * m.w + (1 - beta1) * grad.w;
    v.w = beta2 * v.w + (1 - beta2) * grad.w * grad.w;
    params.w = params.w * decay_factor -
               lr * m.w / (denom_scale * sqrtf(v.w) + scaled_eps);
}

__global__ void fused_adamw(float *params,
                            const float *grad,
                            float *m,
                            float *v,
                            int N,
                            float decay_factor,
                            float denom_scale,
                            float scaled_eps,
                            float lr,
                            float beta1,
                            float beta2) {
    size_t idx = threadIdx.x + blockIdx.x * blockDim.x;
    size_t stride = blockDim.x * gridDim.x;

    auto params4 = reinterpret_cast<float4 *>(params);
    auto grad4 = reinterpret_cast<const float4 *>(grad);
    auto m4 = reinterpret_cast<float4 *>(m);
    auto v4 = reinterpret_cast<float4 *>(v);

    size_t n4 = static_cast<size_t>(N) >> 2;

    for (size_t i = idx; i < n4; i += stride) {
        vec4_fuse_adamw(params4[i],
                        grad4[i],
                        m4[i],
                        v4[i],
                        decay_factor,
                        denom_scale,
                        scaled_eps,
                        lr,
                        beta1,
                        beta2);
    }

    for (size_t i = n4 * 4 + idx; i < N; i += stride) {
        m[i] = beta1 * m[i] + (1 - beta1) * grad[i];
        v[i] = beta2 * v[i] + (1 - beta2) * grad[i] * grad[i];
        params[i] = params[i] * decay_factor -
                    lr * m[i] / (denom_scale * sqrtf(v[i]) + scaled_eps);
    }
}

void solve(float *params,
           const float *grad,
           float *m,
           float *v,
           int N,
           float lr,
           float beta1,
           float beta2,
           float eps,
           float weight_decay,
           int t) {
    // TODO
    float tf = static_cast<float>(t);
    float b1 = 1 - powf(beta1, tf);
    float b2 = 1 - powf(beta2, tf);

    float decay_factor = 1 - lr * weight_decay;
    float denom_scale = b1 / sqrtf(b2);
    float scaled_eps = b1 * eps;

    if (N <= 0) {
        return;
    }

    int n4 = N >> 2;

    int blocks = CEIL(n4, NUM_THREADS);
    blocks = blocks > 0 ? blocks : 1;

    fused_adamw<<<blocks, NUM_THREADS>>>(params,
                                         grad,
                                         m,
                                         v,
                                         N,
                                         decay_factor,
                                         denom_scale,
                                         scaled_eps,
                                         lr,
                                         beta1,
                                         beta2);
}
