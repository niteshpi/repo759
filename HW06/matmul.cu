#include "matmul.cuh"

__global__ void matmul_kernel(const float* A, const float* B, float* C, size_t n){
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n * n) {
        size_t row = idx / n;
        size_t col = idx % n;
        float sum = 0.0f;
        for (size_t k = 0; k < n; ++k) {
            // __ldg: read A and B through the read-only data cache
            // (safe since the kernel never writes to A or B).
            sum += __ldg(&A[row * n + k]) * __ldg(&B[k * n + col]);
        }
        C[idx] = sum;
    }
}

void matmul(const float* A, const float* B, float* C, size_t n,
            unsigned int threads_per_block) {
    size_t num_blocks = (n * n + threads_per_block - 1) / threads_per_block;
    matmul_kernel<<<num_blocks, threads_per_block>>>(A, B, C, n);
}