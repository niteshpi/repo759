#include "reduce.cuh"

#include <utility>

// Reduction #4, "first add during global load": each block reduces
// 2 * blockDim.x input elements. Every thread adds two elements while loading
// them into shared memory, then the block does a tree reduction in shared
// memory. Block b writes its partial sum to g_odata[b].
__global__ void reduce_kernel(float* g_idata, float* g_odata, unsigned int n) {
    extern __shared__ float sdata[];

    const unsigned int tid = threadIdx.x;
    const size_t i = static_cast<size_t>(blockIdx.x) * (2 * blockDim.x) + tid;

    // First add during load (out-of-range elements count as 0).
    float sum = 0.0f;
    if (i < n) sum = g_idata[i];
    if (i + blockDim.x < n) sum += g_idata[i + blockDim.x];
    sdata[tid] = sum;
    __syncthreads();

    // If blockDim.x is not a power of 2, first fold the extra elements onto
    // the largest power of 2 below it, so the halving loop below is exact.
    unsigned int p = 1;
    while (p * 2 <= blockDim.x) p *= 2;
    if (tid < blockDim.x - p) sdata[tid] += sdata[tid + p];
    __syncthreads();

    // Tree reduction in shared memory (sequential addressing).
    for (unsigned int s = p / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }

    if (tid == 0) g_odata[blockIdx.x] = sdata[0];
}

// Calls reduce_kernel repeatedly: each call shrinks n elements to
// ceil(n / (2 * threads_per_block)) partial sums. Input and output buffers are
// swapped after every call, so when n reaches 1 the total is in (*input)[0].
// That is why the pointers are passed by address: the caller's *input then
// points at the buffer that holds the result.
__host__ void reduce(float** input, float** output, unsigned int N,
                     unsigned int threads_per_block) {
    const size_t shmem_bytes = threads_per_block * sizeof(float);
    unsigned int n = N;
    while (n > 1) {
        const unsigned int blocks = (n + 2 * threads_per_block - 1) / (2 * threads_per_block);
        reduce_kernel<<<blocks, threads_per_block, shmem_bytes>>>(*input, *output, n);
        std::swap(*input, *output);
        n = blocks;
    }
    cudaDeviceSynchronize();
}
