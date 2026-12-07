#include "matmul.cuh"

// Tiled matrix multiplication C = A * B for n x n row-major matrices.
// Each block computes one block_dim x block_dim tile of C (one thread per
// element). The shared dimension is walked one tile at a time: each thread
// loads one element of A's tile and one of B's tile into shared memory, the
// block synchronizes, then every thread accumulates block_dim products from
// shared memory. Elements outside the matrix are loaded as 0, so any n works.
template <typename T>
__global__ void matmul_kernel(const T* A, const T* B, T* C, unsigned int n) {
    // Dynamic shared memory declared as raw bytes: a typed `extern __shared__ T[]`
    // would conflict between the int/float/double instantiations.
    extern __shared__ __align__(sizeof(double)) unsigned char smem[];
    const unsigned int bd = blockDim.x;
    T* As = reinterpret_cast<T*>(smem);  // bd x bd tile of A
    T* Bs = As + bd * bd;                // bd x bd tile of B

    const unsigned int tx = threadIdx.x;
    const unsigned int ty = threadIdx.y;
    const unsigned int row = blockIdx.y * bd + ty;
    const unsigned int col = blockIdx.x * bd + tx;

    T sum = 0;
    const unsigned int num_tiles = (n + bd - 1) / bd;
    for (unsigned int t = 0; t < num_tiles; ++t) {
        const unsigned int a_col = t * bd + tx;  // column of A this thread loads
        const unsigned int b_row = t * bd + ty;  // row of B this thread loads

        As[ty * bd + tx] =
            (row < n && a_col < n) ? A[static_cast<size_t>(row) * n + a_col] : T(0);
        Bs[ty * bd + tx] =
            (b_row < n && col < n) ? B[static_cast<size_t>(b_row) * n + col] : T(0);

        __syncthreads();  // both tiles fully loaded

        for (unsigned int k = 0; k < bd; ++k) {
            sum += As[ty * bd + k] * Bs[k * bd + tx];
        }

        __syncthreads();  // everyone done reading before the next tile overwrites
    }

    if (row < n && col < n) {
        C[static_cast<size_t>(row) * n + col] = sum;
    }
}

// Shared host-side launcher: 2D grid of block_dim x block_dim blocks, one kernel
// call, then cudaDeviceSynchronize for timing purposes.
template <typename T>
static void matmul_tiled(const T* A, const T* B, T* C, unsigned int n, unsigned int block_dim) {
    const dim3 block(block_dim, block_dim);
    const unsigned int blocks_per_side = (n + block_dim - 1) / block_dim;
    const dim3 grid(blocks_per_side, blocks_per_side);
    const size_t shmem_bytes = 2 * static_cast<size_t>(block_dim) * block_dim * sizeof(T);

    matmul_kernel<T><<<grid, block, shmem_bytes>>>(A, B, C, n);
    cudaDeviceSynchronize();
}

__host__ void matmul_1(const int* A, const int* B, int* C, unsigned int n,
                       unsigned int block_dim) {
    matmul_tiled<int>(A, B, C, n, block_dim);
}

__host__ void matmul_2(const float* A, const float* B, float* C, unsigned int n,
                       unsigned int block_dim) {
    matmul_tiled<float>(A, B, C, n, block_dim);
}

__host__ void matmul_3(const double* A, const double* B, double* C, unsigned int n,
                       unsigned int block_dim) {
    matmul_tiled<double>(A, B, C, n, block_dim);
}
