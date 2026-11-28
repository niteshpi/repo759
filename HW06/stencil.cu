#include "stencil.cuh"

__global__ void stencil_kernel(const float* image, const float* mask, float* output, unsigned int n,
                               unsigned int R) {
    // One dynamic shared array, split into three regions:
    // [ mask: 2R+1 ][ image tile: blockDim + 2R ][ output: blockDim ]
    extern __shared__ float shmem[];
    const unsigned int mask_len = 2 * R + 1;
    const unsigned int tile_len = blockDim.x + 2 * R;
    float* s_mask = shmem;
    float* s_image = s_mask + mask_len;
    float* s_out = s_image + tile_len;

    const unsigned int tid = threadIdx.x;
    // Signed 64-bit so (block_start - R) can go below 0 for the first block's left halo.
    const long long block_start = static_cast<long long>(blockIdx.x) * blockDim.x;
    const long long i = block_start + tid;

    // 1. Load the entire mask (blockDim.x >= 2R+1, so one pass covers it).
    if (tid < mask_len) {
        s_mask[tid] = mask[tid];
    }

    // 2. Load the image tile: this block's elements plus R halo elements on each side.
    //    Tile position pos maps to global index block_start - R + pos.
    //    Out-of-range positions are treated as 1 (per the assignment).
    for (unsigned int pos = tid; pos < tile_len; pos += blockDim.x) {
        const long long g = block_start - static_cast<long long>(R) + pos;
        s_image[pos] = (g >= 0 && g < static_cast<long long>(n)) ? image[g] : 1.0f;
    }

    // 3. Wait until the mask and tile are fully loaded. All threads (even those
    //    with i >= n) must reach this, so there is no early return above.
    __syncthreads();

    // 4. Compute output[i] = sum_{j=-R}^{R} image[i+j] * mask[j+R].
    //    image[i+j] sits at s_image[tid + R + j], i.e. s_image[tid + k] with k = j + R.
    if (i < n) {
        float sum = 0.0f;
        for (unsigned int k = 0; k < mask_len; ++k) {
            sum += s_image[tid + k] * s_mask[k];
        }
        s_out[tid] = sum;
        output[i] = s_out[tid];
    }
}

__host__ void stencil(const float* image, const float* mask, float* output, unsigned int n,
                      unsigned int R, unsigned int threads_per_block) {
    const unsigned int num_blocks = (n + threads_per_block - 1) / threads_per_block;
    const size_t shmem_bytes =
        static_cast<size_t>((2 * R + 1) + (threads_per_block + 2 * R) + threads_per_block) *
        sizeof(float);
    stencil_kernel<<<num_blocks, threads_per_block, shmem_bytes>>>(image, mask, output, n, R);
}
