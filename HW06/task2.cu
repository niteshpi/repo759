#include "stencil.cuh"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

// Checks a CUDA call; on failure prints the error and exits.
// Process exit releases all device memory, so no manual cleanup is needed here.
#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err_ = (call);                                            \
        if (err_ != cudaSuccess) {                                            \
            std::fprintf(stderr, "%s failed at %s:%d: %s\n", #call, __FILE__, \
                         __LINE__, cudaGetErrorString(err_));                 \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

int main(int argc, char* argv[]) {
    if (argc != 4) {
        std::fprintf(stderr, "Usage: %s n R threads_per_block\n", argv[0]);
        return 1;
    }

    const unsigned int n = std::stoul(argv[1]);
    const unsigned int R = std::stoul(argv[2]);
    const unsigned int threads_per_block = std::stoul(argv[3]);
    if (n == 0 || R == 0 || threads_per_block == 0) {
        std::fprintf(stderr, "n, R and threads_per_block must be positive integers.\n");
        return 1;
    }
    if (threads_per_block < 2 * R + 1) {
        std::fprintf(stderr, "threads_per_block must be >= 2 * R + 1.\n");
        return 1;
    }

    const unsigned int mask_len = 2 * R + 1;
    const size_t image_bytes = static_cast<size_t>(n) * sizeof(float);
    const size_t mask_bytes = static_cast<size_t>(mask_len) * sizeof(float);

    // Host arrays: image and mask filled with random values in [-1, 1].
    std::mt19937 rng(std::random_device{}());
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<float> hImage(n);
    std::vector<float> hMask(mask_len);
    std::vector<float> hOutput(n);
    for (unsigned int i = 0; i < n; ++i) {
        hImage[i] = dist(rng);
    }
    for (unsigned int i = 0; i < mask_len; ++i) {
        hMask[i] = dist(rng);
    }

    // Device arrays.
    float* dImage = nullptr;
    float* dMask = nullptr;
    float* dOutput = nullptr;
    CUDA_CHECK(cudaMalloc(&dImage, image_bytes));
    CUDA_CHECK(cudaMalloc(&dMask, mask_bytes));
    CUDA_CHECK(cudaMalloc(&dOutput, image_bytes));

    CUDA_CHECK(cudaMemcpy(dImage, hImage.data(), image_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dMask, hMask.data(), mask_bytes, cudaMemcpyHostToDevice));

    // Time only the stencil call.
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    stencil(dImage, dMask, dOutput, n, R, threads_per_block);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaGetLastError());

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

    CUDA_CHECK(cudaMemcpy(hOutput.data(), dOutput, image_bytes, cudaMemcpyDeviceToHost));

    std::printf("%f\n", hOutput[n - 1]);
    std::printf("%f\n", ms);

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(dImage));
    CUDA_CHECK(cudaFree(dMask));
    CUDA_CHECK(cudaFree(dOutput));
    return 0;
}
