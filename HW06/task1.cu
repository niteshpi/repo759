#include "matmul.cuh"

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
    if (argc != 3) {
        std::fprintf(stderr, "Usage: %s n threads_per_block\n", argv[0]);
        return 1;
    }

    const size_t n = std::stoul(argv[1]);
    const unsigned int threads_per_block = std::stoul(argv[2]);
    if (n == 0 || threads_per_block == 0) {
        std::fprintf(stderr, "n and threads_per_block must be positive integers.\n");
        return 1;
    }

    const size_t num_elems = n * n;
    const size_t bytes = num_elems * sizeof(float);

    // Host matrices (1D row-major), filled with random values in [-1, 1].
    std::mt19937 rng(std::random_device{}());
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<float> hA(num_elems);
    std::vector<float> hB(num_elems);
    for (size_t i = 0; i < num_elems; ++i) {
        hA[i] = dist(rng);
        hB[i] = dist(rng);
    }

    // Device matrices.
    float* dA = nullptr;
    float* dB = nullptr;
    float* dC = nullptr;
    CUDA_CHECK(cudaMalloc(&dA, bytes));
    CUDA_CHECK(cudaMalloc(&dB, bytes));
    CUDA_CHECK(cudaMalloc(&dC, bytes));

    CUDA_CHECK(cudaMemcpy(dA, hA.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB.data(), bytes, cudaMemcpyHostToDevice));

    // Time only the matmul call.
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    matmul(dA, dB, dC, n, threads_per_block);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaGetLastError());

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

    // Only the last element is needed, so copy back just that one float.
    float last = 0.0f;
    CUDA_CHECK(cudaMemcpy(&last, dC + (num_elems - 1), sizeof(float),
                          cudaMemcpyDeviceToHost));

    std::printf("%f\n", last);
    std::printf("%f\n", ms);

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));
    return 0;
}
