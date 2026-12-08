#include "reduce.cuh"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

// Checks a CUDA call; on failure prints the error and exits.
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
        std::fprintf(stderr, "Usage: %s N threads_per_block\n", argv[0]);
        return 1;
    }

    const unsigned int N = std::stoul(argv[1]);
    const unsigned int threads_per_block = std::stoul(argv[2]);
    if (N == 0 || threads_per_block == 0 || threads_per_block > 1024) {
        std::fprintf(stderr, "N must be positive and threads_per_block in [1, 1024].\n");
        return 1;
    }

    // Host array with random values in [-1, 1].
    std::mt19937 rng(std::random_device{}());
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> hInput(N);
    for (unsigned int i = 0; i < N; ++i) {
        hInput[i] = dist(rng);
    }

    // Device input (length N) and output (one slot per block of the first call).
    const unsigned int first_blocks = (N + 2 * threads_per_block - 1) / (2 * threads_per_block);
    float* dInput = nullptr;
    float* dOutput = nullptr;
    CUDA_CHECK(cudaMalloc(&dInput, static_cast<size_t>(N) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dOutput, static_cast<size_t>(first_blocks) * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dInput, hInput.data(), static_cast<size_t>(N) * sizeof(float),
                          cudaMemcpyHostToDevice));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    reduce(&dInput, &dOutput, N, threads_per_block);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaGetLastError());

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

    // reduce() swaps the pointers, so dInput now points at the buffer whose
    // first element holds the total.
    float sum = 0.0f;
    CUDA_CHECK(cudaMemcpy(&sum, dInput, sizeof(float), cudaMemcpyDeviceToHost));

    std::printf("%f\n", sum);
    std::printf("%f\n", ms);

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(dInput));
    CUDA_CHECK(cudaFree(dOutput));
    return 0;
}
