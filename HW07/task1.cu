#include "matmul.cuh"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <type_traits>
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

// Prefetches managed memory to the GPU (the API changed in CUDA 13).
static void prefetch_to_device(const void* ptr, size_t bytes, int device) {
#if CUDART_VERSION >= 13000
    cudaMemLocation loc{};
    loc.type = cudaMemLocationTypeDevice;
    loc.id = device;
    CUDA_CHECK(cudaMemPrefetchAsync(ptr, bytes, loc, 0));
#else
    CUDA_CHECK(cudaMemPrefetchAsync(ptr, bytes, device));
#endif
}

// Runs one matmul_* function on its own n x n managed matrices A, B, C of type
// T, filled from the shared random base values (converted to T), then prints
// C's first element, last element and the time (ms).
template <typename T>
void run(void (*matmul_fn)(const T*, const T*, T*, unsigned int, unsigned int),
         const std::vector<float>& baseA, const std::vector<float>& baseB, unsigned int n,
         unsigned int block_dim) {
    const size_t count = static_cast<size_t>(n) * n;
    const size_t bytes = count * sizeof(T);

    T* A = nullptr;
    T* B = nullptr;
    T* C = nullptr;
    CUDA_CHECK(cudaMallocManaged(&A, bytes));
    CUDA_CHECK(cudaMallocManaged(&B, bytes));
    CUDA_CHECK(cudaMallocManaged(&C, bytes));

    // float: used as is; double: exact widening; int: truncated toward zero.
    for (size_t i = 0; i < count; ++i) {
        A[i] = static_cast<T>(baseA[i]);
        B[i] = static_cast<T>(baseB[i]);
        C[i] = static_cast<T>(0);
    }

    // Move the matrices to the GPU before timing, so page migration is not
    // counted as matmul time.
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    prefetch_to_device(A, bytes, device);
    prefetch_to_device(B, bytes, device);
    prefetch_to_device(C, bytes, device);
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    matmul_fn(A, B, C, n, block_dim);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaGetLastError());

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

    // float/double elements are printed with fixed decimals;
    // int elements and the time use the default format.
    if constexpr (std::is_floating_point_v<T>) {
        std::cout << std::fixed << std::setprecision(6) << C[0] << "\n"
                  << C[count - 1] << "\n"
                  << std::defaultfloat;
    } else {
        std::cout << C[0] << "\n" << C[count - 1] << "\n";
    }
    std::cout << ms << "\n";

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(A));
    CUDA_CHECK(cudaFree(B));
    CUDA_CHECK(cudaFree(C));
}

int main(int argc, char* argv[]) {
    if (argc != 3) {
        std::fprintf(stderr, "Usage: %s n block_dim\n", argv[0]);
        return 1;
    }

    const unsigned int n = std::stoul(argv[1]);
    const unsigned int block_dim = std::stoul(argv[2]);
    if (n == 0 || block_dim == 0 || block_dim > 32) {
        std::fprintf(stderr, "n must be positive and block_dim in [1, 32].\n");
        return 1;
    }

    // Random floats in [-100, 100], generated once. Each type gets its own
    // matrices filled from these: float uses them directly, double gets an
    // exact copy (so float and double results should agree closely), and int
    // gets them truncated to integers in [-99, 99]. The wide range keeps the
    // truncated int values varied; the largest possible int sum,
    // 99 * 99 * 2^14 (about 1.6e8), is well below INT_MAX.
    const size_t count = static_cast<size_t>(n) * n;
    std::mt19937 rng(std::random_device{}());
    std::uniform_real_distribution<float> dist(-100.0f, 100.0f);
    std::vector<float> baseA(count);
    std::vector<float> baseB(count);
    for (size_t i = 0; i < count; ++i) {
        baseA[i] = dist(rng);
        baseB[i] = dist(rng);
    }

    // Untimed warm-up on a 1x1 matrix: the first kernel launch in a process
    // pays one-time costs (e.g. loading the GPU code), which would otherwise
    // be charged to whichever type is timed first.
    {
        int* w = nullptr;
        CUDA_CHECK(cudaMallocManaged(&w, 3 * sizeof(int)));
        w[0] = w[1] = 1;
        matmul_1(w, w + 1, w + 2, 1, 1);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaFree(w));
    }

    run<int>(matmul_1, baseA, baseB, n, block_dim);
    run<float>(matmul_2, baseA, baseB, n, block_dim);
    run<double>(matmul_3, baseA, baseB, n, block_dim);
    return 0;
}
