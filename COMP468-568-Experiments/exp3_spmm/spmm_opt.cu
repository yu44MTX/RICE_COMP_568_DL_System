
// spmm_opt.cu — STUDENT OPTIMIZATION SKELETON

#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <cstdlib>
#include <cassert>
using float_t = float;

#define CUDA_CHECK(call)                                                     \
    do {                                                                     \
        cudaError_t _err = (call);                                           \
        if (_err != cudaSuccess) {                                           \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__     \
                      << ": " << cudaGetErrorString(_err) << "\n";           \
            return 1;                                                        \
        }                                                                    \
    } while (0)

extern void generate_random_csr(int M, int K, double density,
                                std::vector<int>& row_ptr,
                                std::vector<int>& col_idx,
                                std::vector<float>& vals,
                                unsigned seed);

extern void spmm_cpu(int M, int K, int N,
                     const std::vector<int>& row_ptr,
                     const std::vector<int>& col_idx,
                     const std::vector<float>& vals,
                     const std::vector<float>& B,
                     std::vector<float>& C);

extern float max_abs_err(const std::vector<float>& A, const std::vector<float>& B);

/*
=================================================================
 OPTIMIZED KERNEL (SKELETON)
 Warp processes ONE ROW, each thread handles j = lane, lane+32, ...
 STUDENT TODO:
    - Fetch row range
    - Loop over nonzeros
    - Load B[k,j] and accumulate
=================================================================
*/
__global__ void spmm_csr_warp_kernel(
    int M, int N,
    const int* __restrict__ d_row_ptr,
    const int* __restrict__ d_col_idx,
    const float_t* __restrict__ d_vals,
    const float_t* __restrict__ d_B,
    float_t* __restrict__ d_C)
{
    int global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = global_tid / 32;
    int lane = threadIdx.x % 32;

    if (warp >= M) return;
    int row = warp;

    // TODO (student): get start = d_row_ptr[row], end = d_row_ptr[row+1]
    int start = d_row_ptr[row];
    int end = d_row_ptr[row + 1];

    // Loop over columns j assigned to this lane
    for (int j = lane; j < N; j += 32) {

        float_t sum = 0.0f;

        // TODO (student): loop over nonzeros in this row
        for (int p = start; p < end; ++p) {
            int k = d_col_idx[p];
            float_t v = d_vals[p];
            sum += v * d_B[(size_t)k * N + j];
        }


        // TODO (student): write result to d_C
        d_C[(size_t)row * N + j] = sum;
    }
}

/*
===========================================================
 MAIN DRIVER  (placeholder)
===========================================================
*/
int main() {
    std::cout << "This file contains student TODOs. Compile with spmm_ref.cpp to link reference functions if needed." << std::endl;
    int M = 512, K = 512, N = 64;
    double density = 0.01;
    unsigned seed = 1234;

    std::vector<int> row_ptr, col_idx;
    std::vector<float> vals;
    generate_random_csr(M, K, density, row_ptr, col_idx, vals, seed);
    int nnz = row_ptr.back();
    std::cout << "Optimized SpMM: M=" << M << " K=" << K << " N=" << N << " nnz=" << nnz << "\n";

    std::vector<float> B((size_t)K * N);
    for (size_t i = 0; i < B.size(); i++) B[i] = float(rand()) / RAND_MAX;

    std::vector<float> C_ref;
    spmm_cpu(M, K, N, row_ptr, col_idx, vals, B, C_ref);

    int *d_row_ptr, *d_col_idx;
    float *d_vals, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_row_ptr, (M + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_col_idx, nnz * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_vals, nnz * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_B, (size_t)K * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C, (size_t)M * N * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_row_ptr, row_ptr.data(), (M + 1) * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_col_idx, col_idx.data(), nnz * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vals, vals.data(), nnz * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, B.data(), (size_t)K * N * sizeof(float), cudaMemcpyHostToDevice));

    int block = 256;
    assert(block % 32 == 0);
    long long total_threads_needed = (long long)M * 32;
    int grid = (int)((total_threads_needed + block - 1) / block);
    std::cout << "Launching Kernel with Grid=" << grid << ", Block=" << block << "\n";
    constexpr int warmup_iters = 10;
    constexpr int repeat_iters = 100;

    for (int i = 0; i < warmup_iters; ++i) {
        spmm_csr_warp_kernel<<<grid, block>>>(
            M, N, d_row_ptr, d_col_idx, d_vals, d_B, d_C);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t ev_start, ev_end;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_end));
    CUDA_CHECK(cudaEventRecord(ev_start));
    for (int i = 0; i < repeat_iters; ++i) {
        spmm_csr_warp_kernel<<<grid, block>>>(
            M, N, d_row_ptr, d_col_idx, d_vals, d_B, d_C);
    }
    CUDA_CHECK(cudaEventRecord(ev_end));
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventSynchronize(ev_end));

    float total_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&total_ms, ev_start, ev_end));
    float kernel_ms = total_ms / repeat_iters;
    std::cout << "Kernel time ms = " << kernel_ms
              << " (warmup=" << warmup_iters
              << ", repeat=" << repeat_iters << ")\n";
    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_end));

    std::vector<float> C((size_t)M * N);
    CUDA_CHECK(cudaMemcpy(C.data(), d_C, (size_t)M * N * sizeof(float), cudaMemcpyDeviceToHost));
    float err = max_abs_err(C_ref, C);
    std::cout << "Max error = " << err << "\n";

    CUDA_CHECK(cudaFree(d_row_ptr));
    CUDA_CHECK(cudaFree(d_col_idx));
    CUDA_CHECK(cudaFree(d_vals));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));

    return 0;
}
