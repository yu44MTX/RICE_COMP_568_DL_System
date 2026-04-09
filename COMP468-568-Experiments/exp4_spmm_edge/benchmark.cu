// benchmark.cu — SDDMM + SpMM: Baseline vs Optimized performance comparison
#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <cstdlib>
#include <cmath>
#include <cassert>
#include <iomanip>

using float_t = float;

// ======================== Baseline Kernels ========================

__global__ void sddmm_csr_baseline_kernel(
    int nnz, int D,
    const int* __restrict__ d_row_indices,
    const int* __restrict__ d_col_idx,
    const float_t* __restrict__ d_E,
    float_t* __restrict__ d_vals)
{
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= nnz) return;
    int i = d_row_indices[p];
    int j = d_col_idx[p];
    float_t dot = 0.0f;
    const float_t* E_i = d_E + static_cast<size_t>(i) * D;
    const float_t* E_j = d_E + static_cast<size_t>(j) * D;
    for (int d = 0; d < D; ++d)
        dot += E_i[d] * E_j[d];
    d_vals[p] = dot;
}

__global__ void spmm_csr_row_kernel(
    int M, int N,
    const int* __restrict__ d_row_ptr,
    const int* __restrict__ d_col_idx,
    const float_t* __restrict__ d_vals,
    const float_t* __restrict__ d_B,
    float_t* __restrict__ d_C)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;
    float_t* C_row = d_C + static_cast<size_t>(row) * N;
    for (int j = 0; j < N; ++j) C_row[j] = 0.0f;
    int start = d_row_ptr[row];
    int end = d_row_ptr[row + 1];
    for (int p = start; p < end; ++p) {
        int col = d_col_idx[p];
        float_t val = d_vals[p];
        const float_t* B_row = d_B + static_cast<size_t>(col) * N;
        for (int j = 0; j < N; ++j)
            C_row[j] += val * B_row[j];
    }
}

// ======================== Optimized Kernels ========================

__global__ void sddmm_csr_warp_kernel(
    int M, int D,
    const int* __restrict__ d_row_ptr,
    const int* __restrict__ d_col_idx,
    const float_t* __restrict__ d_E,
    float_t* __restrict__ d_vals)
{
    int global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = global_tid / 32;
    int lane = threadIdx.x % 32;
    if (warp >= M) return;
    int row = warp;
    int start = d_row_ptr[row];
    int end = d_row_ptr[row + 1];
    const float_t* E_row = d_E + static_cast<size_t>(row) * D;
    for (int p = start + lane; p < end; p += 32) {
        int col = d_col_idx[p];
        const float_t* E_col = d_E + static_cast<size_t>(col) * D;
        float_t dot = 0.0f;
        for (int d = 0; d < D; ++d)
            dot += E_row[d] * E_col[d];
        d_vals[p] = dot;
    }
}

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
    int start = d_row_ptr[row];
    int end = d_row_ptr[row + 1];
    for (int j = lane; j < N; j += 32) {
        float_t acc = 0.0f;
        for (int p = start; p < end; ++p) {
            int col = d_col_idx[p];
            acc += d_vals[p] * d_B[static_cast<size_t>(col) * N + j];
        }
        d_C[static_cast<size_t>(row) * N + j] = acc;
    }
}

// ======================== CPU Reference ========================

void sddmm_cpu(int M, int D,
               const std::vector<int>& row_ptr,
               const std::vector<int>& col_idx,
               const std::vector<float>& E,
               std::vector<float>& vals_out)
{
    int nnz = row_ptr[M];
    vals_out.resize(nnz);
    for (int i = 0; i < M; i++)
        for (int p = row_ptr[i]; p < row_ptr[i+1]; ++p) {
            int j = col_idx[p];
            float dot = 0.0f;
            for (int d = 0; d < D; d++)
                dot += E[(size_t)i * D + d] * E[(size_t)j * D + d];
            vals_out[p] = dot;
        }
}

void spmm_cpu(int M, int N,
              const std::vector<int>& row_ptr,
              const std::vector<int>& col_idx,
              const std::vector<float>& vals,
              const std::vector<float>& B,
              std::vector<float>& C)
{
    C.assign((size_t)M * N, 0.0f);
    for (int i = 0; i < M; i++)
        for (int p = row_ptr[i]; p < row_ptr[i+1]; ++p) {
            int k = col_idx[p];
            float v = vals[p];
            for (int j = 0; j < N; j++)
                C[(size_t)i * N + j] += v * B[(size_t)k * N + j];
        }
}

float max_abs_err(const std::vector<float>& A, const std::vector<float>& B) {
    assert(A.size() == B.size());
    float mx = 0;
    for (size_t i = 0; i < A.size(); ++i) {
        float d = std::abs(A[i] - B[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

// ======================== Random CSR Generation ========================

void generate_random_csr(int M, float density, unsigned seed,
                         std::vector<int>& row_ptr,
                         std::vector<int>& col_idx,
                         std::vector<float>& vals)
{
    srand(seed);
    row_ptr.resize(M + 1);
    col_idx.clear();
    vals.clear();
    row_ptr[0] = 0;
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < M; j++) {
            float r = (float)rand() / RAND_MAX;
            if (r < density) {
                col_idx.push_back(j);
                vals.push_back(1.0f);
            }
        }
        row_ptr[i + 1] = (int)col_idx.size();
    }
}

// ======================== Benchmark Driver ========================

struct BenchResult {
    int M, D;
    float density;
    int nnz;
    // SDDMM
    float sddmm_base_ms, sddmm_opt_ms;
    float sddmm_base_gflops, sddmm_opt_gflops;
    float sddmm_err_base, sddmm_err_opt;
    // SpMM
    float spmm_base_ms, spmm_opt_ms;
    float spmm_base_gflops, spmm_opt_gflops;
    float spmm_err_base, spmm_err_opt;
};

void run_benchmark(int M, int D, float density, BenchResult& res) {
    const int WARMUP = 10;
    const int REPEAT = 100;

    res.M = M; res.D = D; res.density = density;

    // Generate random CSR
    std::vector<int> row_ptr, col_idx;
    std::vector<float> vals;
    generate_random_csr(M, density, 42, row_ptr, col_idx, vals);
    int nnz = row_ptr.back();
    res.nnz = nnz;

    if (nnz == 0) {
        std::cerr << "Warning: nnz=0 for M=" << M << " density=" << density << "\n";
        return;
    }

    // Generate random embedding
    std::vector<float> E((size_t)M * D);
    srand(42);
    for (size_t i = 0; i < E.size(); i++) E[i] = (float)rand() / RAND_MAX;

    // Build row_indices for baseline SDDMM
    std::vector<int> row_indices(nnz);
    for (int i = 0; i < M; i++)
        for (int p = row_ptr[i]; p < row_ptr[i+1]; p++)
            row_indices[p] = i;

    // CPU reference
    std::vector<float> vals_ref;
    sddmm_cpu(M, D, row_ptr, col_idx, E, vals_ref);
    std::vector<float> C_ref;
    spmm_cpu(M, D, row_ptr, col_idx, vals_ref, E, C_ref);

    // GPU allocations
    int *d_row_ptr, *d_col_idx, *d_row_indices;
    float *d_vals, *d_vals2, *d_E, *d_C;
    cudaMalloc(&d_row_ptr, (M+1) * sizeof(int));
    cudaMalloc(&d_col_idx, nnz * sizeof(int));
    cudaMalloc(&d_row_indices, nnz * sizeof(int));
    cudaMalloc(&d_vals, nnz * sizeof(float));
    cudaMalloc(&d_vals2, nnz * sizeof(float));
    cudaMalloc(&d_E, (size_t)M * D * sizeof(float));
    cudaMalloc(&d_C, (size_t)M * D * sizeof(float));

    cudaMemcpy(d_row_ptr, row_ptr.data(), (M+1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_col_idx, col_idx.data(), nnz * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_row_indices, row_indices.data(), nnz * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_E, E.data(), (size_t)M * D * sizeof(float), cudaMemcpyHostToDevice);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    int block = 256;
    double flops_sddmm = 2.0 * nnz * D;
    double flops_spmm  = 2.0 * nnz * D;

    // ---- SDDMM Baseline ----
    {
        int grid = (nnz + block - 1) / block;
        for (int i = 0; i < WARMUP; i++)
            sddmm_csr_baseline_kernel<<<grid, block>>>(nnz, D, d_row_indices, d_col_idx, d_E, d_vals);
        cudaDeviceSynchronize();

        cudaEventRecord(start);
        for (int i = 0; i < REPEAT; i++)
            sddmm_csr_baseline_kernel<<<grid, block>>>(nnz, D, d_row_indices, d_col_idx, d_E, d_vals);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        float ms = 0;
        cudaEventElapsedTime(&ms, start, stop);
        res.sddmm_base_ms = ms / REPEAT;
        res.sddmm_base_gflops = flops_sddmm / (res.sddmm_base_ms * 1e6);
    }

    // Validate SDDMM baseline
    {
        std::vector<float> vals_gpu(nnz);
        cudaMemcpy(vals_gpu.data(), d_vals, nnz * sizeof(float), cudaMemcpyDeviceToHost);
        res.sddmm_err_base = max_abs_err(vals_ref, vals_gpu);
    }

    // ---- SDDMM Optimized ----
    {
        long long total = (long long)M * 32;
        int grid = (total + block - 1) / block;
        for (int i = 0; i < WARMUP; i++)
            sddmm_csr_warp_kernel<<<grid, block>>>(M, D, d_row_ptr, d_col_idx, d_E, d_vals2);
        cudaDeviceSynchronize();

        cudaEventRecord(start);
        for (int i = 0; i < REPEAT; i++)
            sddmm_csr_warp_kernel<<<grid, block>>>(M, D, d_row_ptr, d_col_idx, d_E, d_vals2);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        float ms = 0;
        cudaEventElapsedTime(&ms, start, stop);
        res.sddmm_opt_ms = ms / REPEAT;
        res.sddmm_opt_gflops = flops_sddmm / (res.sddmm_opt_ms * 1e6);
    }

    // Validate SDDMM optimized
    {
        std::vector<float> vals_gpu(nnz);
        cudaMemcpy(vals_gpu.data(), d_vals2, nnz * sizeof(float), cudaMemcpyDeviceToHost);
        res.sddmm_err_opt = max_abs_err(vals_ref, vals_gpu);
    }

    // ---- SpMM Baseline (uses baseline SDDMM vals) ----
    {
        int grid = (M + block - 1) / block;
        for (int i = 0; i < WARMUP; i++)
            spmm_csr_row_kernel<<<grid, block>>>(M, D, d_row_ptr, d_col_idx, d_vals, d_E, d_C);
        cudaDeviceSynchronize();

        cudaEventRecord(start);
        for (int i = 0; i < REPEAT; i++)
            spmm_csr_row_kernel<<<grid, block>>>(M, D, d_row_ptr, d_col_idx, d_vals, d_E, d_C);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        float ms = 0;
        cudaEventElapsedTime(&ms, start, stop);
        res.spmm_base_ms = ms / REPEAT;
        res.spmm_base_gflops = flops_spmm / (res.spmm_base_ms * 1e6);
    }

    // Validate SpMM baseline
    {
        std::vector<float> C_gpu((size_t)M * D);
        cudaMemcpy(C_gpu.data(), d_C, (size_t)M * D * sizeof(float), cudaMemcpyDeviceToHost);
        res.spmm_err_base = max_abs_err(C_ref, C_gpu);
    }

    // ---- SpMM Optimized (uses optimized SDDMM vals) ----
    {
        long long total = (long long)M * 32;
        int grid = (total + block - 1) / block;
        for (int i = 0; i < WARMUP; i++)
            spmm_csr_warp_kernel<<<grid, block>>>(M, D, d_row_ptr, d_col_idx, d_vals2, d_E, d_C);
        cudaDeviceSynchronize();

        cudaEventRecord(start);
        for (int i = 0; i < REPEAT; i++)
            spmm_csr_warp_kernel<<<grid, block>>>(M, D, d_row_ptr, d_col_idx, d_vals2, d_E, d_C);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        float ms = 0;
        cudaEventElapsedTime(&ms, start, stop);
        res.spmm_opt_ms = ms / REPEAT;
        res.spmm_opt_gflops = flops_spmm / (res.spmm_opt_ms * 1e6);
    }

    // Validate SpMM optimized
    {
        std::vector<float> C_gpu((size_t)M * D);
        cudaMemcpy(C_gpu.data(), d_C, (size_t)M * D * sizeof(float), cudaMemcpyDeviceToHost);
        res.spmm_err_opt = max_abs_err(C_ref, C_gpu);
    }

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_row_ptr);
    cudaFree(d_col_idx);
    cudaFree(d_row_indices);
    cudaFree(d_vals);
    cudaFree(d_vals2);
    cudaFree(d_E);
    cudaFree(d_C);
}

int main() {
    const int D = 64;

    struct Config { int M; float density; };
    std::vector<Config> configs = {
        {256,  0.005},
        {256,  0.01},
        {256,  0.02},
        {512,  0.005},
        {512,  0.01},
        {512,  0.02},
        {1024, 0.005},
        {1024, 0.01},
        {1024, 0.02},
        {2048, 0.005},
        {2048, 0.01},
        {2048, 0.02},
    };

    std::vector<BenchResult> results;

    std::cout << std::fixed << std::setprecision(4);

    // Header
    std::cout << "\n===== SDDMM Results =====\n";
    std::cout << std::setw(6)  << "M"
              << std::setw(10) << "density"
              << std::setw(10) << "nnz"
              << std::setw(14) << "base_ms"
              << std::setw(14) << "opt_ms"
              << std::setw(14) << "base_GF/s"
              << std::setw(14) << "opt_GF/s"
              << std::setw(10) << "speedup"
              << std::setw(12) << "err_base"
              << std::setw(12) << "err_opt"
              << "\n";

    for (auto& cfg : configs) {
        BenchResult res;
        run_benchmark(cfg.M, D, cfg.density, res);
        results.push_back(res);

        std::cout << std::setw(6)  << res.M
                  << std::setw(10) << res.density
                  << std::setw(10) << res.nnz
                  << std::setw(14) << res.sddmm_base_ms
                  << std::setw(14) << res.sddmm_opt_ms
                  << std::setw(14) << res.sddmm_base_gflops
                  << std::setw(14) << res.sddmm_opt_gflops
                  << std::setw(10) << std::setprecision(2) << (res.sddmm_base_ms / res.sddmm_opt_ms) << "x"
                  << std::setprecision(2) << std::scientific
                  << std::setw(12) << res.sddmm_err_base
                  << std::setw(12) << res.sddmm_err_opt
                  << std::fixed << std::setprecision(4)
                  << "\n";
    }

    std::cout << "\n===== SpMM Results =====\n";
    std::cout << std::setw(6)  << "M"
              << std::setw(10) << "density"
              << std::setw(10) << "nnz"
              << std::setw(14) << "base_ms"
              << std::setw(14) << "opt_ms"
              << std::setw(14) << "base_GF/s"
              << std::setw(14) << "opt_GF/s"
              << std::setw(10) << "speedup"
              << std::setw(12) << "err_base"
              << std::setw(12) << "err_opt"
              << "\n";

    for (auto& res : results) {
        std::cout << std::setw(6)  << res.M
                  << std::setw(10) << res.density
                  << std::setw(10) << res.nnz
                  << std::setw(14) << res.spmm_base_ms
                  << std::setw(14) << res.spmm_opt_ms
                  << std::setw(14) << res.spmm_base_gflops
                  << std::setw(14) << res.spmm_opt_gflops
                  << std::setw(10) << std::setprecision(2) << (res.spmm_base_ms / res.spmm_opt_ms) << "x"
                  << std::setprecision(2) << std::scientific
                  << std::setw(12) << res.spmm_err_base
                  << std::setw(12) << res.spmm_err_opt
                  << std::fixed << std::setprecision(4)
                  << "\n";
    }

    std::cout << "\nDone.\n";
    return 0;
}
