#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <chrono>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "gemm_kernel_baseline.cuh"

struct Options {
    int m = 1024;
    int n = 1024;
    int k = 1024;
    std::string impl = "baseline";
    bool verify = true;
};

Options parse_args(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        if ((strcmp(argv[i], "--m") == 0 || strcmp(argv[i], "-m") == 0) && i + 1 < argc) {
            opt.m = std::stoi(argv[++i]);
        } else if ((strcmp(argv[i], "--n") == 0 || strcmp(argv[i], "-n") == 0) && i + 1 < argc) {
            opt.n = std::stoi(argv[++i]);
        } else if ((strcmp(argv[i], "--k") == 0 || strcmp(argv[i], "-k") == 0) && i + 1 < argc) {
            opt.k = std::stoi(argv[++i]);
        } else if (strcmp(argv[i], "--impl") == 0 && i + 1 < argc) {
            opt.impl = argv[++i];
        } else if (strcmp(argv[i], "--no-verify") == 0) {
            opt.verify = false;
        } else if (strcmp(argv[i], "--help") == 0) {
            std::cout << "Usage: ./dgemm [--m int] [--n int] [--k int] [--impl baseline|naive|tiled|cublas] [--no-verify]\n";
            std::exit(EXIT_SUCCESS);
        } else {
            throw std::invalid_argument(std::string("Unknown argument: ") + argv[i]);
        }
    }
    return opt;
}

void check_cuda(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + " : " + cudaGetErrorString(err));
    }
}

void check_cublas(cublasStatus_t status, const char* msg) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(msg) + " : cuBLAS error");
    }
}

double gflops(int m, int n, int k, double millis) {
    double flops = 2.0 * static_cast<double>(m) * n * k;
    return flops / (millis * 1e6);
}

int main(int argc, char** argv) {
    Options opt = parse_args(argc, argv);
    const int m = opt.m, n = opt.n, k = opt.k;
    const size_t bytes_a = static_cast<size_t>(m) * k * sizeof(float);
    const size_t bytes_b = static_cast<size_t>(k) * n * sizeof(float);
    const size_t bytes_c = static_cast<size_t>(m) * n * sizeof(float);

    std::vector<float> h_a(m * k), h_b(k * n), h_c(m * n, 0.0f), h_ref(m * n, 0.0f);

    // ===== TODO(student): initialize h_a, h_b with reproducible random data =====
    {
        auto lcg = [](uint32_t& s) -> uint32_t {
            s = s * 1664525u + 1013904223u;
            return s;
        };
        uint32_t sa = 123456789u;
        uint32_t sb = 987654321u;

        for (int i = 0; i < m * k; ++i) {
            uint32_t x = lcg(sa);
            float v = (static_cast<int>(x & 0xFFFF) / 65535.0f) - 0.5f;  // [-0.5, 0.5]
            h_a[i] = v * 0.01f;
        }
        for (int i = 0; i < k * n; ++i) {
            uint32_t x = lcg(sb);
            float v = (static_cast<int>(x & 0xFFFF) / 65535.0f) - 0.5f;
            h_b[i] = v * 0.01f;
        }
    }

    float *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
    // ===== TODO(student): allocate device buffers and copy host data over =====
    check_cuda(cudaMalloc(&d_a, bytes_a), "cudaMalloc d_a");
    check_cuda(cudaMalloc(&d_b, bytes_b), "cudaMalloc d_b");
    check_cuda(cudaMalloc(&d_c, bytes_c), "cudaMalloc d_c");
    check_cuda(cudaMemcpy(d_a, h_a.data(), bytes_a, cudaMemcpyHostToDevice), "H2D A");
    check_cuda(cudaMemcpy(d_b, h_b.data(), bytes_b, cudaMemcpyHostToDevice), "H2D B");
    check_cuda(cudaMemset(d_c, 0, bytes_c), "memset C");

    cudaEvent_t start, stop;
    check_cuda(cudaEventCreate(&start), "create start");
    check_cuda(cudaEventCreate(&stop), "create stop");

    float elapsed_ms = 0.0f;
    if (opt.impl == "baseline" || opt.impl == "naive" || opt.impl == "tiled") {
        // ===== TODO(student): choose right kernel launch helper and record elapsed_ms =====
        cudaStream_t stream;
        check_cuda(cudaStreamCreate(&stream), "create stream");

        auto run_once = [&]() {
            if (opt.impl == "tiled") {
                launch_tiled_gemm(d_a, d_b, d_c, m, n, k, stream);
            } else {
                // Treat baseline as naive for now
                launch_naive_gemm(d_a, d_b, d_c, m, n, k, stream);
            }
        };

        // Warmup
        run_once();
        check_cuda(cudaGetLastError(), "kernel launch warmup");
        check_cuda(cudaStreamSynchronize(stream), "sync warmup");

        // Timed loop
        const int iters = 100;
        check_cuda(cudaEventRecord(start, stream), "record start");
        for (int i = 0; i < iters; ++i) {
            run_once();
        }
        check_cuda(cudaGetLastError(), "kernel launch");
        check_cuda(cudaEventRecord(stop, stream), "record stop");
        check_cuda(cudaEventSynchronize(stop), "sync stop");
        check_cuda(cudaEventElapsedTime(&elapsed_ms, start, stop), "elapsed");
        elapsed_ms /= static_cast<float>(iters);

        // Run once to produce final output for correctness check
        run_once();
        check_cuda(cudaGetLastError(), "kernel launch final");
        check_cuda(cudaStreamSynchronize(stream), "sync final");

        check_cuda(cudaStreamDestroy(stream), "destroy stream");
    } else if (opt.impl == "cublas") {
        // ===== cublas branch: warmup + repeat + avg, same-stream timing =====
        cublasHandle_t handle;
        check_cublas(cublasCreate(&handle), "cublasCreate");
        // Disable TF32 tensor cores to compare pure FP32 performance fairly
        check_cublas(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH), "cublasSetMathMode FP32");

        cudaStream_t stream;
        check_cuda(cudaStreamCreate(&stream), "create stream (cublas)");
        check_cublas(cublasSetStream(handle, stream), "cublasSetStream");

        const float alpha = 1.0f;
        const float beta = 0.0f;

        auto gemm_once = [&]() {
            check_cublas(
                cublasSgemm(handle,
                            CUBLAS_OP_N,
                            CUBLAS_OP_N,
                            n, m, k,
                            &alpha,
                            d_b, n,
                            d_a, k,
                            &beta,
                            d_c, n),
                "cublasSgemm");
        };

        // Warmup
        gemm_once();
        check_cuda(cudaStreamSynchronize(stream), "sync cublas warmup");

        // Timed loop
        const int iters = 100;
        check_cuda(cudaEventRecord(start, stream), "record start (cublas)");
        for (int i = 0; i < iters; ++i) {
            gemm_once();
        }
        check_cuda(cudaEventRecord(stop, stream), "record stop (cublas)");
        check_cuda(cudaEventSynchronize(stop), "sync stop (cublas)");
        check_cuda(cudaEventElapsedTime(&elapsed_ms, start, stop), "elapsed (cublas)");
        elapsed_ms /= static_cast<float>(iters);

        // Run once more to generate final output for correctness check
        gemm_once();
        check_cuda(cudaStreamSynchronize(stream), "sync cublas final");

        check_cuda(cudaStreamDestroy(stream), "destroy stream (cublas)");
        check_cublas(cublasDestroy(handle), "cublasDestroy");
    } else {
        throw std::invalid_argument("Unknown implementation: " + opt.impl);
    }

    // ===== TODO(student): copy d_c back into h_c =====
    check_cuda(cudaMemcpy(h_c.data(), d_c, bytes_c, cudaMemcpyDeviceToHost), "D2H C");

    if (opt.verify) {
        // ===== TODO(student): run cuBLAS reference into h_ref and compute max error =====
        cublasHandle_t handle;
        check_cublas(cublasCreate(&handle), "cublasCreate verify");
        // Disable TF32 tensor cores in verification for consistent FP32 reference
        check_cublas(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH), "cublasSetMathMode FP32 verify");

        const float alpha = 1.0f;
        const float beta = 0.0f;

        float* d_ref = nullptr;
        check_cuda(cudaMalloc(&d_ref, bytes_c), "cudaMalloc d_ref");
        check_cuda(cudaMemset(d_ref, 0, bytes_c), "memset d_ref");

        check_cublas(
            cublasSgemm(handle,
                        CUBLAS_OP_N,
                        CUBLAS_OP_N,
                        n, m, k,
                        &alpha,
                        d_b, n,
                        d_a, k,
                        &beta,
                        d_ref, n),
            "cublasSgemm verify");

        check_cuda(cudaMemcpy(h_ref.data(), d_ref, bytes_c, cudaMemcpyDeviceToHost), "D2H ref");

        double max_err = 0.0;
        for (size_t i = 0; i < h_ref.size(); ++i) {
            double diff = static_cast<double>(h_ref[i]) - static_cast<double>(h_c[i]);
            if (diff < 0.0) diff = -diff;
            if (diff > max_err) max_err = diff;
        }
        std::cout << std::fixed << std::setprecision(6) << "MaxError=" << max_err << std::endl;

        check_cuda(cudaFree(d_ref), "free d_ref");
        check_cublas(cublasDestroy(handle), "cublasDestroy verify");
    }

    if (elapsed_ms > 0.0f) {
        std::cout << std::fixed << std::setprecision(2);
        std::cout << "Impl=" << opt.impl << " M=" << m << " N=" << n << " K=" << k
                  << " Time(ms)=" << elapsed_ms << " GFLOP/s=" << gflops(m, n, k, elapsed_ms)
                  << std::endl;
    }

    // ===== TODO(student): free device memory and destroy CUDA events =====
    check_cuda(cudaEventDestroy(start), "destroy start");
    check_cuda(cudaEventDestroy(stop), "destroy stop");
    check_cuda(cudaFree(d_a), "free d_a");
    check_cuda(cudaFree(d_b), "free d_b");
    check_cuda(cudaFree(d_c), "free d_c");

    return 0;
}
