#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cusparse.h>

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "gcn_layers.cuh"

struct Options {
    std::string graph_prefix = "data/cora";  // expects graph_prefix.csr, graph_prefix.feat, graph_prefix.label
    int hidden_dim = 128;
    int layers = 2;
    std::string impl = "baseline";  // baseline | fused
    bool verify = true;
    std::string dump_path = "";
};

Options parse_args(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        if ((strcmp(argv[i], "--graph") == 0 || strcmp(argv[i], "-g") == 0) && i + 1 < argc) {
            opt.graph_prefix = argv[++i];
        } else if (strcmp(argv[i], "--hidden") == 0 && i + 1 < argc) {
            opt.hidden_dim = std::stoi(argv[++i]);
        } else if (strcmp(argv[i], "--layers") == 0 && i + 1 < argc) {
            opt.layers = std::stoi(argv[++i]);
        } else if (strcmp(argv[i], "--impl") == 0 && i + 1 < argc) {
            opt.impl = argv[++i];
        } else if (strcmp(argv[i], "--dump") == 0 && i + 1 < argc) {
            opt.dump_path = argv[++i];
        } else if (strcmp(argv[i], "--no-verify") == 0) {
            opt.verify = false;
        } else if (strcmp(argv[i], "--help") == 0) {
            std::cout << "Usage: ./dgcn --graph data/cora --hidden 128 --layers 2 --impl baseline \\\n  [--dump outputs.bin] [--no-verify]\n";
            std::exit(EXIT_SUCCESS);
        } else {
            throw std::invalid_argument(std::string("Unknown argument: ") + argv[i]);
        }
    }
    if (opt.hidden_dim <= 0 || opt.layers < 1) {
        throw std::invalid_argument("hidden and layers must be positive");
    }
    return opt;
}

static void seed_weights(std::vector<float>& vec, float scale) {
    for (size_t i = 0; i < vec.size(); ++i) {
        vec[i] = scale * std::sin(0.017f * static_cast<float>(i));
    }
}

int main(int argc, char** argv) {
    Options opt = parse_args(argc, argv);

    GraphData graph;
    /* TODO(student): load CSR graph + features + labels from opt.graph_prefix using helpers. */
    build_graph_from_files(opt.graph_prefix, graph);
    std::cout << "Graph: " << graph.num_nodes << " nodes, " << graph.nnz << " edges, "
              << graph.feature_dim << " features, " << graph.num_classes << " classes" << std::endl;

    cusparseHandle_t cusparse;
    check_cusparse(cusparseCreate(&cusparse), "cusparseCreate");
    cublasHandle_t cublas;
    check_cublas(cublasCreate(&cublas), "cublasCreate");

    cudaEvent_t start, stop;
    check_cuda(cudaEventCreate(&start), "create start event");
    check_cuda(cudaEventCreate(&stop), "create stop event");

    DeviceGCNWorkspace workspace;
    /* TODO(student): allocate device buffers for features, normalized adjacency, intermediate activations, weights. */
    allocate_device_graph(graph, workspace);

    int N = graph.num_nodes;
    int F = graph.feature_dim;
    int H = opt.hidden_dim;
    int C = graph.num_classes;

    // Determine weight sizes for a 2-layer GCN: W0(F x H) and W1(H x C)
    // For more layers, we'd need intermediate weight matrices
    int w0_size = F * H;
    int w1_size = H * C;
    int total_weight_size = w0_size + w1_size;

    std::vector<float> h_weights(total_weight_size);
    seed_weights(h_weights, 0.05f);

    // Allocate device weights
    check_cuda(cudaMalloc(&workspace.d_weights, total_weight_size * sizeof(float)), "malloc weights");
    check_cuda(cudaMemcpy(workspace.d_weights, h_weights.data(),
                           total_weight_size * sizeof(float), cudaMemcpyHostToDevice), "copy weights");

    // Dump weights for DGL comparison
    {
        std::ofstream wofs("weights.bin", std::ios::binary);
        if (wofs) {
            wofs.write(reinterpret_cast<const char*>(h_weights.data()),
                       total_weight_size * sizeof(float));
            wofs.close();
        }
    }

    // Allocate intermediate and output buffers
    // After GEMM layer 0: N x H
    // After SpMM layer 0: N x H
    // After GEMM layer 1: N x C
    // After SpMM layer 1: N x C (logits)
    float* d_gemm_out0 = nullptr;
    float* d_spmm_out0 = nullptr;
    float* d_gemm_out1 = nullptr;

    check_cuda(cudaMalloc(&d_gemm_out0, N * H * sizeof(float)), "malloc gemm_out0");
    check_cuda(cudaMalloc(&d_spmm_out0, N * H * sizeof(float)), "malloc spmm_out0");
    check_cuda(cudaMalloc(&d_gemm_out1, N * C * sizeof(float)), "malloc gemm_out1");
    check_cuda(cudaMalloc(&workspace.d_logits, N * C * sizeof(float)), "malloc logits");

    float elapsed_ms = 0.0f;
    if (opt.impl == "baseline") {
        check_cuda(cudaEventRecord(start), "record baseline start");
        /* TODO(student): run forward pass using cusparseSpMM + cublasSgemm per layer. */

        // Layer 0: Z0 = X * W0 (GEMM), then A0 = A_hat * Z0 (SpMM), then ReLU
        float* d_W0 = workspace.d_weights;
        float* d_W1 = workspace.d_weights + w0_size;

        // GEMM: (N x F) * (F x H) -> (N x H)
        run_dense_layer(cublas, N, F, H, workspace.d_features_in, d_W0, d_gemm_out0);

        // SpMM: A_hat(N x N) * gemm_out0(N x H) -> spmm_out0(N x H)
        run_sparse_dense_mm(cusparse, workspace, N, H, F, d_gemm_out0, d_spmm_out0);

        // ReLU
        apply_activation(d_spmm_out0, N * H, nullptr);

        // Layer 1: Z1 = H0 * W1 (GEMM), then A1 = A_hat * Z1 (SpMM)
        // GEMM: (N x H) * (H x C) -> (N x C)
        run_dense_layer(cublas, N, H, C, d_spmm_out0, d_W1, d_gemm_out1);

        // SpMM: A_hat(N x N) * gemm_out1(N x C) -> logits(N x C)
        run_sparse_dense_mm(cusparse, workspace, N, C, H, d_gemm_out1, workspace.d_logits);

        check_cuda(cudaEventRecord(stop), "record baseline stop");
        check_cuda(cudaEventSynchronize(stop), "sync baseline stop");
        check_cuda(cudaEventElapsedTime(&elapsed_ms, start, stop), "elapsed baseline");
    } else if (opt.impl == "fused") {
        /* Fused path: pre-allocate ALL cuSPARSE descriptors and workspace buffers ONCE
           before timing, then reuse them during the forward pass.
           Also fuses SpMM + ReLU into a single step (no separate kernel launch). */

        float* d_W0 = workspace.d_weights;
        float* d_W1 = workspace.d_weights + w0_size;

        // Pre-allocate descriptors and buffers BEFORE timing
        FusedSpMMDescriptors fused;
        setup_fused_descriptors(cusparse, workspace, fused,
                                N, H, C,
                                d_gemm_out0, d_spmm_out0,
                                d_gemm_out1, workspace.d_logits);

        check_cuda(cudaEventRecord(start), "record fused start");

        // Layer 0: GEMM + fused SpMM+ReLU (single step, no separate ReLU kernel launch)
        run_dense_layer(cublas, N, F, H, workspace.d_features_in, d_W0, d_gemm_out0);
        run_fused_spmm_relu(cusparse, workspace, fused, 0, d_spmm_out0, N * H, nullptr);

        // Layer 1: GEMM + SpMM (no activation on last layer)
        run_dense_layer(cublas, N, H, C, d_spmm_out0, d_W1, d_gemm_out1);
        run_fused_spmm(cusparse, workspace, fused, 1);

        check_cuda(cudaEventRecord(stop), "record fused stop");
        check_cuda(cudaEventSynchronize(stop), "sync fused stop");
        check_cuda(cudaEventElapsedTime(&elapsed_ms, start, stop), "elapsed fused");

        // Cleanup fused descriptors
        destroy_fused_descriptors(fused);
    } else {
        throw std::invalid_argument("Unknown --impl=" + opt.impl);
    }

    std::vector<float> h_logits(graph.num_nodes * graph.num_classes, 0.0f);
    /* TODO(student): copy device logits back into h_logits. */
    check_cuda(cudaMemcpy(h_logits.data(), workspace.d_logits,
                           N * C * sizeof(float), cudaMemcpyDeviceToHost), "copy logits");

    if (!opt.dump_path.empty()) {
        std::ofstream ofs(opt.dump_path, std::ios::binary);
        if (!ofs) {
            throw std::runtime_error("Failed to open dump path: " + opt.dump_path);
        }
        ofs.write(reinterpret_cast<const char*>(h_logits.data()),
                  static_cast<std::streamsize>(h_logits.size() * sizeof(float)));
        ofs.close();
    }

    // Always compute accuracy (host-side argmax)
    {
        int correct = 0;
        for (int i = 0; i < N; ++i) {
            int pred = 0;
            float max_val = h_logits[i * C];
            for (int j = 1; j < C; ++j) {
                if (h_logits[i * C + j] > max_val) {
                    max_val = h_logits[i * C + j];
                    pred = j;
                }
            }
            if (pred == graph.h_labels[i]) ++correct;
        }
        float acc = static_cast<float>(correct) / N;
        std::cout << "C++ accuracy=" << std::fixed << std::setprecision(4) << acc
                  << " (" << correct << "/" << N << ")" << std::endl;
    }

    if (elapsed_ms > 0.0f) {
        // Compute GFLOP/s: 2*N*F*H (GEMM layer0) + 2*nnz*H (SpMM layer0)
        //                 + 2*N*H*C (GEMM layer1) + 2*nnz*C (SpMM layer1)
        double gemm_flops = 2.0 * N * F * H + 2.0 * N * H * C;
        double spmm_flops = 2.0 * graph.nnz * H + 2.0 * graph.nnz * C;
        double total_flops = gemm_flops + spmm_flops;
        double gflops = total_flops / (elapsed_ms * 1e-3) / 1e9;

        // Compute SpMM effective bandwidth (GB/s)
        // Layer 0 SpMM: reads nnz*4 (values) + nnz*4 (col_indices) + (N+1)*4 (row_offsets) + N*H*4 (input); writes N*H*4 (output)
        // Layer 1 SpMM: reads nnz*4 (values) + nnz*4 (col_indices) + (N+1)*4 (row_offsets) + N*C*4 (input); writes N*C*4 (output)
        double spmm_bytes_layer0 = (double)graph.nnz * 4 + (double)graph.nnz * 4 + ((double)N + 1) * 4 + (double)N * H * 4 + (double)N * H * 4;
        double spmm_bytes_layer1 = (double)graph.nnz * 4 + (double)graph.nnz * 4 + ((double)N + 1) * 4 + (double)N * C * 4 + (double)N * C * 4;
        double total_spmm_bytes = spmm_bytes_layer0 + spmm_bytes_layer1;
        double spmm_bw_gbs = total_spmm_bytes / (elapsed_ms * 1e-3) / 1e9;

        std::cout << std::fixed << std::setprecision(2)
                  << "Impl=" << opt.impl
                  << " Graph=" << opt.graph_prefix
                  << " Hidden=" << opt.hidden_dim
                  << " Layers=" << opt.layers
                  << " Time(ms)=" << elapsed_ms
                  << " Edges/s=" << graph.nnz / (elapsed_ms * 1e-3)
                  << " GFLOP/s=" << gflops
                  << " SpMM_BW(GB/s)=" << spmm_bw_gbs
                  << std::endl;
    } else {
        std::cout << "Forward pass executed (timing TODO incomplete)." << std::endl;
    }

    /* TODO(student): free device buffers, destroy cuBLAS/cuSPARSE handles, destroy events. */
    cudaFree(d_gemm_out0);
    cudaFree(d_spmm_out0);
    cudaFree(d_gemm_out1);
    destroy_device_graph(workspace);
    cusparseDestroy(cusparse);
    cublasDestroy(cublas);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return 0;
}
