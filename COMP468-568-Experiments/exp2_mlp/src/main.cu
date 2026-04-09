#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "mlp_layers.cuh"

struct Options {
    std::vector<int> layers = {1024, 2048, 1024};  // includes input dim and final output dim
    int batch = 128;
    std::string activation = "relu";
    std::string impl = "baseline";  // baseline | activation_fused
    bool verify = true;
    int warmup = 10;
    int iters = 100;
};

std::vector<int> parse_layers_list(const std::string& csv) {
    std::vector<int> dims;
    size_t start = 0;
    while (start < csv.size()) {
        size_t comma = csv.find(',', start);
        const size_t len = (comma == std::string::npos) ? (csv.size() - start) : (comma - start);
        if (len > 0) {
            dims.push_back(std::stoi(csv.substr(start, len)));
        }
        if (comma == std::string::npos) {
            break;
        }
        start = comma + 1;
    }
    return dims;
}

Options parse_args(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--layers") == 0 && i + 1 < argc) {
            opt.layers = parse_layers_list(argv[++i]);
        } else if (strcmp(argv[i], "--batch") == 0 && i + 1 < argc) {
            opt.batch = std::stoi(argv[++i]);
        } else if (strcmp(argv[i], "--activation") == 0 && i + 1 < argc) {
            opt.activation = argv[++i];
        } else if (strcmp(argv[i], "--impl") == 0 && i + 1 < argc) {
            opt.impl = argv[++i];
        } else if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
            opt.warmup = std::stoi(argv[++i]);
        } else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            opt.iters = std::stoi(argv[++i]);
        } else if (strcmp(argv[i], "--no-verify") == 0) {
            opt.verify = false;
        } else if (strcmp(argv[i], "--help") == 0) {
            std::cout << "Usage: ./dmlp --layers 1024,2048,1024 --batch 128 --activation relu \\\n"
                      << "  --impl baseline|activation_fused [--warmup 10] [--iters 100] [--no-verify]\n";
            std::exit(EXIT_SUCCESS);
        } else {
            throw std::invalid_argument(std::string("Unknown argument: ") + argv[i]);
        }
    }
    if (opt.layers.size() < 2) {
        throw std::invalid_argument("--layers must contain at least two integers (input/output)");
    }
    if (opt.warmup < 0) {
        throw std::invalid_argument("--warmup must be >= 0");
    }
    if (opt.iters <= 0) {
        throw std::invalid_argument("--iters must be > 0");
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

void seed_tensor(std::vector<float>& data, float scale) {
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = scale * std::sin(0.11f * static_cast<float>(i));
    }
}

void mlp_cpu_reference(const std::vector<int>& layers,
                       int batch,
                       const std::vector<float>& weights,
                       const std::vector<float>& biases,
                       const std::vector<size_t>& weight_offsets,
                       const std::vector<size_t>& bias_offsets,
                       const std::vector<float>& input,
                       std::vector<float>& output,
                       const std::string& activation) {
    /* TODO(student): implement a simple CPU forward pass (GEMM + bias + activation per layer).
       Remember that weights are stored row-major with shape [out_dim, in_dim]. */
    const int num_layers = static_cast<int>(layers.size()) - 1;
    std::vector<float> workspace_a(batch * (*std::max_element(layers.begin(), layers.end())));
    std::vector<float> workspace_b(batch * (*std::max_element(layers.begin(), layers.end())));
    
    // Copy input to workspace_a
    std::copy(input.begin(), input.end(), workspace_a.begin());
    
    for (int layer = 0; layer < num_layers; ++layer) {
        const int in_dim = layers[layer];
        const int out_dim = layers[layer + 1];
        const float* w = &weights[weight_offsets[layer]];
        const float* b = &biases[bias_offsets[layer]];
        
        // GEMM: workspace_b = workspace_a * W^T + bias
        // W is [out_dim, in_dim] row-major
        for (int i = 0; i < batch; ++i) {
            for (int j = 0; j < out_dim; ++j) {
                float sum = 0.0f;
                for (int k = 0; k < in_dim; ++k) {
                    sum += workspace_a[i * in_dim + k] * w[j * in_dim + k];
                }
                workspace_b[i * out_dim + j] = sum + b[j];
            }
        }
        
        // Activation
        const size_t elements = static_cast<size_t>(batch) * out_dim;
        if (activation == "relu") {
            for (size_t i = 0; i < elements; ++i) {
                workspace_b[i] = std::max(0.0f, workspace_b[i]);
            }
        } else if (activation == "gelu") {
            for (size_t i = 0; i < elements; ++i) {
                float x = workspace_b[i];
                const float sqrt_2_pi = 0.7978845608f;
                workspace_b[i] = 0.5f * x * (1.0f + std::tanh(sqrt_2_pi * (x + 0.044715f * x * x * x)));
            }
        }
        
        std::swap(workspace_a, workspace_b);
    }
    
    // Copy final result to output
    const size_t output_size = static_cast<size_t>(batch) * layers.back();
    std::copy(workspace_a.begin(), workspace_a.begin() + output_size, output.begin());
    (void)layers;
    (void)batch;
    (void)weights;
    (void)biases;
    (void)weight_offsets;
    (void)bias_offsets;
    (void)input;
    (void)output;
    (void)activation;
}

int main(int argc, char** argv) {
    Options opt = parse_args(argc, argv);
    const int batch = opt.batch;
    const size_t input_elems = static_cast<size_t>(batch) * opt.layers.front();
    const size_t output_elems = static_cast<size_t>(batch) * opt.layers.back();
    const int num_layers = static_cast<int>(opt.layers.size()) - 1;

    std::vector<size_t> weight_offsets(num_layers, 0);
    std::vector<size_t> bias_offsets(num_layers, 0);
    size_t weight_cursor = 0;
    size_t bias_cursor = 0;
    for (int i = 0; i < num_layers; ++i) {
        const int in_dim = opt.layers[i];
        const int out_dim = opt.layers[i + 1];
        weight_offsets[i] = weight_cursor;
        bias_offsets[i] = bias_cursor;
        weight_cursor += static_cast<size_t>(out_dim) * in_dim;
        bias_cursor += static_cast<size_t>(out_dim);
    }

    std::vector<float> h_input(input_elems);
    std::vector<float> h_weights(weight_cursor);
    std::vector<float> h_biases(bias_cursor);
    std::vector<float> h_output(output_elems, 0.0f);
    std::vector<float> h_ref(output_elems, 0.0f);

    seed_tensor(h_input, 1.0f);
    seed_tensor(h_weights, 0.25f);
    seed_tensor(h_biases, 0.01f);

    float* d_input = nullptr;
    float* d_workspace_a = nullptr;
    float* d_workspace_b = nullptr;
    float* d_weights = nullptr;
    float* d_biases = nullptr;
    /* TODO(student): allocate device buffers (activations + weights + biases) and copy host data. */
    // Find max layer size for workspace allocation
    int max_dim = *std::max_element(opt.layers.begin(), opt.layers.end());
    size_t workspace_size = static_cast<size_t>(batch) * max_dim;
    
    check_cuda(cudaMalloc(&d_input, input_elems * sizeof(float)), "alloc d_input");
    check_cuda(cudaMalloc(&d_workspace_a, workspace_size * sizeof(float)), "alloc d_workspace_a");
    check_cuda(cudaMalloc(&d_workspace_b, workspace_size * sizeof(float)), "alloc d_workspace_b");
    check_cuda(cudaMalloc(&d_weights, weight_cursor * sizeof(float)), "alloc d_weights");
    check_cuda(cudaMalloc(&d_biases, bias_cursor * sizeof(float)), "alloc d_biases");
    
    check_cuda(cudaMemcpy(d_input, h_input.data(), input_elems * sizeof(float), cudaMemcpyHostToDevice), "copy input");
    check_cuda(cudaMemcpy(d_workspace_a, h_input.data(), input_elems * sizeof(float), cudaMemcpyHostToDevice), "copy workspace_a");
    check_cuda(cudaMemcpy(d_weights, h_weights.data(), weight_cursor * sizeof(float), cudaMemcpyHostToDevice), "copy weights");
    check_cuda(cudaMemcpy(d_biases, h_biases.data(), bias_cursor * sizeof(float), cudaMemcpyHostToDevice), "copy biases");
    (void)d_input;
    (void)d_workspace_a;
    (void)d_workspace_b;
    (void)d_weights;
    (void)d_biases;

    cudaEvent_t start, stop;
    check_cuda(cudaEventCreate(&start), "create start event");
    check_cuda(cudaEventCreate(&stop), "create stop event");
    cudaStream_t stream;
    check_cuda(cudaStreamCreate(&stream), "create stream");

    cublasHandle_t handle;
    check_cublas(cublasCreate(&handle), "cublasCreate");
    check_cublas(cublasSetStream(handle, stream), "cublasSetStream");
    check_cuda(cudaFree(0), "warmup CUDA context");

    bool use_fused = false;
    if (opt.impl == "baseline") {
        use_fused = false;
    } else if (opt.impl == "activation_fused") {
        use_fused = true;
    } else {
        throw std::invalid_argument("Unknown --impl " + opt.impl);
    }

    auto run_forward_once = [&](bool fused_impl) -> float* {
        check_cuda(cudaMemcpyAsync(d_workspace_a,
                                   d_input,
                                   input_elems * sizeof(float),
                                   cudaMemcpyDeviceToDevice,
                                   stream),
                   "reset input activations");

        float* read_activations = d_workspace_a;
        float* write_activations = d_workspace_b;
        for (int layer = 0; layer < num_layers; ++layer) {
            LayerShape shape{batch, opt.layers[layer], opt.layers[layer + 1]};
            const float* d_w = d_weights + weight_offsets[layer];
            const float* d_b = d_biases + bias_offsets[layer];
            run_gemm_layer(read_activations, d_w, write_activations, shape, handle);
            if (fused_impl) {
                launch_fused_bias_activation(d_b, opt.activation, write_activations, shape, stream);
            } else {
                launch_bias_add(d_b, write_activations, shape, stream);
                launch_activation(opt.activation, write_activations, shape, stream);
            }
            std::swap(read_activations, write_activations);
        }
        return read_activations;
    };

    float elapsed_ms = 0.0f;
    for (int i = 0; i < opt.warmup; ++i) {
        (void)run_forward_once(use_fused);
    }
    check_cuda(cudaStreamSynchronize(stream), "sync after warmup");

    float* d_final_output = nullptr;
    check_cuda(cudaEventRecord(start, stream), "record timing start");
    for (int i = 0; i < opt.iters; ++i) {
        d_final_output = run_forward_once(use_fused);
    }
    check_cuda(cudaEventRecord(stop, stream), "record timing stop");
    check_cuda(cudaEventSynchronize(stop), "sync stop");
    check_cuda(cudaEventElapsedTime(&elapsed_ms, start, stop), "elapsed timing");
    elapsed_ms /= static_cast<float>(opt.iters);

    /* TODO(student): copy final activations back to h_output. */
    check_cuda(cudaMemcpy(h_output.data(), d_final_output, output_elems * sizeof(float), cudaMemcpyDeviceToHost), "copy output");

    if (opt.verify) {
        mlp_cpu_reference(opt.layers,
                          batch,
                          h_weights,
                          h_biases,
                          weight_offsets,
                          bias_offsets,
                          h_input,
                          h_ref,
                          opt.activation);
        /* TODO(student): compute max absolute difference between h_output and h_ref. */
        float max_diff = 0.0f;
        for (size_t i = 0; i < output_elems; ++i) {
            float diff = std::abs(h_output[i] - h_ref[i]);
            max_diff = std::max(max_diff, diff);
        }
        
        // Use adaptive threshold based on problem size
        // Larger problems accumulate more floating-point errors
        const size_t total_ops = output_elems * opt.layers[opt.layers.size() - 2];
        const float threshold = (total_ops > 1e8) ? 5e-3f : 1e-3f;
        
        std::cout << "Verification: max_abs_diff=" << max_diff;
        if (max_diff < threshold) {
            std::cout << " [PASS]" << std::endl;
        } else {
            std::cout << " [FAIL - threshold=" << threshold << "]" << std::endl;
        }
    }

    if (elapsed_ms > 0.0f) {
        std::cout << std::fixed << std::setprecision(2);
        std::cout << "Impl=" << opt.impl << " Batch=" << batch << " Layers=";
        for (size_t i = 0; i < opt.layers.size(); ++i) {
            std::cout << opt.layers[i];
            if (i + 1 < opt.layers.size()) {
                std::cout << "x";
            }
        }
        std::cout << " Time(ms)=" << elapsed_ms
                  << " GFLOP/s=" << mlp_gflops(opt.layers, batch, elapsed_ms)
                  << " Warmup=" << opt.warmup
                  << " Iters=" << opt.iters << std::endl;
    } else {
        std::cout << "Forward pass executed (timing TODO incomplete)." << std::endl;
    }

    /* TODO(student): cleanup (cudaFree buffers, destroy events/stream/handle). */
    cudaFree(d_input);
    cudaFree(d_workspace_a);
    cudaFree(d_workspace_b);
    cudaFree(d_weights);
    cudaFree(d_biases);
    
    cublasDestroy(handle);
    cudaStreamDestroy(stream);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    
    return 0;
}
