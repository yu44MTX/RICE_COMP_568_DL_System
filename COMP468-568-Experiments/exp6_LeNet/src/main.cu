#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cudnn.h>

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "lenet_layers.cuh"

struct Options {
    int batch = 32;
    std::string algo = "implicit_gemm";       // cuDNN conv algo hint
    std::string impl = "baseline";            // baseline | fused
    bool verify = true;
    std::string dump_path = "";               // optional binary file for logits
};

Options parse_args(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        if ((strcmp(argv[i], "--batch") == 0 || strcmp(argv[i], "-b") == 0) && i + 1 < argc) {
            opt.batch = std::stoi(argv[++i]);
        } else if (strcmp(argv[i], "--algo") == 0 && i + 1 < argc) {
            opt.algo = argv[++i];
        } else if (strcmp(argv[i], "--impl") == 0 && i + 1 < argc) {
            opt.impl = argv[++i];
        } else if (strcmp(argv[i], "--dump") == 0 && i + 1 < argc) {
            opt.dump_path = argv[++i];
        } else if (strcmp(argv[i], "--no-verify") == 0) {
            opt.verify = false;
        } else if (strcmp(argv[i], "--help") == 0) {
            std::cout << "Usage: ./dlenet --batch N --algo implicit_gemm --impl baseline|fused \\\n  [--dump outputs.bin] [--no-verify]\n";
            std::exit(EXIT_SUCCESS);
        } else {
            throw std::invalid_argument(std::string("Unknown argument: ") + argv[i]);
        }
    }
    if (opt.batch <= 0) {
        throw std::invalid_argument("Batch must be > 0");
    }
    return opt;
}

void check_cuda(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + " : " + cudaGetErrorString(err));
    }
}

void check_cudnn(cudnnStatus_t status, const char* msg) {
    if (status != CUDNN_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(msg) + " : " + cudnnGetErrorString(status));
    }
}

void check_cublas(cublasStatus_t status, const char* msg) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(msg) + " : cuBLAS error");
    }
}

void seed_tensor(std::vector<float>& vec, float scale) {
    for (size_t i = 0; i < vec.size(); ++i) {
        vec[i] = scale * std::sin(0.017f * static_cast<float>(i));
    }
}

/* ---- CPU reference helpers ---- */

static void cpu_conv2d(const float* input, const float* weight, const float* bias,
                       float* output, int batch, int in_c, int in_h, int in_w,
                       int out_c, int kernel, int out_h, int out_w) {
    for (int b = 0; b < batch; ++b) {
        for (int oc = 0; oc < out_c; ++oc) {
            for (int oh = 0; oh < out_h; ++oh) {
                for (int ow = 0; ow < out_w; ++ow) {
                    float val = bias[oc];
                    for (int ic = 0; ic < in_c; ++ic) {
                        for (int kh = 0; kh < kernel; ++kh) {
                            for (int kw = 0; kw < kernel; ++kw) {
                                int ih = oh + kh;
                                int iw = ow + kw;
                                val += input[((b * in_c + ic) * in_h + ih) * in_w + iw] *
                                       weight[((oc * in_c + ic) * kernel + kh) * kernel + kw];
                            }
                        }
                    }
                    output[((b * out_c + oc) * out_h + oh) * out_w + ow] = val;
                }
            }
        }
    }
}

static void cpu_tanh(float* data, int n) {
    for (int i = 0; i < n; ++i) data[i] = std::tanh(data[i]);
}

static void cpu_avgpool2d(const float* input, float* output, int batch, int channels,
                          int in_h, int in_w, int pool_size, int stride) {
    int out_h = in_h / stride;
    int out_w = in_w / stride;
    for (int b = 0; b < batch; ++b) {
        for (int c = 0; c < channels; ++c) {
            for (int oh = 0; oh < out_h; ++oh) {
                for (int ow = 0; ow < out_w; ++ow) {
                    float sum = 0.0f;
                    for (int ph = 0; ph < pool_size; ++ph) {
                        for (int pw = 0; pw < pool_size; ++pw) {
                            int ih = oh * stride + ph;
                            int iw = ow * stride + pw;
                            sum += input[((b * channels + c) * in_h + ih) * in_w + iw];
                        }
                    }
                    output[((b * channels + c) * out_h + oh) * out_w + ow] = sum / (pool_size * pool_size);
                }
            }
        }
    }
}

static void cpu_fc(const float* input, const float* weight, const float* bias,
                   float* output, int batch, int in_dim, int out_dim, bool apply_tanh) {
    for (int b = 0; b < batch; ++b) {
        for (int o = 0; o < out_dim; ++o) {
            float val = bias[o];
            for (int k = 0; k < in_dim; ++k) {
                val += input[b * in_dim + k] * weight[o * in_dim + k];
            }
            if (apply_tanh) val = std::tanh(val);
            output[b * out_dim + o] = val;
        }
    }
}

void lenet_cpu_reference(const Options& opt,
                         const LenetShape& shape,
                         const std::vector<float>& weights,
                         const std::vector<size_t>& weight_offsets,
                         const std::vector<float>& biases,
                         const std::vector<size_t>& bias_offsets,
                         const std::vector<float>& input,
                         std::vector<float>& output) {
    /* TODO(student): implement a simple CPU LeNet forward (conv/pool/activations/GEMM).
       Keep it single-threaded for simplicity or call into a reference framework. */
    int B = shape.batch;

    // Conv1: (B,1,32,32) -> (B,6,28,28)
    std::vector<float> conv1_out(shape.conv1_out_elems);
    cpu_conv2d(input.data(), &weights[weight_offsets[0]], &biases[bias_offsets[0]],
               conv1_out.data(), B, 1, 32, 32, 6, 5, 28, 28);
    cpu_tanh(conv1_out.data(), static_cast<int>(conv1_out.size()));

    // Pool1: (B,6,28,28) -> (B,6,14,14)
    std::vector<float> pool1_out(shape.pool1_out_elems);
    cpu_avgpool2d(conv1_out.data(), pool1_out.data(), B, 6, 28, 28, 2, 2);

    // Conv2: (B,6,14,14) -> (B,16,10,10)
    std::vector<float> conv2_out(shape.conv2_out_elems);
    cpu_conv2d(pool1_out.data(), &weights[weight_offsets[1]], &biases[bias_offsets[1]],
               conv2_out.data(), B, 6, 14, 14, 16, 5, 10, 10);
    cpu_tanh(conv2_out.data(), static_cast<int>(conv2_out.size()));

    // Pool2: (B,16,10,10) -> (B,16,5,5)
    std::vector<float> pool2_out(shape.pool2_out_elems);
    cpu_avgpool2d(conv2_out.data(), pool2_out.data(), B, 16, 10, 10, 2, 2);

    // Flatten: (B, 400) -- already contiguous in memory

    // FC1: 400 -> 120 + tanh
    std::vector<float> fc1_out(shape.fc1_out_elems);
    cpu_fc(pool2_out.data(), &weights[weight_offsets[2]], &biases[bias_offsets[2]],
           fc1_out.data(), B, 400, 120, true);

    // FC2: 120 -> 84 + tanh
    std::vector<float> fc2_out(shape.fc2_out_elems);
    cpu_fc(fc1_out.data(), &weights[weight_offsets[3]], &biases[bias_offsets[3]],
           fc2_out.data(), B, 120, 84, true);

    // FC3: 84 -> 10 (no activation)
    cpu_fc(fc2_out.data(), &weights[weight_offsets[4]], &biases[bias_offsets[4]],
           output.data(), B, 84, 10, false);
}

int main(int argc, char** argv) {
    Options opt = parse_args(argc, argv);
    LenetShape shape = make_lenet_shape(opt.batch);

    std::vector<float> h_input(shape.input_elements);
    std::vector<float> h_weights(shape.total_weight_elements);
    std::vector<float> h_biases(shape.total_bias_elements);
    std::vector<float> h_output(shape.output_elements, 0.0f);
    std::vector<float> h_ref(shape.output_elements, 0.0f);

    seed_tensor(h_input, 1.0f);
    seed_tensor(h_weights, 0.05f);
    seed_tensor(h_biases, 0.01f);

    float* d_input = nullptr;
    float* d_workspace = nullptr;
    float* d_conv1_out = nullptr;
    float* d_conv2_out = nullptr;
    float* d_pool1_out = nullptr;
    float* d_pool2_out = nullptr;
    float* d_fc1_out = nullptr;
    float* d_fc2_out = nullptr;
    float* d_fc3_out = nullptr;
    float* d_weights = nullptr;
    float* d_biases = nullptr;
    /* TODO(student): cudaMalloc all required activation and weight buffers + copy host data. */
    check_cuda(cudaMalloc(&d_input, shape.input_elements * sizeof(float)), "malloc d_input");
    check_cuda(cudaMalloc(&d_conv1_out, shape.conv1_out_elems * sizeof(float)), "malloc d_conv1_out");
    check_cuda(cudaMalloc(&d_pool1_out, shape.pool1_out_elems * sizeof(float)), "malloc d_pool1_out");
    check_cuda(cudaMalloc(&d_conv2_out, shape.conv2_out_elems * sizeof(float)), "malloc d_conv2_out");
    check_cuda(cudaMalloc(&d_pool2_out, shape.pool2_out_elems * sizeof(float)), "malloc d_pool2_out");
    check_cuda(cudaMalloc(&d_fc1_out, shape.fc1_out_elems * sizeof(float)), "malloc d_fc1_out");
    check_cuda(cudaMalloc(&d_fc2_out, shape.fc2_out_elems * sizeof(float)), "malloc d_fc2_out");
    check_cuda(cudaMalloc(&d_fc3_out, shape.output_elements * sizeof(float)), "malloc d_fc3_out");
    check_cuda(cudaMalloc(&d_weights, shape.total_weight_elements * sizeof(float)), "malloc d_weights");
    check_cuda(cudaMalloc(&d_biases, shape.total_bias_elements * sizeof(float)), "malloc d_biases");

    check_cuda(cudaMemcpy(d_input, h_input.data(), shape.input_elements * sizeof(float), cudaMemcpyHostToDevice), "copy input");
    check_cuda(cudaMemcpy(d_weights, h_weights.data(), shape.total_weight_elements * sizeof(float), cudaMemcpyHostToDevice), "copy weights");
    check_cuda(cudaMemcpy(d_biases, h_biases.data(), shape.total_bias_elements * sizeof(float), cudaMemcpyHostToDevice), "copy biases");

    cudnnHandle_t cudnn;
    check_cudnn(cudnnCreate(&cudnn), "cudnnCreate");
    cublasHandle_t cublas;
    check_cublas(cublasCreate(&cublas), "cublasCreate");

    LenetDescriptors descs;
    /* TODO(student): initialize tensor/filter/conv/pool descriptors using helpers in lenet_layers.cuh. */
    create_lenet_descriptors(shape, descs);

    // Query workspace for both convolutions and allocate the max
    cudnnConvolutionFwdAlgo_t algo = parse_algo(opt.algo);
    size_t ws1 = query_conv_workspace(cudnn, shape, descs, algo, false);
    size_t ws2 = query_conv_workspace(cudnn, shape, descs, algo, true);
    size_t max_workspace = std::max(ws1, ws2);
    if (max_workspace > 0) {
        check_cuda(cudaMalloc(&d_workspace, max_workspace), "malloc workspace");
    }

    cudaEvent_t start, stop;
    check_cuda(cudaEventCreate(&start), "create start");
    check_cuda(cudaEventCreate(&stop), "create stop");

    float elapsed_ms = 0.0f;
    if (opt.impl == "baseline") {
        check_cuda(cudaEventRecord(start), "record start baseline");
        /* TODO(student):
           1. run_lenet_conv for conv1/conv2 using opt.algo
           2. launch_lenet_pool for each pooling stage
           3. reshape tensor for FC input (either via dedicated kernel or by treating memory as-is)
           4. run_fc_layer (cuBLAS GEMM + bias + activation) for the dense blocks
        */
        // Conv1 -> bias -> tanh
        run_lenet_conv(cudnn, shape, descs, d_input, d_weights + shape.weight_offsets[0],
                       d_conv1_out, d_workspace, max_workspace, opt.algo, false);
        add_conv_bias(d_biases + shape.bias_offsets[0], d_conv1_out, 6, 28 * 28, opt.batch);
        apply_tanh_inplace(d_conv1_out, static_cast<int>(shape.conv1_out_elems));

        // Pool1
        run_lenet_pool(cudnn, descs, d_conv1_out, d_pool1_out, false);

        // Conv2 -> bias -> tanh
        run_lenet_conv(cudnn, shape, descs, d_pool1_out, d_weights + shape.weight_offsets[1],
                       d_conv2_out, d_workspace, max_workspace, opt.algo, true);
        add_conv_bias(d_biases + shape.bias_offsets[1], d_conv2_out, 16, 10 * 10, opt.batch);
        apply_tanh_inplace(d_conv2_out, static_cast<int>(shape.conv2_out_elems));

        // Pool2
        run_lenet_pool(cudnn, descs, d_conv2_out, d_pool2_out, true);

        // Reshape (pool2 -> fc input): NCHW is already contiguous, use pool2 directly
        // FC1 -> tanh
        run_fc_layer(cublas, shape, 0, d_pool2_out, d_weights + shape.weight_offsets[2],
                     d_biases + shape.bias_offsets[2], d_fc1_out, nullptr);

        // FC2 -> tanh
        run_fc_layer(cublas, shape, 1, d_fc1_out, d_weights + shape.weight_offsets[3],
                     d_biases + shape.bias_offsets[3], d_fc2_out, nullptr);

        // FC3 (no activation)
        run_fc_layer(cublas, shape, 2, d_fc2_out, d_weights + shape.weight_offsets[4],
                     d_biases + shape.bias_offsets[4], d_fc3_out, nullptr);

        check_cuda(cudaEventRecord(stop), "record stop baseline");
        check_cuda(cudaEventSynchronize(stop), "sync stop baseline");
        check_cuda(cudaEventElapsedTime(&elapsed_ms, start, stop), "elapsed baseline");
    } else if (opt.impl == "fused") {
        check_cuda(cudaEventRecord(start), "record start fused");
        /* TODO(student): same as baseline but fuse activation/bias where possible. */
        // Fused path: use cudnnConvolutionBiasActivationForward with IDENTITY activation
        // to fuse conv+bias, then apply tanh separately. cuDNN does not support tanh
        // in the fused call (only RELU/IDENTITY), so we fuse what we can.
        float alpha1 = 1.0f, alpha2 = 0.0f;

        // Create bias tensor descriptors and IDENTITY activation for fused ops
        cudnnTensorDescriptor_t conv1_bias_desc, conv2_bias_desc;
        cudnnActivationDescriptor_t identity_act;
        h_check_cudnn(cudnnCreateTensorDescriptor(&conv1_bias_desc), "create conv1_bias_desc");
        h_check_cudnn(cudnnSetTensor4dDescriptor(conv1_bias_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
            1, 6, 1, 1), "set conv1_bias_desc");
        h_check_cudnn(cudnnCreateTensorDescriptor(&conv2_bias_desc), "create conv2_bias_desc");
        h_check_cudnn(cudnnSetTensor4dDescriptor(conv2_bias_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
            1, 16, 1, 1), "set conv2_bias_desc");
        h_check_cudnn(cudnnCreateActivationDescriptor(&identity_act), "create identity_act");
        h_check_cudnn(cudnnSetActivationDescriptor(identity_act, CUDNN_ACTIVATION_IDENTITY,
            CUDNN_PROPAGATE_NAN, 0.0), "set identity_act");

        // Fused Conv1 + bias (IDENTITY), then tanh separately
        h_check_cudnn(cudnnConvolutionBiasActivationForward(cudnn,
            &alpha1,
            descs.input_desc, d_input,
            descs.conv1_filter, d_weights + shape.weight_offsets[0],
            descs.conv1_desc, parse_algo(opt.algo),
            d_workspace, max_workspace,
            &alpha2,
            descs.conv1_out_desc, d_conv1_out,
            conv1_bias_desc, d_biases + shape.bias_offsets[0],
            identity_act,
            descs.conv1_out_desc, d_conv1_out), "fused conv1+bias");
        apply_tanh_inplace(d_conv1_out, static_cast<int>(shape.conv1_out_elems));

        // Pool1
        run_lenet_pool(cudnn, descs, d_conv1_out, d_pool1_out, false);

        // Fused Conv2 + bias (IDENTITY), then tanh separately
        h_check_cudnn(cudnnConvolutionBiasActivationForward(cudnn,
            &alpha1,
            descs.pool1_out_desc, d_pool1_out,
            descs.conv2_filter, d_weights + shape.weight_offsets[1],
            descs.conv2_desc, parse_algo(opt.algo),
            d_workspace, max_workspace,
            &alpha2,
            descs.conv2_out_desc, d_conv2_out,
            conv2_bias_desc, d_biases + shape.bias_offsets[1],
            identity_act,
            descs.conv2_out_desc, d_conv2_out), "fused conv2+bias");
        apply_tanh_inplace(d_conv2_out, static_cast<int>(shape.conv2_out_elems));

        // Pool2
        run_lenet_pool(cudnn, descs, d_conv2_out, d_pool2_out, true);

        // FC layers (same as baseline)
        run_fc_layer(cublas, shape, 0, d_pool2_out, d_weights + shape.weight_offsets[2],
                     d_biases + shape.bias_offsets[2], d_fc1_out, nullptr);
        run_fc_layer(cublas, shape, 1, d_fc1_out, d_weights + shape.weight_offsets[3],
                     d_biases + shape.bias_offsets[3], d_fc2_out, nullptr);
        run_fc_layer(cublas, shape, 2, d_fc2_out, d_weights + shape.weight_offsets[4],
                     d_biases + shape.bias_offsets[4], d_fc3_out, nullptr);

        cudnnDestroyActivationDescriptor(identity_act);
        cudnnDestroyTensorDescriptor(conv1_bias_desc);
        cudnnDestroyTensorDescriptor(conv2_bias_desc);

        check_cuda(cudaEventRecord(stop), "record stop fused");
        check_cuda(cudaEventSynchronize(stop), "sync stop fused");
        check_cuda(cudaEventElapsedTime(&elapsed_ms, start, stop), "elapsed fused");
    } else {
        throw std::invalid_argument("Unknown --impl=" + opt.impl);
    }

    /* TODO(student): copy logits from device to h_output. */
    check_cuda(cudaMemcpy(h_output.data(), d_fc3_out, shape.output_elements * sizeof(float), cudaMemcpyDeviceToHost), "copy output");

    if (!opt.dump_path.empty()) {
        std::ofstream ofs(opt.dump_path, std::ios::binary);
        if (!ofs) {
            throw std::runtime_error("Failed to open dump path: " + opt.dump_path);
        }
        ofs.write(reinterpret_cast<const char*>(h_output.data()),
                  static_cast<std::streamsize>(h_output.size() * sizeof(float)));
        ofs.close();
    }

    if (opt.verify) {
        lenet_cpu_reference(opt,
                            shape,
                            h_weights,
                            shape.weight_offsets,
                            h_biases,
                            shape.bias_offsets,
                            h_input,
                            h_ref);
        /* TODO(student): compute and print max abs diff between h_output and h_ref. */
        float max_diff = 0.0f;
        float mean_diff = 0.0f;
        for (size_t i = 0; i < h_output.size(); ++i) {
            float d = std::fabs(h_output[i] - h_ref[i]);
            max_diff = std::max(max_diff, d);
            mean_diff += d;
        }
        mean_diff /= static_cast<float>(h_output.size());
        std::cout << "Verification: max_abs_diff=" << std::scientific << std::setprecision(6) << max_diff
                  << " mean_abs_diff=" << mean_diff;
        if (max_diff <= 1e-3f) {
            std::cout << " PASSED" << std::endl;
        } else {
            std::cout << " FAILED" << std::endl;
        }
    }

    if (elapsed_ms > 0.0f) {
        std::cout << std::fixed << std::setprecision(2)
                  << "Impl=" << opt.impl
                  << " Batch=" << opt.batch
                  << " Algo=" << opt.algo
                  << " Time(ms)=" << elapsed_ms
                  << " GFLOP/s=" << lenet_gflops(shape, elapsed_ms)
                  << " Workspace(bytes)=" << max_workspace << std::endl;
    } else {
        std::cout << "Forward pass executed (timing TODO incomplete)." << std::endl;
    }

    /* TODO(student): destroy descriptors, handles, free device buffers, destroy events. */
    destroy_lenet_descriptors(descs);
    cudnnDestroy(cudnn);
    cublasDestroy(cublas);
    cudaFree(d_input);
    cudaFree(d_conv1_out);
    cudaFree(d_pool1_out);
    cudaFree(d_conv2_out);
    cudaFree(d_pool2_out);
    cudaFree(d_fc1_out);
    cudaFree(d_fc2_out);
    cudaFree(d_fc3_out);
    cudaFree(d_weights);
    cudaFree(d_biases);
    if (d_workspace) cudaFree(d_workspace);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return 0;
}
