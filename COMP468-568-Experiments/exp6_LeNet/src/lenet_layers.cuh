#pragma once

#include <cublas_v2.h>
#include <cudnn.h>
#include <cuda_runtime.h>

#include <array>
#include <string>
#include <vector>

struct LenetShape {
    int batch;
    // Assume MNIST-style 1x32x32 input.
    static constexpr int in_channels = 1;
    static constexpr int in_height = 32;
    static constexpr int in_width = 32;

    static constexpr int conv1_out_channels = 6;
    static constexpr int conv1_kernel = 5;
    static constexpr int conv2_out_channels = 16;
    static constexpr int conv2_kernel = 5;

    static constexpr int pool_stride = 2;

    static constexpr int fc1_out = 120;
    static constexpr int fc2_out = 84;
    static constexpr int fc3_out = 10;

    size_t input_elements;
    size_t conv1_out_elems;
    size_t pool1_out_elems;
    size_t conv2_out_elems;
    size_t pool2_out_elems;
    size_t fc1_out_elems;
    size_t fc2_out_elems;
    size_t output_elements;

    size_t total_weight_elements;
    size_t total_bias_elements;
    std::vector<size_t> weight_offsets;
    std::vector<size_t> bias_offsets;
};

inline LenetShape make_lenet_shape(int batch) {
    LenetShape s{};
    s.batch = batch;
    const int conv1_out_h = LenetShape::in_height - LenetShape::conv1_kernel + 1;  // stride=1, padding=0
    const int conv1_out_w = LenetShape::in_width - LenetShape::conv1_kernel + 1;
    const int pool1_out_h = conv1_out_h / LenetShape::pool_stride;
    const int pool1_out_w = conv1_out_w / LenetShape::pool_stride;

    const int conv2_in_h = pool1_out_h;
    const int conv2_in_w = pool1_out_w;
    const int conv2_out_h = conv2_in_h - LenetShape::conv2_kernel + 1;
    const int conv2_out_w = conv2_in_w - LenetShape::conv2_kernel + 1;
    const int pool2_out_h = conv2_out_h / LenetShape::pool_stride;
    const int pool2_out_w = conv2_out_w / LenetShape::pool_stride;

    const int flattened = LenetShape::conv2_out_channels * pool2_out_h * pool2_out_w;

    s.input_elements = static_cast<size_t>(batch) * LenetShape::in_channels * LenetShape::in_height * LenetShape::in_width;
    s.conv1_out_elems = static_cast<size_t>(batch) * LenetShape::conv1_out_channels * conv1_out_h * conv1_out_w;
    s.pool1_out_elems = static_cast<size_t>(batch) * LenetShape::conv1_out_channels * pool1_out_h * pool1_out_w;
    s.conv2_out_elems = static_cast<size_t>(batch) * LenetShape::conv2_out_channels * conv2_out_h * conv2_out_w;
    s.pool2_out_elems = static_cast<size_t>(batch) * LenetShape::conv2_out_channels * pool2_out_h * pool2_out_w;
    s.fc1_out_elems = static_cast<size_t>(batch) * LenetShape::fc1_out;
    s.fc2_out_elems = static_cast<size_t>(batch) * LenetShape::fc2_out;
    s.output_elements = static_cast<size_t>(batch) * LenetShape::fc3_out;

    s.weight_offsets = std::vector<size_t>(5, 0);
    s.bias_offsets = std::vector<size_t>(5, 0);
    size_t cursor_w = 0;
    size_t cursor_b = 0;
    const auto push = [&](size_t elements, std::vector<size_t>& offsets, size_t& cursor) {
        offsets.push_back(cursor);
        cursor += elements;
    };
    s.weight_offsets[0] = cursor_w;
    cursor_w += static_cast<size_t>(LenetShape::conv1_out_channels) * LenetShape::in_channels * LenetShape::conv1_kernel * LenetShape::conv1_kernel;
    s.weight_offsets[1] = cursor_w;
    cursor_w += static_cast<size_t>(LenetShape::conv2_out_channels) * LenetShape::conv1_out_channels * LenetShape::conv2_kernel * LenetShape::conv2_kernel;
    s.weight_offsets[2] = cursor_w;
    cursor_w += static_cast<size_t>(LenetShape::fc1_out) * flattened;
    s.weight_offsets[3] = cursor_w;
    cursor_w += static_cast<size_t>(LenetShape::fc2_out) * LenetShape::fc1_out;
    s.weight_offsets[4] = cursor_w;
    cursor_w += static_cast<size_t>(LenetShape::fc3_out) * LenetShape::fc2_out;

    s.bias_offsets[0] = cursor_b;
    cursor_b += LenetShape::conv1_out_channels;
    s.bias_offsets[1] = cursor_b;
    cursor_b += LenetShape::conv2_out_channels;
    s.bias_offsets[2] = cursor_b;
    cursor_b += LenetShape::fc1_out;
    s.bias_offsets[3] = cursor_b;
    cursor_b += LenetShape::fc2_out;
    s.bias_offsets[4] = cursor_b;
    cursor_b += LenetShape::fc3_out;

    s.total_weight_elements = cursor_w;
    s.total_bias_elements = cursor_b;
    return s;
}

inline double lenet_gflops(const LenetShape& shape, double millis) {
    const double conv1_flops = static_cast<double>(shape.batch) * LenetShape::conv1_out_channels * LenetShape::in_channels *
                               LenetShape::conv1_kernel * LenetShape::conv1_kernel * 2.0 * 28 * 28;
    const double conv2_flops = static_cast<double>(shape.batch) * LenetShape::conv2_out_channels * LenetShape::conv1_out_channels *
                               LenetShape::conv2_kernel * LenetShape::conv2_kernel * 2.0 * 10 * 10;
    const double fc1_in = LenetShape::conv2_out_channels * 5 * 5;
    const double fc_flops = static_cast<double>(shape.batch) *
                            (2.0 * fc1_in * LenetShape::fc1_out +
                             2.0 * LenetShape::fc1_out * LenetShape::fc2_out +
                             2.0 * LenetShape::fc2_out * LenetShape::fc3_out);
    const double total = conv1_flops + conv2_flops + fc_flops;
    return total / (millis * 1e6);
}

/* ---- Helper inline check functions (header-local) ---- */

inline void h_check_cudnn(cudnnStatus_t status, const char* msg) {
    if (status != CUDNN_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(msg) + " : " + cudnnGetErrorString(status));
    }
}

inline void h_check_cublas(cublasStatus_t status, const char* msg) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(msg) + " : cuBLAS error");
    }
}

inline void h_check_cuda(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + " : " + cudaGetErrorString(err));
    }
}

/* ---- Helper CUDA kernels for bias addition and activation ---- */

__global__ void add_bias_conv_kernel(float* data, const float* bias, int channels, int spatial, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        int c = (idx / spatial) % channels;
        data[idx] += bias[c];
    }
}

__global__ void add_bias_fc_kernel(float* data, const float* bias, int dim, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        data[idx] += bias[idx % dim];
    }
}

__global__ void tanh_inplace_kernel(float* data, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        data[idx] = tanhf(data[idx]);
    }
}

/* ---- End helper kernels ---- */

struct LenetDescriptors {
    cudnnTensorDescriptor_t input_desc = nullptr;
    cudnnTensorDescriptor_t conv1_out_desc = nullptr;
    cudnnTensorDescriptor_t pool1_out_desc = nullptr;
    cudnnTensorDescriptor_t conv2_out_desc = nullptr;
    cudnnTensorDescriptor_t pool2_out_desc = nullptr;
    cudnnTensorDescriptor_t fc1_desc = nullptr;
    cudnnTensorDescriptor_t fc2_desc = nullptr;
    cudnnTensorDescriptor_t fc3_desc = nullptr;

    cudnnFilterDescriptor_t conv1_filter = nullptr;
    cudnnFilterDescriptor_t conv2_filter = nullptr;

    cudnnConvolutionDescriptor_t conv1_desc = nullptr;
    cudnnConvolutionDescriptor_t conv2_desc = nullptr;

    cudnnActivationDescriptor_t activation = nullptr;
    cudnnPoolingDescriptor_t pool = nullptr;
};

inline void create_lenet_descriptors(const LenetShape& shape, LenetDescriptors& d) {
    /* TODO(student): cudnnCreate* all descriptors and configure tensor dimensions/strides. */
    int B = shape.batch;

    // Tensor descriptors (NCHW)
    h_check_cudnn(cudnnCreateTensorDescriptor(&d.input_desc), "create input_desc");
    h_check_cudnn(cudnnSetTensor4dDescriptor(d.input_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
        B, LenetShape::in_channels, LenetShape::in_height, LenetShape::in_width), "set input_desc");

    h_check_cudnn(cudnnCreateTensorDescriptor(&d.conv1_out_desc), "create conv1_out_desc");
    h_check_cudnn(cudnnSetTensor4dDescriptor(d.conv1_out_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
        B, LenetShape::conv1_out_channels, 28, 28), "set conv1_out_desc");

    h_check_cudnn(cudnnCreateTensorDescriptor(&d.pool1_out_desc), "create pool1_out_desc");
    h_check_cudnn(cudnnSetTensor4dDescriptor(d.pool1_out_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
        B, LenetShape::conv1_out_channels, 14, 14), "set pool1_out_desc");

    h_check_cudnn(cudnnCreateTensorDescriptor(&d.conv2_out_desc), "create conv2_out_desc");
    h_check_cudnn(cudnnSetTensor4dDescriptor(d.conv2_out_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
        B, LenetShape::conv2_out_channels, 10, 10), "set conv2_out_desc");

    h_check_cudnn(cudnnCreateTensorDescriptor(&d.pool2_out_desc), "create pool2_out_desc");
    h_check_cudnn(cudnnSetTensor4dDescriptor(d.pool2_out_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
        B, LenetShape::conv2_out_channels, 5, 5), "set pool2_out_desc");

    h_check_cudnn(cudnnCreateTensorDescriptor(&d.fc1_desc), "create fc1_desc");
    h_check_cudnn(cudnnSetTensor4dDescriptor(d.fc1_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
        B, LenetShape::fc1_out, 1, 1), "set fc1_desc");

    h_check_cudnn(cudnnCreateTensorDescriptor(&d.fc2_desc), "create fc2_desc");
    h_check_cudnn(cudnnSetTensor4dDescriptor(d.fc2_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
        B, LenetShape::fc2_out, 1, 1), "set fc2_desc");

    h_check_cudnn(cudnnCreateTensorDescriptor(&d.fc3_desc), "create fc3_desc");
    h_check_cudnn(cudnnSetTensor4dDescriptor(d.fc3_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
        B, LenetShape::fc3_out, 1, 1), "set fc3_desc");

    // Filter descriptors
    h_check_cudnn(cudnnCreateFilterDescriptor(&d.conv1_filter), "create conv1_filter");
    h_check_cudnn(cudnnSetFilter4dDescriptor(d.conv1_filter, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW,
        LenetShape::conv1_out_channels, LenetShape::in_channels,
        LenetShape::conv1_kernel, LenetShape::conv1_kernel), "set conv1_filter");

    h_check_cudnn(cudnnCreateFilterDescriptor(&d.conv2_filter), "create conv2_filter");
    h_check_cudnn(cudnnSetFilter4dDescriptor(d.conv2_filter, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW,
        LenetShape::conv2_out_channels, LenetShape::conv1_out_channels,
        LenetShape::conv2_kernel, LenetShape::conv2_kernel), "set conv2_filter");

    // Convolution descriptors (pad=0, stride=1, dilation=1)
    h_check_cudnn(cudnnCreateConvolutionDescriptor(&d.conv1_desc), "create conv1_desc");
    h_check_cudnn(cudnnSetConvolution2dDescriptor(d.conv1_desc, 0, 0, 1, 1, 1, 1,
        CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT), "set conv1_desc");

    h_check_cudnn(cudnnCreateConvolutionDescriptor(&d.conv2_desc), "create conv2_desc");
    h_check_cudnn(cudnnSetConvolution2dDescriptor(d.conv2_desc, 0, 0, 1, 1, 1, 1,
        CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT), "set conv2_desc");

    // Activation descriptor (tanh)
    h_check_cudnn(cudnnCreateActivationDescriptor(&d.activation), "create activation");
    h_check_cudnn(cudnnSetActivationDescriptor(d.activation, CUDNN_ACTIVATION_TANH,
        CUDNN_PROPAGATE_NAN, 0.0), "set activation");

    // Pooling descriptor (2x2 average, stride 2)
    h_check_cudnn(cudnnCreatePoolingDescriptor(&d.pool), "create pool");
    h_check_cudnn(cudnnSetPooling2dDescriptor(d.pool, CUDNN_POOLING_AVERAGE_COUNT_EXCLUDE_PADDING,
        CUDNN_PROPAGATE_NAN, 2, 2, 0, 0, 2, 2), "set pool");
}

inline void destroy_lenet_descriptors(LenetDescriptors& d) {
    /* TODO(student): destroy all descriptors created above. */
    if (d.input_desc) cudnnDestroyTensorDescriptor(d.input_desc);
    if (d.conv1_out_desc) cudnnDestroyTensorDescriptor(d.conv1_out_desc);
    if (d.pool1_out_desc) cudnnDestroyTensorDescriptor(d.pool1_out_desc);
    if (d.conv2_out_desc) cudnnDestroyTensorDescriptor(d.conv2_out_desc);
    if (d.pool2_out_desc) cudnnDestroyTensorDescriptor(d.pool2_out_desc);
    if (d.fc1_desc) cudnnDestroyTensorDescriptor(d.fc1_desc);
    if (d.fc2_desc) cudnnDestroyTensorDescriptor(d.fc2_desc);
    if (d.fc3_desc) cudnnDestroyTensorDescriptor(d.fc3_desc);
    if (d.conv1_filter) cudnnDestroyFilterDescriptor(d.conv1_filter);
    if (d.conv2_filter) cudnnDestroyFilterDescriptor(d.conv2_filter);
    if (d.conv1_desc) cudnnDestroyConvolutionDescriptor(d.conv1_desc);
    if (d.conv2_desc) cudnnDestroyConvolutionDescriptor(d.conv2_desc);
    if (d.activation) cudnnDestroyActivationDescriptor(d.activation);
    if (d.pool) cudnnDestroyPoolingDescriptor(d.pool);
}

inline cudnnConvolutionFwdAlgo_t parse_algo(const std::string& name) {
    if (name == "implicit_gemm") return CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM;
    if (name == "implicit_precomp") return CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM;
    if (name == "fft") return CUDNN_CONVOLUTION_FWD_ALGO_FFT;
    // TODO(student): extend with more options.
    if (name == "fft_tiling") return CUDNN_CONVOLUTION_FWD_ALGO_FFT_TILING;
    if (name == "winograd") return CUDNN_CONVOLUTION_FWD_ALGO_WINOGRAD;
    if (name == "winograd_nonfused") return CUDNN_CONVOLUTION_FWD_ALGO_WINOGRAD_NONFUSED;
    if (name == "gemm") return CUDNN_CONVOLUTION_FWD_ALGO_GEMM;
    if (name == "direct") return CUDNN_CONVOLUTION_FWD_ALGO_DIRECT;
    return CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM;
}

inline size_t query_conv_workspace(cudnnHandle_t handle,
                                   const LenetShape& shape,
                                   const LenetDescriptors& descs,
                                   cudnnConvolutionFwdAlgo_t algo,
                                   bool second_conv) {
    /* TODO(student): call cudnnGetConvolutionForwardWorkspaceSize for conv1/conv2. */
    size_t workspace_bytes = 0;
    if (!second_conv) {
        h_check_cudnn(cudnnGetConvolutionForwardWorkspaceSize(handle,
            descs.input_desc, descs.conv1_filter, descs.conv1_desc, descs.conv1_out_desc,
            algo, &workspace_bytes), "workspace conv1");
    } else {
        h_check_cudnn(cudnnGetConvolutionForwardWorkspaceSize(handle,
            descs.pool1_out_desc, descs.conv2_filter, descs.conv2_desc, descs.conv2_out_desc,
            algo, &workspace_bytes), "workspace conv2");
    }
    return workspace_bytes;
}

inline void run_lenet_conv(cudnnHandle_t handle,
                           const LenetShape& shape,
                           const LenetDescriptors& descs,
                           const float* d_input,
                           const float* d_filter,
                           float* d_output,
                           void* d_workspace,
                           size_t workspace_bytes,
                           const std::string& algo_name,
                           bool second_conv) {
    /* TODO(student): select descriptors (conv1 vs conv2), pick algo, and call cudnnConvolutionForward.
       After conv, optionally launch cudnnBiasAdd + cudnnActivationForward (tanh/ReLU). */
    float alpha = 1.0f, beta = 0.0f;
    cudnnConvolutionFwdAlgo_t algo = parse_algo(algo_name);

    if (!second_conv) {
        h_check_cudnn(cudnnConvolutionForward(handle, &alpha,
            descs.input_desc, d_input,
            descs.conv1_filter, d_filter,
            descs.conv1_desc, algo,
            d_workspace, workspace_bytes,
            &beta, descs.conv1_out_desc, d_output), "conv1 forward");
    } else {
        h_check_cudnn(cudnnConvolutionForward(handle, &alpha,
            descs.pool1_out_desc, d_input,
            descs.conv2_filter, d_filter,
            descs.conv2_desc, algo,
            d_workspace, workspace_bytes,
            &beta, descs.conv2_out_desc, d_output), "conv2 forward");
    }
}

inline void add_conv_bias(const float* d_bias, float* d_output, int channels, int spatial, int batch) {
    int total = batch * channels * spatial;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    add_bias_conv_kernel<<<blocks, threads>>>(d_output, d_bias, channels, spatial, total);
}

inline void apply_tanh_inplace(float* d_data, int n) {
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    tanh_inplace_kernel<<<blocks, threads>>>(d_data, n);
}

inline void run_lenet_pool(cudnnHandle_t handle,
                           const LenetDescriptors& descs,
                           const float* d_input,
                           float* d_output,
                           bool second_pool) {
    /* TODO(student): use cudnnPoolingForward for pool1 or pool2. */
    float alpha = 1.0f, beta = 0.0f;
    if (!second_pool) {
        h_check_cudnn(cudnnPoolingForward(handle, descs.pool, &alpha,
            descs.conv1_out_desc, d_input,
            &beta, descs.pool1_out_desc, d_output), "pool1 forward");
    } else {
        h_check_cudnn(cudnnPoolingForward(handle, descs.pool, &alpha,
            descs.conv2_out_desc, d_input,
            &beta, descs.pool2_out_desc, d_output), "pool2 forward");
    }
}

inline void run_fc_layer(cublasHandle_t handle,
                         const LenetShape& shape,
                         int layer_idx,
                         const float* d_input,
                         const float* d_weight,
                         const float* d_bias,
                         float* d_output,
                         cudaStream_t stream) {
    /* TODO(student): implement row-major GEMM via cublasSgemm / cublasGemmEx + bias add + activation.
       layer_idx in {0:fc1,1:fc2,2:fc3}; use shape metadata to determine dims. */
    int in_dim = 0, out_dim = 0;
    if (layer_idx == 0) {
        in_dim = LenetShape::conv2_out_channels * 5 * 5;  // 400
        out_dim = LenetShape::fc1_out;                      // 120
    } else if (layer_idx == 1) {
        in_dim = LenetShape::fc1_out;   // 120
        out_dim = LenetShape::fc2_out;  // 84
    } else {
        in_dim = LenetShape::fc2_out;   // 84
        out_dim = LenetShape::fc3_out;  // 10
    }

    int B = shape.batch;
    float alpha = 1.0f, beta = 0.0f;

    // Output = Input * Weight^T in row-major
    // Col-major: Output^T(out_dim x B) = Weight^T(out_dim x in_dim) * Input^T(in_dim x B)
    // Weight is (out_dim x in_dim) row-major = (in_dim x out_dim) col-major
    // So transpose it: transa = CUBLAS_OP_T
    cublasSetStream(handle, stream);
    h_check_cublas(cublasSgemm(handle,
        CUBLAS_OP_T,   // transpose weight: (in_dim x out_dim)^T = (out_dim x in_dim)
        CUBLAS_OP_N,   // no transpose input: (in_dim x B)
        out_dim, B, in_dim,
        &alpha,
        d_weight, in_dim,   // lda = in_dim (leading dim of weight in col-major)
        d_input, in_dim,    // ldb = in_dim (leading dim of input in col-major)
        &beta,
        d_output, out_dim), // ldc = out_dim
        "fc gemm");

    // Add bias
    int total = B * out_dim;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    add_bias_fc_kernel<<<blocks, threads, 0, stream>>>(d_output, d_bias, out_dim, total);

    // Apply tanh for fc1 and fc2 (not fc3)
    if (layer_idx < 2) {
        tanh_inplace_kernel<<<blocks, threads, 0, stream>>>(d_output, total);
    }
}

inline void reshape_conv_to_fc(const LenetShape& shape, const float* d_input, float* d_output, cudaStream_t stream) {
    /* TODO(student): implement or call cudaMemcpy to treat tensor as flattened (B, flattened).
       A simple kernel can copy/reshape pool2 output into row-major batches for GEMM. */
    // Pool2 output is NCHW (batch, 16, 5, 5) which is already contiguous per sample.
    // Each sample's 400 values are laid out consecutively, matching row-major (batch, 400).
    // So reshape is a no-op memcpy.
    size_t bytes = shape.pool2_out_elems * sizeof(float);
    cudaMemcpyAsync(d_output, d_input, bytes, cudaMemcpyDeviceToDevice, stream);
}
