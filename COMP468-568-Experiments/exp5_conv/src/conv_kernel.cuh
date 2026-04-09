#pragma once

#include <cuda_runtime.h>
#include <cstdio>

struct Conv2dShape {
    int height;
    int width;
    int channels;
    int filters;
    int kernel;
    int stride;
    int padding;
    int out_height;
    int out_width;
};

inline Conv2dShape make_shape(int height,
                              int width,
                              int channels,
                              int filters,
                              int kernel,
                              int stride,
                              int padding) {
    Conv2dShape shape{height,
                      width,
                      channels,
                      filters,
                      kernel,
                      stride,
                      padding,
                      0,
                      0};
    shape.out_height = (height + 2 * padding - kernel) / stride + 1;
    shape.out_width = (width + 2 * padding - kernel) / stride + 1;
    return shape;
}

inline __host__ __device__ int input_index(const Conv2dShape& shape, int c, int h, int w) {
    return (c * shape.height + h) * shape.width + w;
}

inline __host__ __device__ int weight_index(const Conv2dShape& shape, int oc, int ic, int kh, int kw) {
    return ((oc * shape.channels + ic) * shape.kernel + kh) * shape.kernel + kw;
}

inline __host__ __device__ int output_index(const Conv2dShape& shape, int oc, int oh, int ow) {
    return (oc * shape.out_height + oh) * shape.out_width + ow;
}

constexpr int BLOCK_SIZE = 16;

inline dim3 make_conv_grid(const Conv2dShape& shape) {
    return dim3((shape.out_width + BLOCK_SIZE - 1) / BLOCK_SIZE,
                (shape.out_height + BLOCK_SIZE - 1) / BLOCK_SIZE,
                shape.filters);
}

__global__ void conv2d_naive_kernel(const float* __restrict__ input,
                                    const float* __restrict__ weight,
                                    float* __restrict__ output,
                                    Conv2dShape shape) {
    const int ow = blockIdx.x * blockDim.x + threadIdx.x;
    const int oh = blockIdx.y * blockDim.y + threadIdx.y;
    const int oc = blockIdx.z;
    if (ow >= shape.out_width || oh >= shape.out_height || oc >= shape.filters) {
        return;
    }

    float acc = 0.0f;
    /* TODO(student): loop over channels/ksize and accumulate into acc. Remember padding offsets:
       ih = oh * stride - padding + kh;
       iw = ow * stride - padding + kw;
       Skip taps that fall outside the padded image. */
    for (int ic = 0; ic < shape.channels; ++ic) {
        for (int kh = 0; kh < shape.kernel; ++kh) {
            for (int kw = 0; kw < shape.kernel; ++kw) {
                const int ih = oh * shape.stride - shape.padding + kh;
                const int iw = ow * shape.stride - shape.padding + kw;
                if (ih < 0 || ih >= shape.height || iw < 0 || iw >= shape.width) {
                    continue;
                }
                acc += input[input_index(shape, ic, ih, iw)] *
                       weight[weight_index(shape, oc, ic, kh, kw)];
            }
        }
    }
    output[output_index(shape, oc, oh, ow)] = acc;
}

__global__ void conv2d_tiled_kernel(const float* __restrict__ input,
                                    const float* __restrict__ weight,
                                    float* __restrict__ output,
                                    Conv2dShape shape) {
    extern __shared__ float tile[];
    const int patch_h = (BLOCK_SIZE - 1) * shape.stride + shape.kernel;
    const int patch_w = (BLOCK_SIZE - 1) * shape.stride + shape.kernel;
    float* tile_input = tile;                              // BLOCK_SIZE^2 * Cin chunk (student-defined)
    float* tile_weight = tile + patch_h * patch_w;         // placeholder layout suggestion
    /* TODO(student): stage input patches / filter tiles into shared memory and reuse them
       across threads within the block. Carefully handle halos caused by padding. */
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int ow = blockIdx.x * blockDim.x + tx;
    const int oh = blockIdx.y * blockDim.y + ty;
    const int oc = blockIdx.z;
    const int linear_tid = ty * blockDim.x + tx;
    const int threads_per_block = blockDim.x * blockDim.y;
    const int patch_elems = patch_h * patch_w;
    const int weight_elems = shape.kernel * shape.kernel;
    float acc = 0.0f;

    for (int ic = 0; ic < shape.channels; ++ic) {
        for (int idx = linear_tid; idx < patch_elems; idx += threads_per_block) {
            const int patch_row = idx / patch_w;
            const int patch_col = idx % patch_w;
            const int in_h = blockIdx.y * blockDim.y * shape.stride - shape.padding + patch_row;
            const int in_w = blockIdx.x * blockDim.x * shape.stride - shape.padding + patch_col;
            if (in_h >= 0 && in_h < shape.height && in_w >= 0 && in_w < shape.width) {
                tile_input[idx] = input[input_index(shape, ic, in_h, in_w)];
            } else {
                tile_input[idx] = 0.0f;
            }
        }

        for (int idx = linear_tid; idx < weight_elems; idx += threads_per_block) {
            const int kh = idx / shape.kernel;
            const int kw = idx % shape.kernel;
            tile_weight[idx] = weight[weight_index(shape, oc, ic, kh, kw)];
        }
        __syncthreads();

        if (ow < shape.out_width && oh < shape.out_height && oc < shape.filters) {
            const int base_patch_row = ty * shape.stride;
            const int base_patch_col = tx * shape.stride;
            for (int kh = 0; kh < shape.kernel; ++kh) {
                for (int kw = 0; kw < shape.kernel; ++kw) {
                    acc += tile_input[(base_patch_row + kh) * patch_w + (base_patch_col + kw)] *
                           tile_weight[kh * shape.kernel + kw];
                }
            }
        }
        __syncthreads();
    }

    if (ow < shape.out_width && oh < shape.out_height && oc < shape.filters) {
        output[output_index(shape, oc, oh, ow)] = acc;
    }
}

inline void launch_naive_conv2d(const float* d_input,
                                const float* d_weight,
                                float* d_output,
                                const Conv2dShape& shape,
                                cudaStream_t stream) {
    dim3 block(BLOCK_SIZE, BLOCK_SIZE, 1);
    dim3 grid = make_conv_grid(shape);
    conv2d_naive_kernel<<<grid, block, 0, stream>>>(d_input, d_weight, d_output, shape);
    /* TODO(student): check cudaGetLastError() and optionally cudaDeviceSynchronize() when debugging. */
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::printf("conv2d_naive_kernel launch failed: %s\n", cudaGetErrorString(err));
    }
}

inline void launch_tiled_conv2d(const float* d_input,
                                const float* d_weight,
                                float* d_output,
                                const Conv2dShape& shape,
                                cudaStream_t stream) {
    dim3 block(BLOCK_SIZE, BLOCK_SIZE, 1);
    dim3 grid = make_conv_grid(shape);
    const int patch_h = (BLOCK_SIZE - 1) * shape.stride + shape.kernel;
    const int patch_w = (BLOCK_SIZE - 1) * shape.stride + shape.kernel;
    size_t shared_bytes = static_cast<size_t>(patch_h * patch_w + shape.kernel * shape.kernel) * sizeof(float);
    conv2d_tiled_kernel<<<grid, block, shared_bytes, stream>>>(d_input, d_weight, d_output, shape);
    /* TODO(student): choose a better shared-memory layout/size expression once kernels are implemented. */
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::printf("conv2d_tiled_kernel launch failed: %s\n", cudaGetErrorString(err));
    }
}

inline double conv_gflops(const Conv2dShape& shape, double millis) {
    const double flops = static_cast<double>(shape.filters) * shape.out_height * shape.out_width *
                         shape.channels * shape.kernel * shape.kernel * 2.0;
    return flops / (millis * 1e6);
}
