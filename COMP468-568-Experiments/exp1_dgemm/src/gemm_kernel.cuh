#pragma once

#include <cuda_runtime.h>

constexpr int BLOCK_SIZE = 32;

inline dim3 make_grid(int m, int n) {
    return dim3((n + BLOCK_SIZE - 1) / BLOCK_SIZE,
                (m + BLOCK_SIZE - 1) / BLOCK_SIZE,
                1);
}

__global__ void gemm_naive_kernel(const float* __restrict__ A,
                                  const float* __restrict__ B,
                                  float* __restrict__ C,
                                  int M,
                                  int N,
                                  int K) {
    /* TODO(student): compute row/col indices, accumulate dot product, write to C */
    int row = blockIdx.y * BLOCK_SIZE + threadIdx.y;
    int col = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    if (row >= M || col >= N) return;
    float acc = 0.0f;
    for (int t = 0; t < K; ++t) {
        acc += A[row * K + t] * B[t * N + col];
    }
    C[row * N + col] = acc;
}

__global__ void gemm_tiled_kernel(const float* __restrict__ A,
                                  const float* __restrict__ B,
                                  float* __restrict__ C,
                                  int M,
                                  int N,
                                  int K) {
    /* TODO(student): use shared memory tiles of size BLOCK_SIZE x BLOCK_SIZE */
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 8;
    constexpr int TM = 4;
    constexpr int TN = 4;
    constexpr int THREADS = 16;
    
    __shared__ float As[BM][BK];
    __shared__ float Bs[BK][BN];
    
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * THREADS + tx;
    
    int blockRowStart = blockIdx.y * BM;
    int blockColStart = blockIdx.x * BN;
    
    // Each thread computes 4x4 output block
    int threadRow = (tid / (BN / TN)) * TM;  // Row start for this thread
    int threadCol = (tid % (BN / TN)) * TN;  // Col start for this thread
    
    float acc[TM][TN];
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        #pragma unroll
        for (int n = 0; n < TN; ++n) {
            acc[m][n] = 0.0f;
        }
    }
    
    int numTiles = (K + BK - 1) / BK;
    
    for (int t = 0; t < numTiles; ++t) {
        // Load As: 64x8 = 512 floats, 256 threads load 2 each
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx = tid * 2 + i;
            int aRow = blockRowStart + idx / BK;
            int aCol = t * BK + idx % BK;
            As[idx / BK][idx % BK] = 
                (aRow < M && aCol < K) ? A[aRow * K + aCol] : 0.0f;
        }
        
        // Load Bs: 8x64 = 512 floats, 256 threads load 2 each
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx = tid * 2 + i;
            int bRow = t * BK + idx / BN;
            int bCol = blockColStart + idx % BN;
            Bs[idx / BN][idx % BN] = 
                (bRow < K && bCol < N) ? B[bRow * N + bCol] : 0.0f;
        }
        
        __syncthreads();
        
        // Compute: outer product of 4x8 and 8x4
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            float regA[TM];
            float regB[TN];
            
            #pragma unroll
            for (int m = 0; m < TM; ++m) {
                regA[m] = As[threadRow + m][k];
            }
            
            #pragma unroll
            for (int n = 0; n < TN; ++n) {
                regB[n] = Bs[k][threadCol + n];
            }
            
            #pragma unroll
            for (int m = 0; m < TM; ++m) {
                #pragma unroll
                for (int n = 0; n < TN; ++n) {
                    acc[m][n] += regA[m] * regB[n];
                }
            }
        }
        
        __syncthreads();
    }
    
    // Write results
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        #pragma unroll
        for (int n = 0; n < TN; ++n) {
            int row = blockRowStart + threadRow + m;
            int col = blockColStart + threadCol + n;
            if (row < M && col < N) {
                C[row * N + col] = acc[m][n];
            }
        }
    }
}

inline void launch_naive_gemm(const float* d_a,
                              const float* d_b,
                              float* d_c,
                              int M,
                              int N,
                              int K,
                              cudaStream_t stream) {
    dim3 block(BLOCK_SIZE, BLOCK_SIZE, 1);
    dim3 grid = make_grid(M, N);
    /* TODO(student): launch gemm_naive_kernel with provided stream. */
    gemm_naive_kernel<<<grid, block, 0, stream>>>(d_a, d_b, d_c, M, N, K);
}

inline void launch_tiled_gemm(const float* d_a,
                              const float* d_b,
                              float* d_c,
                              int M,
                              int N,
                              int K,
                              cudaStream_t stream) {
    /* TODO(student): launch gemm_tiled_kernel and check for errors. */
    constexpr int BM = 64;
    constexpr int BN = 64;
    dim3 block(16, 16, 1);
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM, 1);
    gemm_tiled_kernel<<<grid, block, 0, stream>>>(d_a, d_b, d_c, M, N, K);
}