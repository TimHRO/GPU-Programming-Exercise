#include "cuda_errchk.hpp"
#include <cuda_runtime.h>
#include <stdio.h>
#include <cmath>
#include <iostream>
#include "timer.hpp"


__global__ void dot_product_batch(int N, double *x, double *y_blocked, double *alpha, int batch_start, int total_vectors, int stride) {
    const int batch_size = 8;
    
    double thread_alpha[8] = {0.0};
    
    double *y_ptrs[8];
    for (int j = 0; j < batch_size; j++) {
        int vec_idx = batch_start + j;
        if (vec_idx < total_vectors) {
            y_ptrs[j] = y_blocked + vec_idx * stride;
        }
    }
    
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += blockDim.x * gridDim.x) {
        double x_val = x[i];
        
        for (int j = 0; j < batch_size; j++) {
            if (batch_start + j < total_vectors) {
                thread_alpha[j] += x_val * y_ptrs[j][i];
            }
        }
    }
    
    int tid = threadIdx.x;
    int lane_id = tid % 32;
    
    for (int j = 0; j < batch_size; j++) {
        if (batch_start + j < total_vectors) {
            double val = thread_alpha[j];
            for (int offset = 16; offset > 0; offset /= 2) {
                val += __shfl_down_sync(0xFFFFFFFF, val, offset);
            }
            if (lane_id == 0) {
                atomicAdd(&alpha[batch_start + j], val);
            }
        }
    }
}


int main(int argc, const char** argv)
{
    
    size_t N = 10000000;
    size_t K = 16;

    size_t N_provided = 0;
    size_t k_provided = 0;
    if (argc > 2){
        N_provided = atoi(argv[1]);
        k_provided = atoi(argv[2]);
    }
    if (k_provided > 0 && N_provided > 0){
        K = k_provided;
        N = N_provided;
    }

    printf("Running with N: %zu\n", N);
    printf("Running with K: %zu\n", K);
 
    std::cout << "Allocating host arrays..." << std::endl;
    double  *x = (double*)malloc(sizeof(double) * N);
    double **y = (double**)malloc(sizeof(double*) * K);
    for (size_t i=0; i<K; ++i) {
      y[i] = (double*)malloc(sizeof(double) * N);
    }
    double *results  = (double*)malloc(sizeof(double) * K);
    double *results2 = (double*)malloc(sizeof(double) * K);
 
    std::cout << "Allocating CUDA arrays..." << std::endl;
    double *cuda_x; 
    CUDA_ERRCHK(cudaMalloc( (void **)(&cuda_x), sizeof(double)*N));
    
    double *y_blocked;
    CUDA_ERRCHK(cudaMalloc( (void **)(&y_blocked), sizeof(double) * K * N));
    
    double *cuda_results2;
    CUDA_ERRCHK(cudaMalloc( (void **)(&cuda_results2), sizeof(double) * K));
    
    for (size_t j=0; j<N; ++j) {
      x[j] = 1 + j%K;
    }
    for (size_t i=0; i<K; ++i) {
      for (size_t j=0; j<N; ++j) {
        y[i][j] = 1 + rand() / (1.1 * RAND_MAX);
      }
    }
    
    for (size_t i=0; i<K; ++i) {
      results[i] = 0;
      results2[i] = 0;
      for (size_t j=0; j<N; ++j) {
        results[i] += x[j] * y[i][j];
      }
    }    
    
    std::cout << "Copying data to GPU..." << std::endl;
    CUDA_ERRCHK(cudaMemcpy(cuda_x, x, sizeof(double)*N, cudaMemcpyHostToDevice));
    
    for (size_t i=0; i<K; ++i) {
        CUDA_ERRCHK(cudaMemcpy(y_blocked + i * N, y[i], sizeof(double)*N, cudaMemcpyHostToDevice));
    }
    
    CUDA_ERRCHK(cudaMemset(cuda_results2, 0, sizeof(double) * K));
    
    const int batch_size = 8;
    const int num_batches = K / batch_size;
    
    std::cout << "Running batched dot products..." << std::endl;
    Timer timer;
    //CUDA_ERRCHK(cudaDeviceSynchronize());
    timer.reset();
    for(int b=0; b<num_batches; b++){
        int block_size = 256;
        int batch_start = b * batch_size;
        
        dot_product_batch<<<256, block_size>>>(
            N, cuda_x, y_blocked, cuda_results2, batch_start, K, N
        );
    }

    CUDA_ERRCHK(cudaDeviceSynchronize());
    std::cout << "Kernel time: "<<timer.get() << std::endl;
    
    CUDA_ERRCHK(cudaMemcpy(results2, cuda_results2, sizeof(double) * K, cudaMemcpyDeviceToHost));
    
    std::cout << "Comparing results..." << std::endl;
    for (size_t i=0; i<K; ++i) {
      std::cout << results[i] << " on CPU, " << results2[i] << " on GPU. Relative difference: " << fabs(results[i] - results2[i]) / results[i] << std::endl;
    }
    
    std::cout << "Cleaning up..." << std::endl;
    free(x);
    CUDA_ERRCHK(cudaFree(cuda_x));
    CUDA_ERRCHK(cudaFree(y_blocked));
    CUDA_ERRCHK(cudaFree(cuda_results2));
    
    for (size_t i=0; i<K; ++i) {
      free(y[i]);
    }
    free(y);
    
    free(results);
    free(results2);
    
    return 0;
}