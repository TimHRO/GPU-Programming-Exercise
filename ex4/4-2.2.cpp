#include "cuda_errchk.hpp"
#include <cuda_runtime.h>
#include <stdio.h>
#include <cmath>
#include <iostream>
#include "timer.hpp"


__global__ void dot_product_batch(int N, 
                                  double *x, 
                                  double *y1,
                                  double *y2,
                                  double *y3,
                                  double *y4,
                                  double *y5,
                                  double *y6,
                                  double *y7,
                                  double *y8,
                                  double *result) {
    
    const int batch_size = 8;
    double thread_result[8] = {0.0};

    extern __shared__ double shared_result[];
    
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += blockDim.x * gridDim.x) {
        double x_val = x[i];
        
        // Unroll batch loop for performance
        
        thread_result[0] += x_val * y1[i];
        thread_result[1] += x_val * y2[i];
        thread_result[2] += x_val * y3[i];
        thread_result[3] += x_val * y4[i];
        thread_result[4] += x_val * y5[i];
        thread_result[5] += x_val * y6[i];
        thread_result[6] += x_val * y7[i];
        thread_result[7] += x_val * y8[i];
    }

    __syncthreads();

    for(int i=0; i<batch_size; i++){
      shared_result[i*blockDim.x + threadIdx.x] = thread_result[i];
    }

    __syncthreads();

    for(int stride=blockDim.x/2; stride>0; stride/=2){
      if(threadIdx.x < stride){
        for(int i=0; i<batch_size; i++){
          shared_result[i*blockDim.x + threadIdx.x] += shared_result[i*blockDim.x + threadIdx.x + stride];
        }
      }
      __syncthreads();
    }

    
    if(threadIdx.x==0){
      for(int i=0; i<batch_size; i++){
        atomicAdd(&result[i], shared_result[i*blockDim.x]);
      }
    }
}

void dot_product(int N, int num_vec, double* x, double** y, double* result){
  const int batch_size = 8;
  const int block_size = 256;
  const int grid_size = 256;
  size_t shared_size = sizeof(double) * block_size *batch_size;

  for(int i=0; i<num_vec; i+=8){
    dot_product_batch<<<grid_size,block_size,shared_size>>>(N, x, y[i], y[i+1], y[i+2], y[i+3], y[i+4], y[i+5], y[i+6], y[i+7], result+i);
  }
  CUDA_ERRCHK(cudaDeviceSynchronize());
}

int main(int argc, const char** argv)
{
    
    size_t N = 10000000;
    size_t K = 32;

    // Parse command line arguments
    size_t N_provided = 0;

    if (argc > 1){
        N_provided = atoi(argv[1]);
    }
    if (N_provided > 0){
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
    
    double **cuda_y = (double**)malloc(sizeof(double*) * K);  // storing CUDA pointers on host!
    for (size_t i=0; i<K; ++i) {
        CUDA_ERRCHK(cudaMalloc( (void **)(&cuda_y[i]), sizeof(double)*N));
    }
    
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
        CUDA_ERRCHK(cudaMemcpy(cuda_y[i], y[i], sizeof(double)*N, cudaMemcpyHostToDevice));
    }
    
    CUDA_ERRCHK(cudaMemset(cuda_results2, 0, sizeof(double) * K));
    
    
    std::cout << "Running batched dot products..." << std::endl;
    for(int r=0; r<=2; r++){
      dot_product(N, K, cuda_x, cuda_y, cuda_results2);
    }

    CUDA_ERRCHK(cudaMemset(cuda_results2, 0, K*sizeof(double)));

    Timer timer;
    CUDA_ERRCHK(cudaDeviceSynchronize());
    timer.reset();
    
    dot_product(N, K, cuda_x, cuda_y, cuda_results2);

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
    CUDA_ERRCHK(cudaFree(cuda_results2));
    
    for (size_t i=0; i<K; ++i) {
      free(y[i]);
      CUDA_ERRCHK(cudaFree(cuda_y[i]));
    }
    free(y);
    free(cuda_y);
    
    free(results);
    free(results2);
    
    return 0;
}