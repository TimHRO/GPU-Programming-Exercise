#include "timer.hpp"
#include "cuda_errchk.hpp"
#include <iostream>
#include <cmath> // fabs
#include <stdio.h>
#include <vector>
#include <cublas_v2.h>
 

// Kernel: compute one dot product per block
__global__ void batchedDotProduct(double** d_A, double** d_B, double* d_C, int N) {
    extern __shared__ double sdata[];
    int tid = threadIdx.x;
    int idx = blockIdx.x;
    double* A = d_A[idx];
    double* B = d_B[idx];
 
    double sum = 0.0;
    for (int i = tid; i < N; i += blockDim.x)
        sum += A[i] * B[i];
 
    sdata[tid] = sum;
    __syncthreads();
 
    // Reduction within block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s)
            sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
 
    // Write result
    if (tid == 0)
        d_C[idx] = sdata[0];
}

int main(int argc, const char **argv) {
 
    int N;
    if(argc>0){
      N = atoi(argv[1]);
    }
    else{
      N = 10000000;
    }

    std::cout << "Running with N=" << N << std::endl;
    const int batchSize = 8;   // number of vector pairs
    const int threads = 256;   // threads per block
 
    // Host arrays
    double* h_A[batchSize];
    double* h_B[batchSize];
    double* h_C = new double[batchSize];
 
    // Device arrays
    double** d_A;
    double** d_B;
    double* d_C;
 
    CUDA_ERRCHK(cudaMalloc(&d_A, batchSize * sizeof(double*)));
    CUDA_ERRCHK(cudaMalloc(&d_B, batchSize * sizeof(double*)));
    CUDA_ERRCHK(cudaMalloc(&d_C, batchSize * sizeof(double)));
 
    // Allocate and initialize each vector separately
    for (int i = 0; i < batchSize; ++i) {
        // Host allocation
        h_A[i] = new double[N];
        h_B[i] = new double[N];
 
        for (int j = 0; j < N; ++j) {
            h_A[i][j] = 1.0;
            h_B[i][j] = 2.0;
        }
 
        // Device allocation for each vector
        double* dAi;
        double* dBi;
        CUDA_ERRCHK(cudaMalloc(&dAi, N * sizeof(double)));
        CUDA_ERRCHK(cudaMalloc(&dBi, N * sizeof(double)));
 
        // Copy to device
        CUDA_ERRCHK(cudaMemcpy(dAi, h_A[i], N * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_ERRCHK(cudaMemcpy(dBi, h_B[i], N * sizeof(double), cudaMemcpyHostToDevice));
 
        // Copy device pointers into device arrays
        CUDA_ERRCHK(cudaMemcpy(&d_A[i], &dAi, sizeof(double*), cudaMemcpyHostToDevice));
        CUDA_ERRCHK(cudaMemcpy(&d_B[i], &dBi, sizeof(double*), cudaMemcpyHostToDevice));
    }
 
  Timer timer;

  int num_runs = 7;
  std::vector<double> times;
  times.reserve(num_runs);
  double average_time;

  for(int i=0; i<num_runs; i++){
    
    size_t sharedMem = threads * sizeof(double);
    
  
    CUDA_ERRCHK(cudaDeviceSynchronize());
    timer.reset();

    batchedDotProduct<<<batchSize, threads, sharedMem>>>(d_A, d_B, d_C, N);

    CUDA_ERRCHK(cudaDeviceSynchronize());
    double elapsed = timer.get();
    std::cout <<elapsed << std::endl;
    times.push_back(elapsed);

    // Copy results back
    CUDA_ERRCHK(cudaMemcpy(h_C, d_C, batchSize * sizeof(double), cudaMemcpyDeviceToHost));
 
    // Print results
    std::cout << "Batched dot product results:\n";
    for (int i = 0; i < batchSize; ++i) {
        std::cout << "Dot[" << i << "] = " << h_C[i] << std::endl;
    }
  }

  for(int i=num_runs-1; i>0; i--){
    average_time += times[i];
  }

  average_time /= (num_runs - 1);

  std::cout << std::endl << "Kernel time: " << average_time << std::endl;

  // Cleanup
  for (int i = 0; i < batchSize; ++i) {
      double* dAi;
      double* dBi;
      CUDA_ERRCHK(cudaMemcpy(&dAi, &d_A[i], sizeof(double*), cudaMemcpyDeviceToHost));
      CUDA_ERRCHK(cudaMemcpy(&dBi, &d_B[i], sizeof(double*), cudaMemcpyDeviceToHost));
      CUDA_ERRCHK(cudaFree(dAi));
      CUDA_ERRCHK(cudaFree(dBi));
      delete[] h_A[i];
      delete[] h_B[i];
  }
  CUDA_ERRCHK(cudaFree(d_A));
  CUDA_ERRCHK(cudaFree(d_B));
  CUDA_ERRCHK(cudaFree(d_C));
  delete[] h_C;
 
  std::cout << "Done.\n";
  
  CUDA_ERRCHK(cudaDeviceReset());  // for leak check to work for CUDA buffers

 
  return EXIT_SUCCESS;
}