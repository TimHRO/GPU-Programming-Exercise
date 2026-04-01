#include "cuda_errchk.hpp"
#include "timer.hpp"
#include <cstdlib>
#include <numeric>
#include <stdio.h>

__global__ void partial_dot(const double *a, const double *b,
                            double *partial_result, int n) {
  __shared__ double shared_memory[256];

  int global_indx = blockIdx.x * blockDim.x + threadIdx.x;
  shared_memory[threadIdx.x] = 0.0;

  if (global_indx < n) {
    // change for standart dot
    double xp = a[global_indx] + b[global_indx];
    double xm = a[global_indx] - b[global_indx];
    shared_memory[threadIdx.x] = xp * xm;
  }

  for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
    __syncthreads();
    if (threadIdx.x < stride)
      shared_memory[threadIdx.x] += shared_memory[threadIdx.x + stride];
  }

  if (threadIdx.x == 0) {
    partial_result[blockIdx.x] = shared_memory[0];
  }
}

__global__ void sum_partial(const double *block_result, double *total_result,
                            int num_blocks) {
  __shared__ double shared_memory[256];

  shared_memory[threadIdx.x] = 0.0;
  __syncthreads();

  for (int i = threadIdx.x; i < num_blocks; i += blockDim.x) {
    shared_memory[threadIdx.x] += block_result[i];
  }
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
    __syncthreads();
    if (threadIdx.x < stride) {
      shared_memory[threadIdx.x] += shared_memory[threadIdx.x + stride];
    }
  }

  if (threadIdx.x == 0) {
    *total_result = shared_memory[0];
  }
}

int main(int argc, const char **argv) {
  Timer timer;

  // default N
  int N = 100000;

  // Parse command line arguments
  int N_provided = 0;
  if (argc > 1)
    N_provided = atoi(argv[1]);
  if (N_provided > 0)
    N = N_provided;

  printf("Running with N: %d\n", N);

  double *x, *y;
  x = (double *)malloc(N * sizeof(double));
  y = (double *)malloc(N * sizeof(double));

  for (int i = 0; i < N; i++) {
    // x[i] = double(i);
    // y[i] = double(N-i-1);
    x[i] = 2;
    y[i] = 1;
  }

  double *d_x, *d_y;

  double *d_block_result, *d_total_result;
  double final_result;

  CUDA_ERRCHK(cudaMalloc(&d_x, N * sizeof(double)));
  CUDA_ERRCHK(cudaMalloc(&d_y, N * sizeof(double)));

  // CUDA_ERRCHK(cudaDeviceSynchronize());

  CUDA_ERRCHK(cudaMemcpy(d_x, x, N * sizeof(double), cudaMemcpyHostToDevice));
  CUDA_ERRCHK(cudaMemcpy(d_y, y, N * sizeof(double), cudaMemcpyHostToDevice));

  // printf("Starting first kernel...\n");

  int threads_per_block = 256;
  int num_blocks = (N + threads_per_block - 1) / threads_per_block;

  CUDA_ERRCHK(cudaMalloc(&d_block_result, num_blocks * sizeof(double)));
  CUDA_ERRCHK(cudaMalloc(&d_total_result, threads_per_block * sizeof(double)));

  // warm up
  partial_dot<<<num_blocks, threads_per_block>>>(d_x, d_y, d_block_result, N);
  CUDA_ERRCHK(cudaDeviceSynchronize());
  sum_partial<<<1, 256>>>(d_block_result, d_total_result, num_blocks);

  CUDA_ERRCHK(cudaDeviceSynchronize());
  timer.reset();

  partial_dot<<<num_blocks, threads_per_block>>>(d_x, d_y, d_block_result, N);

  CUDA_ERRCHK(cudaDeviceSynchronize());

  // printf("Starting second kernel...\n");
  sum_partial<<<1, 256>>>(d_block_result, d_total_result, num_blocks);

  CUDA_ERRCHK(cudaMemcpy(&final_result, d_total_result, sizeof(double),
                         cudaMemcpyDeviceToHost));
  CUDA_ERRCHK(cudaDeviceSynchronize());

  printf("Elapsed: %g\n", timer.get());
  printf("Result: %f\n", final_result);

  CUDA_ERRCHK(cudaFree(d_x));
  CUDA_ERRCHK(cudaFree(d_y));
  CUDA_ERRCHK(cudaFree(d_block_result));
  CUDA_ERRCHK(cudaFree(d_total_result));

  CUDA_ERRCHK(cudaDeviceReset()); // for leak check to work for CUDA buffers

  return EXIT_SUCCESS;
};