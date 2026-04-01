#include "cuda_errchk.hpp"
#include "timer.hpp"
#include <algorithm>
#include <cmath>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <iostream>
#include <numeric>
#include <stdio.h>
#include <vector>

int main(int argc, char **argv) {
  int N = 100000;
  if (argc > 1) {
    N = atoi(argv[1]);
  }
  const size_t K = 1;
  std::cout << "Running with N:" << N << std::endl;

  //
  // Initialize CUBLAS:
  //
  std::cout << "Init CUBLAS..." << std::endl;
  cublasHandle_t h;
  cublasCreate(&h);

  //
  // allocate host memory:
  //
  std::cout << "Allocating host arrays..." << std::endl;
  double *x = (double *)malloc(sizeof(double) * N);
  double **y = (double **)malloc(sizeof(double *) * K);
  for (size_t i = 0; i < K; ++i) {
    y[i] = (double *)malloc(sizeof(double) * N);
  }
  double *results = (double *)malloc(sizeof(double) * K);
  double *results2 = (double *)malloc(sizeof(double) * K);

  //
  // allocate device memory
  //
  std::cout << "Allocating CUDA arrays..." << std::endl;
  double *cuda_x;
  CUDA_ERRCHK(cudaMalloc((void **)(&cuda_x), sizeof(double) * N));
  double **cuda_y =
      (double **)malloc(sizeof(double *) * K); // storing CUDA pointers on host!
  for (size_t i = 0; i < K; ++i) {
    CUDA_ERRCHK(cudaMalloc((void **)(&cuda_y[i]), sizeof(double) * N));
  }

  //
  // fill host arrays with values
  //
  for (size_t j = 0; j < N; ++j) {
    x[j] = 1;
  }
  for (size_t i = 0; i < K; ++i) {
    for (size_t j = 0; j < N; ++j) {
      y[i][j] = 2;
    }
  }

  //
  // Reference calculation on CPU:
  //
  for (size_t i = 0; i < K; ++i) {
    results[i] = 0;
    results2[i] = 0;
    for (size_t j = 0; j < N; ++j) {
      results[i] += x[j] * y[i][j];
    }
  }

  //
  // Copy data to GPU
  //
  std::cout << "Copying data to GPU..." << std::endl;
  CUDA_ERRCHK(
      cudaMemcpy(cuda_x, x, sizeof(double) * N, cudaMemcpyHostToDevice));
  for (size_t i = 0; i < K; ++i) {
    CUDA_ERRCHK(cudaMemcpy(cuda_y[i], y[i], sizeof(double) * N,
                           cudaMemcpyHostToDevice));
  }

  //
  // Let CUBLAS do the work:
  //

  Timer timer;

  int num_runs = 7;
  std::vector<double> times;
  times.reserve(num_runs);
  double average_time;

  for (int i = 0; i < num_runs; i++) {

    CUDA_ERRCHK(cudaDeviceSynchronize());
    timer.reset();

    std::cout << "Running dot products with CUBLAS..." << std::endl;
    for (size_t i = 0; i < K; ++i) {
      cublasDdot(h, N, cuda_x, 1, cuda_y[i], 1, results2 + i);
    }

    CUDA_ERRCHK(cudaDeviceSynchronize());
    double elapsed = timer.get();
    std::cout << elapsed << std::endl;
    times.push_back(elapsed);
  }

  for (int i = num_runs - 1; i > 0; i--) {
    average_time += times[i];
  }

  average_time /= (num_runs - 1);

  std::cout << std::endl << "\nKernel time: " << average_time << std::endl;
  //
  // Compare results
  //
  std::cout << "Copying results back to host..." << std::endl;
  for (size_t i = 0; i < K; ++i) {
    std::cout << results[i] << " on CPU, " << results2[i]
              << " on GPU. Relative difference: "
              << fabs(results[i] - results2[i]) / results[i] << std::endl;
  }

  //
  // Clean up:
  //
  std::cout << "Cleaning up..." << std::endl;
  free(x);
  CUDA_ERRCHK(cudaFree(cuda_x));

  for (size_t i = 0; i < K; ++i) {
    free(y[i]);
    CUDA_ERRCHK(cudaFree(cuda_y[i]));
  }
  free(y);
  free(cuda_y);

  free(results);
  free(results2);

  cublasDestroy(h);
  return 0;
}