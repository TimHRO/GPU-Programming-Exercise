#include "cuda_errchk.hpp"
#include "timer.hpp"
#include <algorithm>
#include <cmath>
#include <cuda_runtime.h>
#include <iostream>
#include <vector>

__global__ void vec_add(const double *x, const double *y, double *result,
                        int N) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N) {
    result[i] = x[i] + y[i];
  }
}

int main(int argc, char **argv) {
  int N = 100000;
  if (argc > 1) {
    N = atoi(argv[1]);
  }

  std::cout << "Running with N:" << N << std::endl;

  std::vector<double> x(N);
  std::vector<double> y(N);
  std::vector<double> result(N);

  double *cuda_x;
  double *cuda_y;
  double *cuda_result;

  CUDA_ERRCHK(cudaMalloc((void **)(&cuda_x), sizeof(double) * N));
  CUDA_ERRCHK(cudaMalloc((void **)(&cuda_y), sizeof(double) * N));
  CUDA_ERRCHK(cudaMalloc((void **)(&cuda_result), sizeof(double) * N));

  for (size_t j = 0; j < N; ++j) {
    x[j] = 1;
    y[j] = 2;
  }

  CUDA_ERRCHK(
      cudaMemcpy(cuda_x, x.data(), sizeof(double) * N, cudaMemcpyHostToDevice));
  CUDA_ERRCHK(
      cudaMemcpy(cuda_y, y.data(), sizeof(double) * N, cudaMemcpyHostToDevice));

  Timer timer;

  int num_runs = 7;
  std::vector<double> times;
  times.reserve(num_runs);
  double average_time = 0;

  int threads = 256;
  int blocks = (N + threads - 1) / threads;

  for (int i = 0; i < num_runs; i++) {
    CUDA_ERRCHK(cudaDeviceSynchronize());
    timer.reset();

    vec_add<<<blocks, threads>>>(cuda_x, cuda_y, cuda_result, N);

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

  CUDA_ERRCHK(cudaMemcpy(result.data(), cuda_result, sizeof(double) * N,
                         cudaMemcpyDeviceToHost));

  std::cout << "First values of result: ";
  for (int i = 0; i < 5; i++) {
    std::cout << result[i] << " ";
  }
  std::cout << std::endl;

  CUDA_ERRCHK(cudaFree(cuda_x));
  CUDA_ERRCHK(cudaFree(cuda_y));
  CUDA_ERRCHK(cudaFree(cuda_result));

  return 0;
}
