#include "hip/hip_runtime.h"
#include "timer.hpp"
#include <cassert>
#include <iostream>
#include <stdio.h>

#include <algorithm>
#include <vector>

#define HIP_ASSERT(x) (assert((x) == hipSuccess))

#define TILE_DIM 16
#define BLOCK_ROWS 16

// simple inplace transpose kernel using 2d thread indexing
__global__ void transpose(double *A, int N) {
  // path from Exercise 3: 1d indexing:
  // int t_idx = blockIdx.x * blockDim.x + threadIdx.x;
  // int row_idx = t_idx / N;
  // int col_idx = t_idx % N;

  // possible alternative: use 2d indexing (change kernel call around line 75 as
  // well)
  int row_idx = blockIdx.x * blockDim.x + threadIdx.x;
  int col_idx = blockIdx.y * blockDim.y + threadIdx.y;

  if (row_idx < N && col_idx < N && row_idx < col_idx) {
    double Aij = A[row_idx * N + col_idx];
    double Aji = A[col_idx * N + row_idx];
    A[row_idx * N + col_idx] = Aji;
    A[col_idx * N + row_idx] = Aij;
  }
}

// Runs into race conditions for large N
__global__ void transpose_tiled_A(double *A, int N) {

  __shared__ double tile[TILE_DIM][TILE_DIM + 1];

  int x = blockIdx.x * TILE_DIM + threadIdx.x;
  int y = blockIdx.y * TILE_DIM + threadIdx.y;
  // int width = gridDim.x * TILE_DIM;

  for (int j = 0; j < TILE_DIM; j += BLOCK_ROWS)
    tile[threadIdx.y + j][threadIdx.x] = A[(y + j) * N + x];

  __syncthreads();

  x = blockIdx.y * TILE_DIM + threadIdx.x; // transpose block offset
  y = blockIdx.x * TILE_DIM + threadIdx.y;

  for (int j = 0; j < TILE_DIM; j += BLOCK_ROWS)
    A[(y + j) * N + x] = tile[threadIdx.x][threadIdx.y + j];
}

__global__ void transpose_tiled_B(double *A, int N) {
  __shared__ double tile_low[TILE_DIM][TILE_DIM];
  __shared__ double tile_up[TILE_DIM][TILE_DIM];

  // Spliit matrix into upper and lower triangle to avoid
  // race conditions
  // Check if idx is in lower triangle
  // Use transposed idx to work on upper triangle
  // Store in two different shared tiles
  if (blockIdx.y <= blockIdx.x) {
    int x = blockIdx.x * TILE_DIM + threadIdx.x;
    int y = blockIdx.y * TILE_DIM + threadIdx.y;
    int x_t = blockIdx.y * TILE_DIM + threadIdx.x;
    int y_t = blockIdx.x * TILE_DIM + threadIdx.y;

    // Load into upper and lower tile
    for (int j = 0; j < TILE_DIM; j += BLOCK_ROWS) {
      if (x < N && (y + j) < N)
        tile_low[threadIdx.y + j][threadIdx.x] = A[(y + j) * N + x];
      if (x_t < N && (y_t + j) < N)
        tile_up[threadIdx.y + j][threadIdx.x] = A[(y_t + j) * N + x_t];
    }

    __syncthreads();

    // Swap tiles
    for (int j = 0; j < TILE_DIM; j += BLOCK_ROWS) {
      if (x_t < N && (y_t + j) < N)
        A[(y_t + j) * N + x_t] = tile_low[threadIdx.x][threadIdx.y + j];
      if (x < N && (y + j) < N)
        A[(y + j) * N + x] = tile_up[threadIdx.x][threadIdx.y + j];
    }
  }
}

void print_A(double *A, int N) {
  for (int i = 0; i < N; i++) {
    for (int j = 0; j < N; ++j) {
      std::cout << A[i * N + j] << ", ";
    }
    std::cout << std::endl;
  }
}

void run_benchmark(int N) {
  // Allow to enter a new value of N
  double *A, *hip_A;
  Timer timer;

  // Allocate host memory and initialize
  A = (double *)malloc(N * N * sizeof(double));

  for (int i = 0; i < N * N; i++) {
    A[i] = i;
  }

  // if you feel like debugging: ;-)
  // print_A(A, N);

  hipDeviceProp_t devProp;
  HIP_ASSERT(hipGetDeviceProperties(&devProp, 0));
  std::cout << " System minor " << devProp.minor << std::endl;
  std::cout << " System major " << devProp.major << std::endl;
  std::cout << " agent prop name " << devProp.name << std::endl;

  std::cout << "hip Device prop succeeded " << std::endl;

  // Allocate device memory and copy host data over
  HIP_ASSERT(hipMalloc(&hip_A, N * N * sizeof(double)));
  HIP_ASSERT(
      hipMemcpy(hip_A, A, N * N * sizeof(double), hipMemcpyHostToDevice));

  // We repeat the same experiment 'reps' times and store the results
  std::vector<double> timings;
  unsigned int reps = 3;
  for (unsigned int r = 0; r < reps; r++) {

    // Reset timer (with sync beforehand)
    HIP_ASSERT(hipDeviceSynchronize());
    timer.reset();

    // alternative: 2d indexing
    /*
    dim3 threadsPerBlock(16, 16);
    dim3 numBlocks((N + threadsPerBlock.x - 1) / threadsPerBlock.x,
                   (N + threadsPerBlock.y - 1) / threadsPerBlock.y);
    hipLaunchKernelGGL(transpose, numBlocks, threadsPerBlock, 0, 0, hip_A, N);
    */
    dim3 threadsPerBlock(TILE_DIM, BLOCK_ROWS);
    dim3 numBlocks((N + TILE_DIM - 1) / TILE_DIM,
                   (N + TILE_DIM - 1) / TILE_DIM);

    hipLaunchKernelGGL(transpose_tiled_B, numBlocks, threadsPerBlock, 0, 0,
                       hip_A, N);

    // Save the timer value (with sync beforehand)
    HIP_ASSERT(hipDeviceSynchronize());
    timings.push_back(timer.get());
  }

  // To have better measures, we take the median of all our measures
  std::sort(timings.begin(), timings.end());
  double elapsed = timings[reps / 2];

  std::cout << std::endl << "N: " << N << std::endl;
  std::cout << std::endl << "Time for transpose: " << elapsed << std::endl;
  std::cout << "Effective bandwidth: "
            << (2 * N * N * sizeof(double)) / elapsed * 1e-9 << " GB/sec"
            << std::endl;
  std::cout << std::endl;

  // copy data back (implicit synchronization point)
  HIP_ASSERT(
      hipMemcpy(A, hip_A, N * N * sizeof(double), hipMemcpyDeviceToHost));

  // if you feel like debugging: ;-)
  // print_A(A, N);

  // check correctness:
  for (unsigned int row = 0; row < N; ++row)
    for (unsigned int col = 0; col < N; ++col)
      if (A[row * N + col] != col * N + row) {
        std::cerr << "Error at A(" << row << "," << col << "): Expected "
                  << (col * N + row) << ", but got " << A[row * N + col]
                  << std::endl;
        row = N; // to terminate outer loop as well
        break;
      }

  HIP_ASSERT(hipFree(hip_A));
  free(A);

  HIP_ASSERT(hipDeviceReset()); // for HIP leak checker to work
}

int main(int argc, const char **argv) {
  // for (int n = 16; n < 10000; n *= 2)
  //  run_benchmark(n);
  size_t N = 1000;
  if (argc > 1) {
    N = atoi(argv[1]);
  }

  std::cout << "Running with N:" << std::endl;

  run_benchmark(N);

  return EXIT_SUCCESS;
}
