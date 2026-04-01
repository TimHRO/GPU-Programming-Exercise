#include "timer.hpp"
#include "cuda_errchk.hpp"
#include <iostream>
#include <cmath> // fabs
#include <stdio.h>
#include <vector>
#include <cublas_v2.h>
 
 
struct vector_norms{
    double sum;
    double norm1;
    double norm2_squared;
    int zeros;
};

void print_vector_norms(vector_norms stats) {
    printf("sum: %f\n", stats.sum);
    printf("1-norm: %f\n", stats.norm1);
    printf("squared 2-norm: %f\n", stats.norm2_squared);
    printf("zero count: %d\n", stats.zeros);
}

// Function to compute dot product <x,x> using cuBLAS
double cublas_dot_product(int N, double *d_x) {
    cublasHandle_t handle;
    double result = 0.0;
    
    // Create cuBLAS handle
    cublasStatus_t status = cublasCreate(&handle);
    if (status != CUBLAS_STATUS_SUCCESS) {
        printf("cuBLAS initialization failed\n");
        return -1.0;
    }
    
    // Compute dot product: x ⋅ x = <x,x> = ||x||₂²
    status = cublasDdot(handle, N, d_x, 1, d_x, 1, &result);
    
    if (status != CUBLAS_STATUS_SUCCESS) {
        printf("cuBLAS dot product failed\n");
        cublasDestroy(handle);
        return -1.0;
    }
    
    // Cleanup
    cublasDestroy(handle);
    return result;
}

__global__ void cuda_shared_kernel(int N, double *x, vector_norms *result)
{
  __shared__ double shared_sum[256];
  __shared__ double shared_norm1[256];
  __shared__ double shared_norm2_squared[256];
  __shared__ int shared_zeros[256];

  double t_sum = 0.0;
  double t_norm1 = 0.0;
  double t_norm2 = 0.0;
  int t_zeros = 0;

  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += blockDim.x * gridDim.x) {
    double val = x[i];
    t_sum += val;
    t_norm1 += fabs(val);
    t_norm2 += val*val;
    t_zeros += (val==0) ? 1 : 0;
  }
 
  shared_sum[threadIdx.x] = t_sum;
  shared_norm1[threadIdx.x] = t_norm1;
  shared_norm2_squared[threadIdx.x] = t_norm2;
  shared_zeros[threadIdx.x] = t_zeros;

  for (int k = blockDim.x / 2; k > 0; k /= 2) {
    __syncthreads();
    if (threadIdx.x < k) {
      shared_sum[threadIdx.x] += shared_sum[threadIdx.x + k];
      shared_norm1[threadIdx.x] += shared_norm1[threadIdx.x + k];
      shared_norm2_squared[threadIdx.x] += shared_norm2_squared[threadIdx.x + k];
      shared_zeros[threadIdx.x] += shared_zeros[threadIdx.x + k];
    }
  }

  __syncthreads();
 
  if (threadIdx.x == 0){
     atomicAdd(&(result->sum), shared_sum[0]);
     atomicAdd(&(result->norm1), shared_norm1[0]);
     atomicAdd(&(result->norm2_squared), shared_norm2_squared[0]);
     atomicAdd(&(result->zeros), shared_zeros[0]);
  }
}

__global__ void cuda_shuffle_kernel(int N, double* x, vector_norms* result){

  double t_sum = 0.0;
  double t_norm1 = 0.0;
  double t_norm2 = 0.0;
  int t_zeros = 0;

  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += blockDim.x * gridDim.x) {
    double val = x[i];
    t_sum += val;
    t_norm1 += fabs(val);
    t_norm2 += val*val;
    t_zeros += (val==0) ? 1 : 0;
  }

  for(int i=16; i>0; i/=2){
    t_sum += __shfl_down_sync(0xffffffff, t_sum,i);
    t_norm1 += __shfl_down_sync(0xffffffff, t_norm1, i);
    t_norm2 += __shfl_down_sync(0xffffffff, t_norm2, i);
    t_zeros += __shfl_down_sync(0xffffffff, t_zeros, i);
  }

  if ((threadIdx.x % 32) == 0){
     atomicAdd(&(result->sum), t_sum);
     atomicAdd(&(result->norm1), t_norm1);
     atomicAdd(&(result->norm2_squared), t_norm2);
     atomicAdd(&(result->zeros), t_zeros);
  }
}

__global__ void cuda_shuffle_1_kernel(int N, double* x, vector_norms* result){
int idx = blockIdx.x * blockDim.x + threadIdx.x;
  
  double val = (idx>N) ? x[idx] : 0.0;
  double t_sum = val;
  double t_norm1 = fabs(val);
  double t_norm2 = val*val;
  // extra condition to avoid counting out of bounds
  double t_zeros = (idx<N && val==0) ? 1 : 0;
  
  for(int i=16; i>0; i/=2){
      t_sum += __shfl_down_sync(0xffffffff, t_sum,i);
      t_norm1 += __shfl_down_sync(0xffffffff, t_norm1, i);
      t_norm2 += __shfl_down_sync(0xffffffff, t_norm2, i);
      t_zeros += __shfl_down_sync(0xffffffff, t_zeros, i);
  }

  if ((threadIdx.x % 32) == 0){
      atomicAdd(&(result->sum), t_sum);
      atomicAdd(&(result->norm1), t_norm1);
      atomicAdd(&(result->norm2_squared), t_norm2);
      atomicAdd(&(result->zeros), t_zeros);
  }

}
 
 
 
/** Solve a system with `points_per_direction * points_per_direction` unknowns
 */
int main(int argc, const char **argv) {
 
  //default N
  int N = 1000000;

  // Parse command line arguments
  int N_provided = 0;
  if (argc > 0)
      N_provided = atoi(argv[1]);
  if (N_provided >= 0)
      N = N_provided;

  printf("Running with N: %d\n", N);
  
  //
  // Allocate and initialize arrays on CPU
  //
  double *x = (double *)malloc(sizeof(double) * N);
  vector_norms results = {0.0, 0.0, 0.0, 0};
 
  std::fill(x, x + N, 1);
 
  Timer timer;

  int num_runs = 7;
  std::vector<double> times;
  times.reserve(num_runs);
  double average_time;

  for(int i=0; i<num_runs; i++){
    //
    // Allocate and initialize arrays on GPU
    //
    double *cuda_x;
    vector_norms *cuda_results;
  
    CUDA_ERRCHK(cudaMalloc(&cuda_x, sizeof(double) * N));
    CUDA_ERRCHK(cudaMalloc(&cuda_results, sizeof(vector_norms)));
  
    CUDA_ERRCHK(cudaMemcpy(cuda_x, x, sizeof(double) * N, cudaMemcpyHostToDevice));
    CUDA_ERRCHK(cudaMemcpy(cuda_results, &results, sizeof(vector_norms), cudaMemcpyHostToDevice));
  
    CUDA_ERRCHK(cudaDeviceSynchronize());
    timer.reset();

    int block_size = 256;
    int num_blocks = 256;
    //int num_blocks = (N + block_size -1)/block_size;
    
    cuda_shared_kernel<<<num_blocks, block_size>>>(N, cuda_x, cuda_results);
  
    //double dot = cublas_dot_product(N, cuda_x);
    //dot = cublas_dot_product(N, cuda_x);
    //dot = cublas_dot_product(N, cuda_x);
    //dot = cublas_dot_product(N, cuda_x);
    //dot = cublas_dot_product(N, cuda_x);
    //dot = cublas_dot_product(N, cuda_x);
    //dot = cublas_dot_product(N, cuda_x);
    //dot = cublas_dot_product(N, cuda_x);
    //double dot = cublas_dot_product(N, cuda_x);
    //double dot = cublas_dot_product(N, cuda_x);
    //double dot = cublas_dot_product(N, cuda_x);

    CUDA_ERRCHK(cudaDeviceSynchronize());
    double elapsed = timer.get();
    std::cout <<elapsed << std::endl;
    times.push_back(elapsed);
    
    CUDA_ERRCHK(cudaMemcpy(&results, cuda_results, sizeof(vector_norms), cudaMemcpyDeviceToHost));
 
    print_vector_norms(results);
 
    //
    // Clean up
    // Set results back to zero
    results = {0.0, 0.0, 0};
    CUDA_ERRCHK(cudaFree(cuda_x));
    CUDA_ERRCHK(cudaFree(cuda_results));
  }

  for(int i=num_runs-1; i>0; i--){
    average_time += times[i];
  }

  average_time /= (num_runs - 1);

  std::cout << std::endl << "Kernel time: " << average_time << std::endl;

  CUDA_ERRCHK(cudaDeviceReset());  // for leak check to work for CUDA buffers

  free(x);
 
  return EXIT_SUCCESS;
}