#include <stdio.h>
#include "timer.hpp"
#include "cuda_errchk.hpp"

 
__global__
void saxpy(int N, double a, double *x, double *y)
{
  // Assign one thread for each of the first 256x256 entries.
  // Then increment index until the full vector is processed
  for (int i = blockIdx.x*blockDim.x + threadIdx.x; // blockIdx.x*blockDim.x + threadIdx.x returns the global thread index
           i < N;
           i += gridDim.x * blockDim.x)             // gridDim.x * blockDim.x is the total number of threads
  {
    y[i] = a*x[i] + y[i];
  }
}
 
int main(int argc, const char **argv)
{
  Timer timer;
  int N = 100000;
 
  // Parse command line parameter (if provided)
  int N_provided = 0;
  if (argc > 1)
    N_provided = atoi(argv[1]);
  if (N_provided > 0)
    N = N_provided;
 
  printf("N: %d\n", N);
 
 
  // Allocate host memory and initialize
  double *x, *y;
  x = (double*)malloc(N*sizeof(double));
  y = (double*)malloc(N*sizeof(double));
 
  for (int i = 0; i < N; i++) {
    x[i] = 1.0f;
    y[i] = 2.0f;
  }
 
  // Allocate device memory and copy host data over
  double *d_x, *d_y;
  CUDA_ERRCHK(cudaMalloc(&d_x, N*sizeof(double)));
  CUDA_ERRCHK(cudaMalloc(&d_y, N*sizeof(double)));
 
  CUDA_ERRCHK(cudaMemcpy(d_x, x, N*sizeof(double), cudaMemcpyHostToDevice));
  CUDA_ERRCHK(cudaMemcpy(d_y, y, N*sizeof(double), cudaMemcpyHostToDevice));
 
  // wait for previous operations to finish, then start timings
  CUDA_ERRCHK(cudaDeviceSynchronize());
  timer.reset();
 
  // Perform SAXPY on 1M elements
  saxpy<<<256, 256>>>(N, 2.0f, d_x, d_y);
 
  // Wait for kernel to finish, then print elapsed time.
  // cudaDeviceSynchronize() is important, because CUDA kernel launches are asynchronous.
  // Without cudaDeviceSynchronize(), you will measure only the kernel invocation time.
  // cudaDeviceSynchronize() only returns after all previously launched kernels have completed.
  CUDA_ERRCHK(cudaDeviceSynchronize());
  printf("Elapsed: %g\n", timer.get());
 
  // copy data back (implicit synchronization point)
  CUDA_ERRCHK(cudaMemcpy(y, d_y, N*sizeof(double), cudaMemcpyDeviceToHost));
 
  // Numerical error check:
  double maxError = 0.0f;
  for (int i = 0; i < N; i++)
    maxError = max(maxError, abs(y[i]-4.0f));
  printf("Max error: %f\n", maxError);
 
  // tidy up host and device memory
  CUDA_ERRCHK(cudaFree(d_x));
  CUDA_ERRCHK(cudaFree(d_y));
  free(x);
  free(y);
 
  CUDA_ERRCHK(cudaDeviceReset());  // for leak check to work for CUDA buffers
  return EXIT_SUCCESS;
}