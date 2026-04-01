#include <cstdlib>
#include <stdio.h>
#include "timer.hpp"
#include "cuda_errchk.hpp"

__global__ 
void init_arrays(double* x, double* y, int N)
{

    for (int i = blockIdx.x*blockDim.x + threadIdx.x; // blockIdx.x*blockDim.x + threadIdx.x returns the global thread index
           i < N;
           i += gridDim.x * blockDim.x)             // gridDim.x * blockDim.x is the total number of threads
    {
        x[i] = i;
        y[i] = N - 1 - i;
    }

}
__global__
void add_vectors(double* x, double* y, double* z, int N)
{
    
    for (int i = blockIdx.x*blockDim.x + threadIdx.x; // blockIdx.x*blockDim.x + threadIdx.x returns the global thread index
           i < N;
           i += gridDim.x * blockDim.x)             // gridDim.x * blockDim.x is the total number of threads
    {
        z[i] = x[i] + y[i];
    }
}

int main(int argc, const char **argv)
{
    Timer timer;

    //default N
    int N = 100000;

    // Parse command line arguments
    int N_provided = 0;
    if (argc > 1)
        N_provided = atoi(argv[1]);
    if (N_provided > 0)
        N = N_provided;

    printf("Running with N: %d\n", N);

    double *d_x, *d_y, *d_z;


    CUDA_ERRCHK(cudaMalloc(&d_x, N*sizeof(double)));
    CUDA_ERRCHK(cudaMalloc(&d_y, N*sizeof(double)));
    CUDA_ERRCHK(cudaMalloc(&d_z, N*sizeof(double)));
    
    init_arrays<<<256,256>>>(d_x, d_y, N);

    for(int i=0; i<5; i++){

        CUDA_ERRCHK(cudaDeviceSynchronize());
        timer.reset();
        add_vectors<<<1024,1024>>>(d_x, d_y, d_z, N);

        CUDA_ERRCHK(cudaDeviceSynchronize());
        printf("Elapsed: %g\n", timer.get());
    }

    CUDA_ERRCHK(cudaFree(d_x));
    CUDA_ERRCHK(cudaFree(d_y));

    CUDA_ERRCHK(cudaDeviceReset());  // for leak check to work for CUDA buffers
  
    return EXIT_SUCCESS;
};