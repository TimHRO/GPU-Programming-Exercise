#include <cstdlib>
#include <stdio.h>
#include "timer.hpp"
#include "cuda_errchk.hpp"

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

    
    
    timer.reset();

    double *x, *y;
    x = (double*)malloc(N*sizeof(double));
    y = (double*)malloc(N*sizeof(double));

    for(int i=0; i<N; i++){
        x[i] = double(i);
        y[i] = double(N-i-1);
    }

    double *d_x, *d_y;


    CUDA_ERRCHK(cudaMalloc(&d_x, N*sizeof(double)));
    CUDA_ERRCHK(cudaMalloc(&d_y, N*sizeof(double)));
    
    
    //CUDA_ERRCHK(cudaDeviceSynchronize());
    for (int i=0; i<N; i++)
    {
        CUDA_ERRCHK(cudaMemcpy(d_x + i, x + i, sizeof(double), cudaMemcpyHostToDevice));
        CUDA_ERRCHK(cudaMemcpy(d_y + i, y + i, sizeof(double), cudaMemcpyHostToDevice));
    }

    CUDA_ERRCHK(cudaDeviceSynchronize());
    printf("Elapsed: %g\n", timer.get());

    CUDA_ERRCHK(cudaFree(d_x));
    CUDA_ERRCHK(cudaFree(d_y));

    CUDA_ERRCHK(cudaDeviceReset());  // for leak check to work for CUDA buffers
  
    return EXIT_SUCCESS;
};