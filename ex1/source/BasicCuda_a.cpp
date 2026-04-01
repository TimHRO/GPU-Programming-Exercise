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
    if (argc > 1) {
        N_provided = atoi(argv[1]);
        N = N_provided;
    }

    for (int i = 0; i < argc; ++i) {
        printf("argv[%d] = \"%s\"\n", i, argv[i]);
    }
    printf("Running with N: %d\n", N);

    double *cuda_array;

    CUDA_ERRCHK(cudaDeviceSynchronize());
    timer.reset();

    CUDA_ERRCHK(cudaMalloc(&cuda_array, N*sizeof(double)));
    CUDA_ERRCHK(cudaFree(cuda_array));
    
    CUDA_ERRCHK(cudaDeviceSynchronize());
    printf("Elapsed: %g\n", timer.get());
  
    return 0;
};