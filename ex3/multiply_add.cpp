#include <ostream>
#include <stdio.h>
#include <iostream>
#include <vector>
#include "timer.hpp"
#include "cuda_errchk.hpp"

__global__ void dp_fma(double *result, long N){
    double a = 1.0;
    double b = 2.0;
    double c = 3.0;
    for(int i=0; i<N; i++){
        a = fma(b,c,a);
    }

    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    // only one thead writes
    if (tid==0){
        *result = a;
    }
}


__global__ void overheat(long N){
    for(int i=0; i<N; i++){
        asm volatile("");
    }
}


int main(int argc, const char **argv)
{
    Timer timer;

    long fma_per_thread = 1000000;
    int num_runs = 7;
    std::vector<double> times;
    std::vector<double> overhead;
    times.reserve(num_runs);
    overhead.reserve(num_runs);
    double average_time = 0.0;

    //int* d_x;

    //CUDA_ERRCHK(cudaMalloc(&d_x, sizeof(int)));

    for(int i=0; i<num_runs; i++){
        double* d_x;

        CUDA_ERRCHK(cudaMalloc(&d_x, sizeof(double)));
        
        CUDA_ERRCHK(cudaDeviceSynchronize());
        timer.reset();
        
        dp_fma<<<256,256>>>(d_x, fma_per_thread);

        CUDA_ERRCHK(cudaDeviceSynchronize());
        double elapsed = timer.get();
        std::cout <<elapsed << std::endl;
        times.push_back(elapsed);

        timer.reset();
        
        overheat<<<256,256>>>(fma_per_thread);

        CUDA_ERRCHK(cudaDeviceSynchronize());
        elapsed = timer.get();
        std::cout <<elapsed << std::endl;
        overhead.push_back(elapsed);
        CUDA_ERRCHK(cudaFree(d_x));
    }

    //CUDA_ERRCHK(cudaFree(d_x));

    for(int i=num_runs-1; i>0; i--){
        average_time += times[i];
        average_time -= overhead[i];
    }

    average_time /= (num_runs - 1);

    std::cout << std::endl << "Gflops per second " << 2 * fma_per_thread * 256 * 256 / average_time / 1e9 << std::endl;

    CUDA_ERRCHK(cudaDeviceReset());  // for leak check to work for CUDA buffers
  
    return EXIT_SUCCESS;
};