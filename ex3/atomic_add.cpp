#include <ostream>
#include <stdio.h>
#include <iostream>
#include <vector>
#include "timer.hpp"
#include "cuda_errchk.hpp"

__global__ void atomic_add(float *count, long N){
    for(int i=0; i<N; i++){
        atomicAdd(count,1);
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

    long adds_per_thread = 10000;
    int num_runs = 7;
    std::vector<double> times;
    std::vector<double> overhead;
    times.reserve(num_runs);
    overhead.reserve(num_runs);
    double average_time = 0.0;

    //int* d_x;

    //CUDA_ERRCHK(cudaMalloc(&d_x, sizeof(int)));

    for(int i=0; i<num_runs; i++){
        float* d_x;

        CUDA_ERRCHK(cudaMalloc(&d_x, sizeof(float)));
        
        CUDA_ERRCHK(cudaDeviceSynchronize());
        timer.reset();
        
        atomic_add<<<256,256>>>(d_x, adds_per_thread);

        CUDA_ERRCHK(cudaDeviceSynchronize());
        double elapsed = timer.get();
        std::cout <<elapsed << std::endl;
        times.push_back(elapsed);

        timer.reset();
        
        overheat<<<256,256>>>(adds_per_thread);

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

    std::cout << std::endl << "Atomic adds per second " << adds_per_thread * 256 * 256 / average_time << std::endl;

    CUDA_ERRCHK(cudaDeviceReset());  // for leak check to work for CUDA buffers
  
    return EXIT_SUCCESS;
};