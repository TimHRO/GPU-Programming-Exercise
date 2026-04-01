#include <ostream>
#include <stdio.h>
#include <iostream>
#include <vector>
#include "timer.hpp"
#include "cuda_errchk.hpp"

__global__ void kernel(){}

int main(int argc, const char **argv)
{
    Timer timer;

    int N = 100000;
    int num_runs = 7;
    
    timer.reset();
    for(int i =0; i<N; i++){

    }
    double loop_time = timer.get();
    std::cout << "for loop overhead: " << loop_time << std::endl;

    std::vector<double> times;
    times.reserve(num_runs);
    double average_time;

    for(int i=0; i<num_runs; i++){
        int* d_x;
        int x = 7;
        CUDA_ERRCHK(cudaMalloc(&d_x, sizeof(int)));
        
        CUDA_ERRCHK(cudaDeviceSynchronize());
        timer.reset();
        
        for (int i=0;i<N;i++){
            kernel<<<1,1>>>();
        }

        CUDA_ERRCHK(cudaDeviceSynchronize());
        double elapsed = timer.get();
        std::cout <<elapsed << std::endl;
        times.push_back(elapsed);

        CUDA_ERRCHK(cudaFree(d_x));
    }

    for(int i=num_runs-1; i>0; i--){
        average_time += times[i];
    }

    average_time /= (num_runs - 1);

    std::cout << std::endl << "Average latency: " << (average_time - loop_time)/N << std::endl;

    CUDA_ERRCHK(cudaDeviceReset());  // for leak check to work for CUDA buffers
  
    return EXIT_SUCCESS;
};