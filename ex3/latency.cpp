#include <ostream>
#include <stdio.h>
#include <iostream>
#include <vector>
#include "timer.hpp"
#include "cuda_errchk.hpp"


int main(int argc, const char **argv)
{
    Timer timer;

    
    int num_runs = 7;
    std::vector<double> times;
    times.reserve(num_runs);
    double average_time;

    for(int i=0; i<num_runs; i++){
        int* d_x;
        int x = 7;
        CUDA_ERRCHK(cudaMalloc(&d_x, sizeof(int)));
        
        CUDA_ERRCHK(cudaDeviceSynchronize());
        timer.reset();
        
        CUDA_ERRCHK(cudaMemcpy(d_x, &x, sizeof(int), cudaMemcpyHostToDevice));
        CUDA_ERRCHK(cudaMemcpy(&x, d_x, sizeof(int), cudaMemcpyDeviceToHost));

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

    std::cout << std::endl << "Average latency: " << average_time/2 << std::endl;

    CUDA_ERRCHK(cudaDeviceReset());  // for leak check to work for CUDA buffers
  
    return EXIT_SUCCESS;
};