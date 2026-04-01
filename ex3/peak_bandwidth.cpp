#include <ostream>
#include <stdio.h>
#include <iostream>
#include <vector>
#include "timer.hpp"
#include "cuda_errchk.hpp"


int main(int argc, const char **argv)
{
    Timer timer;

    long num_floats = long(1e9);
    int num_runs = 7;
    std::vector<double> times;
    times.reserve(num_runs);
    double average_time = 0.0;

    float* d_x;
    float* d_y;
    CUDA_ERRCHK(cudaMalloc(&d_x, sizeof(float)*num_floats));
    CUDA_ERRCHK(cudaMalloc(&d_y, sizeof(float)*num_floats));
    CUDA_ERRCHK(cudaMemset(d_x, 0, num_floats * sizeof(float)));

    for(int i=0; i<num_runs; i++){
        
        CUDA_ERRCHK(cudaDeviceSynchronize());
        timer.reset();
        
        CUDA_ERRCHK(cudaMemcpy(d_y, d_x, num_floats*sizeof(float), cudaMemcpyDeviceToDevice));

        CUDA_ERRCHK(cudaDeviceSynchronize());
        double elapsed = timer.get();
        std::cout <<elapsed << std::endl;
        times.push_back(elapsed);

    }

    CUDA_ERRCHK(cudaFree(d_x));
    CUDA_ERRCHK(cudaFree(d_y));


    for(int i=num_runs-1; i>0; i--){
        average_time += times[i];
    }

    average_time /= (num_runs - 1);

    std::cout << std::endl << "Peak Bandwidth in GB/s: " << num_floats * sizeof(float) / average_time / 1e9 << std::endl;

    CUDA_ERRCHK(cudaDeviceReset());  // for leak check to work for CUDA buffers
  
    return EXIT_SUCCESS;
};