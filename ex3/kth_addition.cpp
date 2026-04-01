#include <ostream>
#include <stdio.h>
#include <iostream>
#include <vector>
#include "timer.hpp"
#include "cuda_errchk.hpp"

// intead of i<N/k we use the condition i*k<N 

__global__ void add_kth_2(double* x, double* y, double* z, int n, int k){
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    for(int i = tid; i * k < n; i+=stride){
        int k_element_idx = i * k;
        z[k_element_idx] = x[k_element_idx] + y[k_element_idx];
    }
}

int main(int argc, const char **argv)
{
    Timer timer;

    //default N
    int N = 10000000;
    int k = 0;

    // Parse command line arguments
    int k_provided = 0;
    if (argc > 0)
        k_provided = atoi(argv[1]);
    if (k_provided >= 0)
        k = k_provided;

    printf("Running with k: %d\n", k);


    double *x, *y, *z;
    x = (double*)malloc(N*sizeof(double));
    y = (double*)malloc(N*sizeof(double));
    z = (double*)malloc(N*sizeof(double));

    for(int i=0; i<N; i++){
        x[i] = 1.0;
        y[i] = 2.0;
        z[i] = 0.0;
    }

    double *d_x, *d_y, *d_z;

    CUDA_ERRCHK(cudaMalloc(&d_x, N*sizeof(double)));
    CUDA_ERRCHK(cudaMalloc(&d_y, N*sizeof(double)));
    CUDA_ERRCHK(cudaMalloc(&d_z, N*sizeof(double)));
    
    CUDA_ERRCHK(cudaMemcpy(d_x, x, N*sizeof(double), cudaMemcpyHostToDevice));
    CUDA_ERRCHK(cudaMemcpy(d_y, y, N*sizeof(double), cudaMemcpyHostToDevice));
    CUDA_ERRCHK(cudaMemcpy(d_z, z, N*sizeof(double), cudaMemcpyHostToDevice));
    
    int num_runs = 7;
    std::vector<double> times;
    times.reserve(num_runs);
    double average_time;

    for(int i=0; i<num_runs; i++){
        CUDA_ERRCHK(cudaDeviceSynchronize());
        timer.reset();
        
        add_kth_2<<<256, 256>>>(d_x, d_y, d_z, N, k);

        CUDA_ERRCHK(cudaDeviceSynchronize());
        double elapsed = timer.get();
        std::cout <<elapsed << std::endl;
        times.push_back(elapsed);
    }

    for(int i=num_runs-1; i>0; i--){
        average_time += times[i];
    }

    average_time /= (num_runs - 1);

    std::cout << std::endl << "Average time for addition: " << average_time << std::endl;
    std::cout << "Effective bandwidth: " << (3*N/k*sizeof(double)) / average_time * 1e-9 << std::endl;
    std::cout << std::endl;

    CUDA_ERRCHK(cudaMemcpy(z, d_z, N*sizeof(double), cudaMemcpyDeviceToHost));
    
    // only print first 100 entries 
    for(int i=0; i<N && i<100; i++){
        std::cout<<z[i]<<" ";
    }
    std::cout << std::endl;

    CUDA_ERRCHK(cudaFree(d_x));
    CUDA_ERRCHK(cudaFree(d_y));
    CUDA_ERRCHK(cudaFree(d_z));

    CUDA_ERRCHK(cudaDeviceReset());  // for leak check to work for CUDA buffers
  
    return EXIT_SUCCESS;
};