    #include <ostream>
    #include <stdio.h>
    #include <iostream>
    #include <vector>
    #include "timer.hpp"
    #include "cuda_errchk.hpp"   // for error checking of CUDA calls

    __global__
    void transpose(double *A, int N)
    {
        int t_idx = blockIdx.x*blockDim.x + threadIdx.x;
        int row_idx = t_idx / N;
        int col_idx = t_idx % N;

        if (row_idx < col_idx && col_idx < N){
            double temp = A[row_idx * N + col_idx];
            A[row_idx * N + col_idx] = A[col_idx * N + row_idx];
            A[col_idx * N + row_idx] = temp;
        }
    }


    void print_A(double *A, int N)
    {
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; ++j) {
                std::cout << A[i * N + j] << ", ";
            }
            std::cout << std::endl;
        }
    }

    int main(void)
    {
        int N = 17;

        double *A, *cuda_A;
        Timer timer;

        // Allocate host memory and initialize
        A = (double*)malloc(N*N*sizeof(double));

        for (int i = 0; i < N*N; i++) {
            A[i] = i;
        }

        print_A(A, N);


        // Allocate device memory and copy host data over
        CUDA_ERRCHK(cudaMalloc(&cuda_A, N*N*sizeof(double)));

        // copy data over
        CUDA_ERRCHK(cudaMemcpy(cuda_A, A, N*N*sizeof(double), cudaMemcpyHostToDevice));

        int num_runs = 7;
        std::vector<double> times;
        times.reserve(num_runs);
        double average_time;
        
        for(int i=0; i<num_runs; i++){
            // wait for previous operations to finish, then start timings
            CUDA_ERRCHK(cudaDeviceSynchronize());
            timer.reset();

            // Perform the transpose operation
            transpose<<<(N+255)/256, 256>>>(cuda_A, N);

            // wait for kernel to finish, then print elapsed time
            CUDA_ERRCHK(cudaDeviceSynchronize());
            double elapsed = timer.get();
            std::cout <<elapsed << std::endl;
            times.push_back(elapsed);
        }

        for(int i=num_runs-1; i>0; i--){
            average_time += times[i];
        }

        average_time /= (num_runs - 1);

        std::cout << std::endl << "Average time for transpose: " << average_time << std::endl;
        std::cout << "Effective bandwidth: " << (2*N*N*sizeof(double)) / average_time * 1e-9 << " GB/sec" << std::endl;
        std::cout << std::endl;

        // copy data back (implicit synchronization point)
        CUDA_ERRCHK(cudaMemcpy(A, cuda_A, N*N*sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_ERRCHK(cudaFree(cuda_A));
        print_A(A, N);

        CUDA_ERRCHK(cudaDeviceReset());  // for CUDA leak checker to work

        return EXIT_SUCCESS;
    }
