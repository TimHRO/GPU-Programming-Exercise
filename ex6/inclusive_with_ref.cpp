

    #include "poisson2d.hpp"
    #include "timer.hpp"
    #include <algorithm>
    #include <iostream>
    #include <stdio.h>
     
     
     
     
    __global__ void scan_kernel_1(double const *X,
                                  double *Y,
                                  int N,
                                  double *carries)
    {
      __shared__ double shared_buffer[256];
      double my_value;
     
      unsigned int work_per_thread = (N - 1) / (gridDim.x * blockDim.x) + 1;
      unsigned int block_start = work_per_thread * blockDim.x *  blockIdx.x;
      unsigned int block_stop  = work_per_thread * blockDim.x * (blockIdx.x + 1);
      double block_offset = 0;
     
      // run scan on each section
      for (unsigned int i = block_start + threadIdx.x; i < block_stop; i += blockDim.x)
      {
        // load data:
        my_value = (i < N) ? X[i] : 0;
     
        // inclusive scan in shared buffer:
        for(unsigned int stride = 1; stride < blockDim.x; stride *= 2)
        {
          __syncthreads();
          shared_buffer[threadIdx.x] = my_value;
          __syncthreads();
          if (threadIdx.x >= stride)
            my_value += shared_buffer[threadIdx.x - stride];
        }
        __syncthreads();
        shared_buffer[threadIdx.x] = my_value;
        __syncthreads();
     
        // exclusive scan requires us to write a zero value at the beginning of each block
        my_value = (threadIdx.x > 0) ? shared_buffer[threadIdx.x - 1] : 0;
     
        // write to output array
        if (i < N)
          Y[i] = block_offset + my_value;
     
        block_offset += shared_buffer[blockDim.x-1];
      }
     
      // write carry:
      if (threadIdx.x == 0)
        carries[blockIdx.x] = block_offset;
     
    }
     
    // exclusive-scan of carries
    __global__ void scan_kernel_2(double *carries)
    {
      __shared__ double shared_buffer[256];
     
      // load data:
      double my_carry = carries[threadIdx.x];
     
      // exclusive scan in shared buffer:
     
      for(unsigned int stride = 1; stride < blockDim.x; stride *= 2)
      {
        __syncthreads();
        shared_buffer[threadIdx.x] = my_carry;
        __syncthreads();
        if (threadIdx.x >= stride)
          my_carry += shared_buffer[threadIdx.x - stride];
      }
      __syncthreads();
      shared_buffer[threadIdx.x] = my_carry;
      __syncthreads();
     
      // write to output array
      carries[threadIdx.x] = (threadIdx.x > 0) ? shared_buffer[threadIdx.x - 1] : 0;
    }
     
    __global__ void scan_kernel_3(double *Y, int N,
                                  double const *carries)
    {
      unsigned int work_per_thread = (N - 1) / (gridDim.x * blockDim.x) + 1;
      unsigned int block_start = work_per_thread * blockDim.x *  blockIdx.x;
      unsigned int block_stop  = work_per_thread * blockDim.x * (blockIdx.x + 1);
     
      __shared__ double shared_offset;
     
      if (threadIdx.x == 0)
        shared_offset = carries[blockIdx.x];
     
      __syncthreads();
     
      // add offset to each element in the block:
      for (unsigned int i = block_start + threadIdx.x; i < block_stop; i += blockDim.x)
        if (i < N)
          Y[i] += shared_offset;
    }
     
     
     
     
    void exclusive_scan(double const * input,
                        double       * output, int N)
    {
      int num_blocks = 256;
      int threads_per_block = 256;
     
      double *carries;
      cudaMalloc(&carries, sizeof(double) * num_blocks);
     
      // First step: Scan within each thread group and write carries
      scan_kernel_1<<<num_blocks, threads_per_block>>>(input, output, N, carries);
     
      // Second step: Compute offset for each thread group (exclusive scan for each thread group)
      scan_kernel_2<<<1, num_blocks>>>(carries);
     
      // Third step: Offset each thread group accordingly
      scan_kernel_3<<<num_blocks, threads_per_block>>>(output, N, carries);
     
      cudaFree(carries);
    }

    __global__ void convert_exc_to_inc(const double* input, double* exscan_result, int N)
    {
        size_t i = blockIdx.x * blockDim.x + threadIdx.x;
        for(;i<N; i+=blockDim.x * gridDim.x){
            exscan_result[i]+=input[i];
        }
    }

    void inclusive_scan(double const * input,
                        double * output, int N)
    {
        exclusive_scan(input, output, N);
        
        int num_blocks = 256;
        int threads_per_block = 256;

        // hand cuda pointers to convert kernel
        convert_exc_to_inc<<<num_blocks, threads_per_block>>>(input, output, N);
    }
     
     
     
     
     
     
    int main(int argc, char** argv) {  
      
      int N = 200;
      if(argc>1){
        N = atoi(argv[1]);
      }

      std::cout << "running with N = " << N << std::endl;
     
      //
      // Allocate host arrays for reference
      //
      double *x = (double *)malloc(sizeof(double) * N);
      double *y = (double *)malloc(sizeof(double) * N);
      double *z = (double *)malloc(sizeof(double) * N);
      std::fill(x, x + N, 1);
     
      // reference calculation:
      //y[0] = 0;
      //for (std::size_t i=1; i<N; ++i) y[i] = y[i-1] + x[i-1];
     
      y[0] = x[0];
      for(std::size_t i=1; i<N; ++i) y[i] = y[i-1] + x[i];
      //
      // Allocate CUDA-arrays
      //
      double *cuda_x, *cuda_y;
      cudaMalloc(&cuda_x, sizeof(double) * N);
      cudaMalloc(&cuda_y, sizeof(double) * N);
      cudaMemcpy(cuda_x, x, sizeof(double) * N, cudaMemcpyHostToDevice);
     
     
      // Perform the exclusive scan and obtain results
      //exclusive_scan(cuda_x, cuda_y, N);

      // warm up
      inclusive_scan(cuda_x, cuda_y, N);
      inclusive_scan(cuda_x, cuda_y, N);

      // time
      Timer timer;
      timer.reset();

      inclusive_scan(cuda_x, cuda_y, N);
      
      cudaDeviceSynchronize();
      std::cout << "Elapsed time: " << timer.get() << std::endl;
      cudaMemcpy(z, cuda_y, sizeof(double) * N, cudaMemcpyDeviceToHost);
     
      //
      // Print first few entries for reference
      //
      std::cout << "CPU y: ";
      for (int i=0; i<10; ++i) std::cout << y[i] << " ";
      std::cout << " ... ";
      for (int i=N-10; i<N; ++i) std::cout << y[i] << " ";
      std::cout << std::endl;
     
      std::cout << "GPU y: ";
      for (int i=0; i<10; ++i) std::cout << z[i] << " ";
      std::cout << " ... ";
      for (int i=N-10; i<N; ++i) std::cout << z[i] << " ";
      std::cout << std::endl;
     
      //
      // Clean up:
      //
      free(x);
      free(y);
      free(z);
      cudaFree(cuda_x);
      cudaFree(cuda_y);
      return EXIT_SUCCESS;
    }
     
     

