#include "timer.hpp"
#include <algorithm>
#include <iostream>
#include <stdio.h>
#include <iterator>

#include <cstdio>
#include <cmath>
#include <cuda_runtime.h>
#include "poisson2d.hpp"
 
// ========================
// CUDA Kernels
// ========================
 
// y = A * x   (CSR format)
__global__ void csrMatVecKernel(
    int n, const int *rowPtr, const int *colIdx, const double *val,
    const double *x, double *y)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < n) {
        double dot = 0.0;
        int start = rowPtr[row];
        int end = rowPtr[row + 1];
        for (int j = start; j < end; ++j)
            dot += val[j] * x[colIdx[j]];
        y[row] = dot;
    }
}
 
// z = x + alpha * y
__global__ void vecAddKernel(double *z, const double *x, const double *y, double alpha, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        z[i] = x[i] + alpha * y[i];
}
 
// y = y + alpha * x
__global__ void vecAxpyKernel(double *y, const double *x, double alpha, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        y[i] += alpha * x[i];
}
 
// y = alpha * y
__global__ void vecScaleKernel(double *y, double alpha, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        y[i] *= alpha;
}
 
// Dot product (with shared-memory reduction)
__global__ void dotProductKernel(const double *a, const double *b, double *result, int n)
{
    __shared__ double cache[256];
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    int cacheIndex = threadIdx.x;
 
    double temp = 0.0;
    while (tid < n) {
        temp += a[tid] * b[tid];
        tid += blockDim.x * gridDim.x;
    }
 
    cache[cacheIndex] = temp;
    __syncthreads();
 
    int i = blockDim.x / 2;
    while (i != 0) {
        if (cacheIndex < i)
            cache[cacheIndex] += cache[cacheIndex + i];
        __syncthreads();
        i /= 2;
    }
 
    if (cacheIndex == 0)
        atomicAdd(result, cache[0]);
}
 
// ========================
// Conjugate Gradient Solver
// ========================
 
void conjugateGradientCSR(
    int n, int nnz,
    const int *h_rowPtr, const int *h_colIdx, const double *h_val,
    const double *h_b, double *h_x,
    int maxIters, double tol)
{
    // Device memory
    int *d_rowPtr, *d_colIdx;
    double *d_val, *d_x, *d_b, *d_r, *d_p, *d_Ap, *d_tmp;
    cudaMalloc(&d_rowPtr, (n + 1) * sizeof(int));
    cudaMalloc(&d_colIdx, nnz * sizeof(int));
    cudaMalloc(&d_val, nnz * sizeof(double));
    cudaMalloc(&d_x, n * sizeof(double));
    cudaMalloc(&d_b, n * sizeof(double));
    cudaMalloc(&d_r, n * sizeof(double));
    cudaMalloc(&d_p, n * sizeof(double));
    cudaMalloc(&d_Ap, n * sizeof(double));
    cudaMalloc(&d_tmp, sizeof(double));
 
    cudaMemcpy(d_rowPtr, h_rowPtr, (n + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_colIdx, h_colIdx, nnz * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_val, h_val, nnz * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, n * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_x, n * sizeof(double), cudaMemcpyHostToDevice);
 
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
 
    // r = b - A*x
    csrMatVecKernel<<<blocks, threads>>>(n, d_rowPtr, d_colIdx, d_val, d_x, d_r);
    vecAddKernel<<<blocks, threads>>>(d_r, d_b, d_r, -1.0, n);  // r = b - A*x
    cudaMemcpy(d_p, d_r, n * sizeof(double), cudaMemcpyDeviceToDevice);
 
    double rTr, rTr_new, pAp;
    for (int k = 0; k < maxIters; ++k) {
        // Ap = A * p
        csrMatVecKernel<<<blocks, threads>>>(n, d_rowPtr, d_colIdx, d_val, d_p, d_Ap);
 
        // pAp = p^T * Ap
        cudaMemset(d_tmp, 0, sizeof(double));
        dotProductKernel<<<blocks, threads>>>(d_p, d_Ap, d_tmp, n);
        cudaMemcpy(&pAp, d_tmp, sizeof(double), cudaMemcpyDeviceToHost);
 
        // rTr = r^T * r
        cudaMemset(d_tmp, 0, sizeof(double));
        dotProductKernel<<<blocks, threads>>>(d_r, d_r, d_tmp, n);
        cudaMemcpy(&rTr, d_tmp, sizeof(double), cudaMemcpyDeviceToHost);
 
        double alpha = rTr / pAp;
 
        // x = x + alpha * p
        vecAxpyKernel<<<blocks, threads>>>(d_x, d_p, alpha, n);
 
        // r = r - alpha * Ap
        vecAxpyKernel<<<blocks, threads>>>(d_r, d_Ap, -alpha, n);
 
        // Check convergence
        cudaMemset(d_tmp, 0, sizeof(double));
        dotProductKernel<<<blocks, threads>>>(d_r, d_r, d_tmp, n);
        cudaMemcpy(&rTr_new, d_tmp, sizeof(double), cudaMemcpyDeviceToHost);
        if (sqrt(rTr_new) < tol) {
            printf("Converged after %d iterations\n", k);
            break;
	}
 
        double beta = rTr_new / rTr;
 
        // p = r + beta * p
        vecScaleKernel<<<blocks, threads>>>(d_p, beta, n);
        vecAxpyKernel<<<blocks, threads>>>(d_p, d_r, 1.0, n);
 
        rTr = rTr_new;
    }
 
    cudaMemcpy(h_x, d_x, n * sizeof(double), cudaMemcpyDeviceToHost);
 
    // Cleanup
    cudaFree(d_rowPtr);
    cudaFree(d_colIdx);
    cudaFree(d_val);
    cudaFree(d_x);
    cudaFree(d_b);
    cudaFree(d_r);
    cudaFree(d_p);
    cudaFree(d_Ap);
    cudaFree(d_tmp);
}
    
     
     
     
     
    __global__ void scan_kernel_1(int const *X,
                                  int *Y,
                                  int N,
                                  int *carries)
    {
      __shared__ int shared_buffer[256];
      int my_value;
     
      unsigned int work_per_thread = (N - 1) / (gridDim.x * blockDim.x) + 1;
      unsigned int block_start = work_per_thread * blockDim.x *  blockIdx.x;
      unsigned int block_stop  = work_per_thread * blockDim.x * (blockIdx.x + 1);
      int block_offset = 0;
     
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
    __global__ void scan_kernel_2(int *carries)
    {
      __shared__ int shared_buffer[256];
     
      // load data:
      int my_carry = carries[threadIdx.x];
     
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
     
    __global__ void scan_kernel_3(int *Y, int N,
                                  int const *carries)
    {
      unsigned int work_per_thread = (N - 1) / (gridDim.x * blockDim.x) + 1;
      unsigned int block_start = work_per_thread * blockDim.x *  blockIdx.x;
      unsigned int block_stop  = work_per_thread * blockDim.x * (blockIdx.x + 1);
     
      __shared__ int shared_offset;
     
      if (threadIdx.x == 0)
        shared_offset = carries[blockIdx.x];
     
      __syncthreads();
     
      // add offset to each element in the block:
      for (unsigned int i = block_start + threadIdx.x; i < block_stop; i += blockDim.x)
        if (i < N)
          Y[i] += shared_offset;
    }
     
     
     
     
void exclusive_scan(int const * input,
                    int       * output, int N)
{
    int threads_per_block = 256;
    int num_blocks = (N + threads_per_block - 1) / threads_per_block;
    
    // Limit to 256 blocks maximum shared mem size for scan_kernel_2
    if (num_blocks > 256) {
        num_blocks = 256;
    }

    int *carries;
    cudaMalloc(&carries, sizeof(int) * num_blocks);
    
    scan_kernel_1<<<num_blocks, threads_per_block>>>(input, output, N, carries);
    cudaDeviceSynchronize();
    
    scan_kernel_2<<<1, num_blocks>>>(carries);
    cudaDeviceSynchronize();
    
    scan_kernel_3<<<num_blocks, threads_per_block>>>(output, N, carries);
    cudaDeviceSynchronize();
    
    cudaFree(carries);
}

__global__ void nz_row_count(int M, int N, int* row_nz){
    int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_threads = gridDim.x * blockDim.x;
    int total_elem = M * N;

    for(int idx = global_idx; idx < total_elem; idx += total_threads){
        int i = idx / N;
        int j = idx % N;

        int count = 1; // diagonal always exist in row

        if(i > 0) count++; // north
        if(i < M-1) count++; // south
        if(j > 0) count++; // west
        if(j < N-1) count++; // east

        row_nz[idx] = count;
    }
}

void row_offsets(int M, int N, int* row_nz, int* row_offsets_out)
{
    int total_elem = M * N;
    
    exclusive_scan(row_nz, row_offsets_out, total_elem);
    
    // Get the total sum for the last offset
    // vector 1,1,1,1,1
    // ex-scan 0,1,2,3,4
    // in scan 1,2,3,4,5
    // for ex-scan get total number of nz by last vector entry plus last ex-scan entry
    int last_nz = 0;
    int last_offset = 0;
    cudaMemcpy(&last_nz, row_nz + total_elem - 1, sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(&last_offset, row_offsets_out + total_elem - 1, sizeof(int), cudaMemcpyDeviceToHost);
    
    int total = last_offset + last_nz;
    cudaMemcpy(row_offsets_out + total_elem, &total, sizeof(int), cudaMemcpyHostToDevice);
}

__global__ void fill_CSR_stencil(int M, int N, int* row_offsets, int* col_idx, double* values)
{
    int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_threads = gridDim.x * blockDim.x;
    int total_elem = M * N;

    for(int idx = global_idx; idx < total_elem; idx += total_threads){
        int i = idx / N;
        int j = idx % N;
        
        int row_start = row_offsets[idx];
        int at = row_start;

        // Diagonal element
        col_idx[at] = idx; // Global index as column
        values[at] = 4.0;
        at++;

        // Neighbors
        if(i > 0){ // north
            col_idx[at] = idx - N;
            values[at] = -1.0;
            at++;
        }
        if(i < M-1){ // south
            col_idx[at] = idx + N;
            values[at] = -1.0;
            at++;
        }
        if(j > 0){ // west
            col_idx[at] = idx - 1;
            values[at] = -1.0;
            at++;
        }
        if(j < N-1){ // east
            col_idx[at] = idx + 1;
            values[at] = -1.0;
            at++;
        }
    }
}

__global__ void initialize_rhs(int M, int N, double *vec, double val, int total_elem){
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx<total_elem){
        vec[idx] = val;
    }
}

void assemble(int M, int N, int* &d_row_offsets, int* &d_col_idx, int* &d_row_nz, double* &d_values){
    int thread_per_block = 256;
    int total_elem = M*N;
    int num_blocks = (total_elem + thread_per_block-1)/thread_per_block;

    //int* d_row_offsets = nullptr;
    //int* d_col_idx = nullptr;
    //int* d_row_nz = nullptr;
    //double* d_values = nullptr;

    // Allocate and compute non-zero counts per row
    cudaMalloc(&d_row_nz, total_elem * sizeof(int));
    nz_row_count<<<num_blocks, thread_per_block>>>(M, N, d_row_nz);
    cudaDeviceSynchronize();

    // Allocate and compute row offsets and total
    cudaMalloc(&d_row_offsets, (total_elem + 1) * sizeof(int));
    row_offsets(M, N, d_row_nz, d_row_offsets);

    // Get total number of non-zero elements
    // Total number of non-zero elements is now stored at last entry of row_offsets 
    int total_nz = 0;
    //int* h_row_offsets = (int*)malloc((total_elem + 1) * sizeof(int));
    //cudaMemcpy(h_row_offsets, d_row_offsets, (total_elem + 1) * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(&total_nz, d_row_offsets + total_elem, sizeof(int), cudaMemcpyDeviceToHost);
    //total_nz = h_row_offsets[total_elem];
    //free(h_row_offsets);

    // Allocate CSR arrays
    cudaMalloc(&d_col_idx, total_nz * sizeof(int));
    cudaMalloc(&d_values, total_nz * sizeof(double));

    // Fill CSR format
    fill_CSR_stencil<<<num_blocks, thread_per_block>>>(M, N, d_row_offsets, d_col_idx, d_values);
    cudaDeviceSynchronize();

    // Copy results to host for verification
    /*
    
    int* h_col_idx = (int*)malloc(total_nz * sizeof(int));
    int* h_row_offsets_result = (int*)malloc((total_elem + 1) * sizeof(int));
    double* h_values = (double*)malloc(total_nz * sizeof(double));

    cudaMemcpy(h_col_idx, d_col_idx, total_nz * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_row_offsets_result, d_row_offsets, (total_elem + 1) * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_values, d_values, total_nz * sizeof(double), cudaMemcpyDeviceToHost);

    // Verify assemble
    printf("M=%d N=%d total_unknowns=%d total_nz=%d\n", M, N, total_elem, total_nz);
    int rows_to_print = (total_elem < 10) ? total_elem : 10;
    for(int r = 0; r < rows_to_print; ++r){
        int start = h_row_offsets_result[r];
        int end = h_row_offsets_result[r+1];
        printf("row %d: ", r);
        for(int k = start; k < end; ++k){
            printf("(%d, %f) ", h_col_idx[k], h_values[k]);
        }
        printf("\n");
    }
    */
    
}

void solve(int M,int N, int* d_row_offsets, int* d_col_idx, int* d_row_nz, double* d_values, double DC){ 
    int thread_per_block = 256;
    int total_elem = M*N;
    int num_blocks = (total_elem + thread_per_block-1)/thread_per_block;
    double *d_rhs, *d_x;
    cudaMalloc(&d_rhs, total_elem*sizeof(double));
    cudaMalloc(&d_x, total_elem*sizeof(double));
    int total_nz;
    cudaMemcpy(&total_nz, d_row_offsets + total_elem, sizeof(int), cudaMemcpyDeviceToHost);
    std::cout << total_nz << std::endl;

    initialize_rhs<<<num_blocks,thread_per_block>>>(M, N, d_rhs,DC,total_elem);
    // Reuse function ot initialize solution vector
    initialize_rhs<<<num_blocks, thread_per_block>>>(M,N,d_x, 0.0, total_elem);
    conjugateGradientCSR(M*N, total_nz, d_row_offsets, d_col_idx, d_values, d_rhs, d_x, 1000, 1e-8);

    double* h_x = (double*)malloc(total_elem * sizeof(double));
    cudaMemcpy(h_x, d_x, total_elem * sizeof(double), cudaMemcpyDeviceToHost);
    
    // Write solution to console
    /*
    for(int i=0; i<M; i++){
        for(int j=0; j<N;j++){
            printf("%5.3e ", h_x[i*N+j]);
        }
        printf("\n");
    }
    */

    // Cleanup
    free(h_x);
    cudaFree(d_row_nz);
    cudaFree(d_row_offsets);
    cudaFree(d_col_idx);
    cudaFree(d_values);
}

int main(int argc, char** argv){
    int M = 1000;
    if(argc > 1){
        M = atoi(argv[1]);
    }
    int N = M;

    
    //int* d_row_offsets = nullptr;
    //int* d_col_idx = nullptr;
    //int* d_row_nz = nullptr;
    //double* d_values = nullptr;

    int p = M*N;

    int *csr_rowoffsets =    (int*)malloc(sizeof(double) * (p+1));
    int *csr_colindices =    (int*)malloc(sizeof(double) * 5 * p);
    double *csr_values  = (double*)malloc(sizeof(double) * 5 * p);
    
    Timer timer;

    //assemble(M, N, d_row_offsets, d_col_idx, d_row_nz, d_values);
    timer.reset();
    generate_fdm_laplace(N,csr_rowoffsets, csr_colindices, csr_values);
    
    //solve(M, N, d_row_offsets, d_col_idx, d_row_nz, d_values, 1.0);
    //solve(M, N, d_row_offsets, d_col_idx, d_row_nz, d_values, 1.0);

    std::cout << "Returned after " << timer.get() << " seconds" << std::endl;


    return 0;
}
