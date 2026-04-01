    //
    // ChatGPT-generated code for the conjugate gradient algorithm.
    //
    // Prompts:
    //  - provide a CUDA implementation of the conjugate gradient algorithm
    //  - do not use CUBLAS
    //  - use the CSR sparse format instead of a dense matrix
    //
    // Modified to use the system matrix generation routines in poisson2d.hpp
    //
     
    #include <cstdio>
    #include <cmath>
    #include <cuda_runtime.h>
    #include "poisson2d.hpp"
    #include "timer.hpp"
     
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
    // r = b - Ax0
    __global__ void vecAddKernel(double *z, const double *x, const double *y, double alpha, int n)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n)
            z[i] = x[i] + alpha * y[i];
    }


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

    // Two dot products in one kernel (rTr, pAp))
    __global__ void fusedDotProductsKernel(
        const double *r, const double *p, const double *Ap, 
        double *results, int n)
    {
        __shared__ double cache[2][256]; // cache for two dot products
        int tid = threadIdx.x + blockIdx.x * blockDim.x;
        int cacheIndex = threadIdx.x;
     
        double temp_rTr = 0.0, temp_pAp = 0.0;
        
        while (tid < n) {
            temp_rTr += r[tid] * r[tid];
            temp_pAp += p[tid] * Ap[tid];
            tid += blockDim.x * gridDim.x;
        }
     
        cache[0][cacheIndex] = temp_rTr;
        cache[1][cacheIndex] = temp_pAp;
        __syncthreads();

        int i = blockDim.x / 2;
        while (i != 0) {
            if (cacheIndex < i) {
                cache[0][cacheIndex] += cache[0][cacheIndex + i];
                cache[1][cacheIndex] += cache[1][cacheIndex + i];
            }
            __syncthreads();
            i /= 2;
        }
     
     
        if (cacheIndex == 0) {
            atomicAdd(&results[0], cache[0][0]);
            atomicAdd(&results[1], cache[1][0]);
        }
    }
     
    // Fused kernel for CG updtaes of x = x + alpha*p, r = r - alpha*Ap
    // Fuses scale and vecAxpy
    __global__ void fusedCGUpdateKernel(
        double *x, double *r, const double *p, const double *Ap, 
        double alpha, int n)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n) {
            x[i] += alpha * p[i];
            r[i] -= alpha * Ap[i];
        }
    }
    
    // p = r + beta * p
    __global__ void updatePKernel(double *p, const double *r, double beta, int n)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n) {
            p[i] = r[i] + beta * p[i];
        }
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
        double *d_val, *d_x, *d_b, *d_r, *d_p, *d_Ap, *d_dots;
        cudaMalloc(&d_rowPtr, (n + 1) * sizeof(int));
        cudaMalloc(&d_colIdx, nnz * sizeof(int));
        cudaMalloc(&d_val, nnz * sizeof(double));
        cudaMalloc(&d_x, n * sizeof(double));
        cudaMalloc(&d_b, n * sizeof(double));
        cudaMalloc(&d_r, n * sizeof(double));
        cudaMalloc(&d_p, n * sizeof(double));
        cudaMalloc(&d_Ap, n * sizeof(double));
        cudaMalloc(&d_dots, 2 * sizeof(double)); // rTr and pAp
     
        cudaMemcpy(d_rowPtr, h_rowPtr, (n + 1) * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(d_colIdx, h_colIdx, nnz * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(d_val, h_val, nnz * sizeof(double), cudaMemcpyHostToDevice);
        cudaMemcpy(d_b, h_b, n * sizeof(double), cudaMemcpyHostToDevice);
        cudaMemcpy(d_x, h_x, n * sizeof(double), cudaMemcpyHostToDevice);
     
        int threads = 256;
        int blocks = (n + threads - 1) / threads;
     
        // r = b - A*x
        csrMatVecKernel<<<blocks, threads>>>(n, d_rowPtr, d_colIdx, d_val, d_x, d_Ap); // d_Ap = A*x
        vecAddKernel<<<blocks, threads>>>(d_r, d_b, d_Ap, -1.0, n); // r = b - A*x
        cudaMemcpy(d_p, d_r, n * sizeof(double), cudaMemcpyDeviceToDevice);
     
        double r0_norm;
        cudaMemset(d_dots, 0, 2 * sizeof(double));
        // Compute all dot products and extract rTr
        fusedDotProductsKernel<<<blocks, threads>>>(d_r, d_r, d_r, d_dots, n);
        double initial_dots[2];
        cudaMemcpy(initial_dots, d_dots, 2 * sizeof(double), cudaMemcpyDeviceToHost);
        r0_norm = sqrt(initial_dots[0]); // dot array is [rTr, pAp, rTr_new]

        double rTr = initial_dots[0];
        double rTr_new, pAp;
        
        for (int k = 0; k < maxIters; ++k) {
            // Ap = A * p
            csrMatVecKernel<<<blocks, threads>>>(n, d_rowPtr, d_colIdx, d_val, d_p, d_Ap);
     
            // Compute dot products rTr, pAp
            cudaMemset(d_dots, 0, 2 * sizeof(double));
            fusedDotProductsKernel<<<blocks, threads>>>(d_r, d_p, d_Ap, d_dots, n);
            
            // Copy all dot results in one call
            double dots[2];
            cudaMemcpy(dots, d_dots, 2 * sizeof(double), cudaMemcpyDeviceToHost);
            
            rTr = dots[0];        // r^T * r
            pAp = dots[1];        // p^T * Ap  
            
            double alpha = rTr / pAp;
     
            // Update x and r
            fusedCGUpdateKernel<<<blocks, threads>>>(d_x, d_r, d_p, d_Ap, alpha, n);
     
            // Compute new rTr, wasting one dot product but no extra kernel, might lead to less latency
            cudaMemset(d_dots, 0, 2 * sizeof(double));
            fusedDotProductsKernel<<<blocks, threads>>>(d_r, d_r, d_r, d_dots, n);
            cudaMemcpy(dots, d_dots, 2 * sizeof(double), cudaMemcpyDeviceToHost);
            rTr_new = dots[0];
     
            // Check convergence
            if (sqrt(rTr_new) < tol * r0_norm) {
                printf("Converged after %d iterations\n", k+1);
                break;
            }
     
            double beta = rTr_new / rTr;
     
            // Update p = r + beta * p
            updatePKernel<<<blocks, threads>>>(d_p, d_r, beta, n);
     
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
        cudaFree(d_dots);
    }
     
    // ========================
    // Example Usage
    // ========================
     
    int main(int argc, char** argv) {
        size_t points_per_direction = 100;
        if(argc>1){
            points_per_direction = atoi(argv[1]);
        }
        size_t N = points_per_direction * points_per_direction; // number of unknows to solve for
     
        //
        // Allocate CSR arrays.
        //
        // Note: Usually one does not know the number of nonzeros in the system matrix a-priori.
        //       For this exercise, however, we know that there are at most 5 nonzeros per row in the system matrix, so we can allocate accordingly.
        //
        int *csr_rowoffsets =    (int*)malloc(sizeof(int) * (N+1));
        int *csr_colindices =    (int*)malloc(sizeof(int) * 5 * N);
        double *csr_values  = (double*)malloc(sizeof(double) * 5 * N);
     
        //
        // fill CSR matrix with values
        //
        generate_fdm_laplace(points_per_direction, csr_rowoffsets, csr_colindices, csr_values);
     
        //
        // Allocate solution vector and right hand side:
        //
        double *solution = (double*)malloc(sizeof(double) * N);
        double *rhs      = (double*)malloc(sizeof(double) * N);
        std::fill(rhs, rhs + N, 1);
        std::fill(solution, solution + N, 0); // Initialize solution to zero


        conjugateGradientCSR(N, 5*N, csr_rowoffsets, csr_colindices, csr_values, rhs, solution, 1000, 1e-6);
        std::fill(solution, solution + N, 0); // Initialize solution to zero

        Timer timer;
        timer.reset();
     
        conjugateGradientCSR(N, 5*N, csr_rowoffsets, csr_colindices, csr_values, rhs, solution, 1000, 1e-6);
        
        printf("Returned after %f seconds\n", timer.get());
        printf("Solution x = [");
        for (int i = 0; i < 10; ++i)
            printf(" %f ", solution[i]);
        printf("... ]\n");
     
        // Free memory
        free(csr_rowoffsets);
        free(csr_colindices);
        free(csr_values);
        free(solution);
        free(rhs);
     
        return 0;
    }