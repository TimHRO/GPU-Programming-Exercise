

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
     
        double r0_norm;
        cudaMemset(d_tmp, 0, sizeof(double));
        dotProductKernel<<<blocks, threads>>>(d_r, d_r, d_tmp, n);
        cudaMemcpy(&r0_norm, d_tmp, sizeof(double), cudaMemcpyDeviceToHost);
        r0_norm = sqrt(r0_norm);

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
            if (sqrt(rTr_new) * tol < r0_norm) {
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
        int *csr_rowoffsets =    (int*)malloc(sizeof(double) * (N+1));
        int *csr_colindices =    (int*)malloc(sizeof(double) * 5 * N);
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

        conjugateGradientCSR(N, 5*N, csr_rowoffsets, csr_colindices, csr_values, rhs, solution, 1000, 1e6);
        std::fill(solution, solution + N, 0); // Initialize solution to zero
        Timer timer;
        timer.reset();
     
        conjugateGradientCSR(N, 5*N, csr_rowoffsets, csr_colindices, csr_values, rhs, solution, 1000, 1e6);
        
        printf("Returned after %f seconds\n", timer.get());
        printf("Solution x = [");
        for (int i = 0; i < 10; ++i)
            printf(" %f ", solution[i]);
        printf("... ]\n");
     
        return 0;
    }
     

