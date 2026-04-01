

    #include "poisson2d.hpp"
    #include "timer.hpp"
    #include <algorithm>
    #include <iostream>
    #include <stdio.h>
     
    // y = A * x
    __global__ void cuda_csr_matvec_product(int N, int *csr_rowoffsets,
                                            int *csr_colindices, double *csr_values,
                                            double *x, double *y)
    {
      for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += blockDim.x * gridDim.x) {
        double sum = 0;
        for (int k = csr_rowoffsets[i]; k < csr_rowoffsets[i + 1]; k++) {
          sum += csr_values[k] * x[csr_colindices[k]];
        }
        y[i] = sum;
      }
    }
     
    // x <- x + alpha * y
    __global__ void cuda_vecadd(int N, double *x, double *y, double alpha)
    {
      for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += blockDim.x * gridDim.x)
        x[i] += alpha * y[i];
    }
     
    // x <- y + alpha * x
    __global__ void cuda_vecadd2(int N, double *x, double *y, double alpha)
    {
      for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += blockDim.x * gridDim.x)
        x[i] = y[i] + alpha * x[i];
    }
     
    // result = (x, y)
    __global__ void cuda_dot_product(int N, double *x, double *y, double *result)
    {
      __shared__ double shared_mem[512];
     
      double dot = 0;
      for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += blockDim.x * gridDim.x) {
        dot += x[i] * y[i];
      }
     
      shared_mem[threadIdx.x] = dot;
      for (int k = blockDim.x / 2; k > 0; k /= 2) {
        __syncthreads();
        if (threadIdx.x < k) {
          shared_mem[threadIdx.x] += shared_mem[threadIdx.x + k];
        }
      }
     
      if (threadIdx.x == 0) atomicAdd(result, shared_mem[0]);
    }

    __global__ void cuda_update(int N, double *Ap, double *x, double *r, double *p, double alpha, double beta){
      // x <- x + alpha * p
      for(int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i+= blockDim.x * gridDim.x){
        double x_new = x[i] + alpha * p[i];

      // r <- r - alpha * Ap
        double r_new = r[i] - alpha * Ap[i];

      // p <- r + beta * p
      
        double p_new = r_new + beta * p[i];

        x[i] = x_new;
        r[i] = r_new;
        p[i] = p_new;
      }
    }
     
    __global__ void cuda_tri_dot(int N, int *csr_rowoffsets, int *csr_colindices, double *csr_values, double *Ap, double *p, double *r, double *dot_products)
    {
      __shared__ double shared_mem[3][512];

      
     
      double dot0 = 0;
      double dot1 = 0;
      double dot2 = 0;

      // Compute Ap
      for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += blockDim.x * gridDim.x) {
        double sum = 0;
        for (int k = csr_rowoffsets[i]; k < csr_rowoffsets[i + 1]; k++) {
          sum += csr_values[k] * p[csr_colindices[k]];
        }
        double current_ap = sum;
        Ap[i] = current_ap;


        dot0 += current_ap * current_ap;
        dot1 += current_ap * p[i];
        dot2 += r[i] * r[i];
      }
     
      shared_mem[0][threadIdx.x] = dot0;
      shared_mem[1][threadIdx.x] = dot1;
      shared_mem[2][threadIdx.x] = dot2;
      for (int k = blockDim.x / 2; k > 0; k /= 2) {
        __syncthreads();
        if (threadIdx.x < k) {
          shared_mem[0][threadIdx.x] += shared_mem[0][threadIdx.x + k];
          shared_mem[1][threadIdx.x] += shared_mem[1][threadIdx.x + k];
          shared_mem[2][threadIdx.x] += shared_mem[2][threadIdx.x + k];
        }
      }
     
      if (threadIdx.x == 0){
        atomicAdd(&dot_products[0], shared_mem[0][0]);
        atomicAdd(&dot_products[1], shared_mem[1][0]);
        atomicAdd(&dot_products[2], shared_mem[2][0]);
      }
    }
     
     
    /** Implementation of the conjugate gradient algorithm.
     *
     *  The control flow is handled by the CPU.
     *  Only the individual operations (vector updates, dot products, sparse
     * matrix-vector product) are transferred to CUDA kernels.
     *
     *  The temporary arrays p, r, and Ap need to be allocated on the GPU for use
     * with CUDA. Modify as you see fit.
     */
    void conjugate_gradient(int N, // number of unknows
                            int *csr_rowoffsets, int *csr_colindices,
                            double *csr_values, double *rhs, double *solution)
    //, double *init_guess)   // feel free to add a nonzero initial guess as needed
    {
      // initialize timer
      Timer timer;
     
      // clear solution vector (it may contain garbage values):
      std::fill(solution, solution + N, 0);
     
      // initialize work vectors:
      double *cuda_solution, *cuda_rhs, *cuda_p, *cuda_r, *cuda_Ap, *cuda_scalar, *cuda_dot_products, *cuda_alpha, *cuda_beta;
      cudaMalloc(&cuda_p, sizeof(double) * N);
      cudaMalloc(&cuda_r, sizeof(double) * N);
      cudaMalloc(&cuda_Ap, sizeof(double) * N);
      cudaMalloc(&cuda_solution, sizeof(double) * N);
      cudaMalloc(&cuda_rhs, sizeof(double) * N);
      cudaMalloc(&cuda_scalar, sizeof(double));
      cudaMalloc(&cuda_dot_products, sizeof(double) * 3);
      cudaMemset(cuda_dot_products, 0, sizeof(double) * 3);
      //cudaMalloc(&cuda_alpha, sizeof(double));
      //cudaMalloc(&cuda_beta, sizeof(double));
     
      cudaMemcpy(cuda_solution, solution, sizeof(double) * N, cudaMemcpyHostToDevice);
      cudaMemcpy(cuda_rhs, rhs, sizeof(double) * N, cudaMemcpyHostToDevice);
     
      double alpha = 0;
      double beta = 0;

      // x0 = 0
      //cuda_csr_matvec_product<<<512,512>>>(N, csr_rowoffsets, csr_colindices, csr_values, cuda_solution, cuda_Ap);
      //cudaDeviceSynchronize();
      cudaMemcpy(cuda_r, cuda_rhs, N*sizeof(double), cudaMemcpyDeviceToDevice);
      //cuda_vecadd<<<512,512>>>(N, cuda_r, cuda_Ap, -1.0);

      cudaMemcpy(cuda_p, cuda_r, sizeof(double) * N, cudaMemcpyDeviceToDevice);

      // Ap_0
      cuda_csr_matvec_product<<<512,512>>>(N, csr_rowoffsets, csr_colindices, csr_values, cuda_p, cuda_Ap);

      cudaDeviceSynchronize();

      // alpha_0
      double r0r0 = 0, pAp = 0;


      const double zero = 0;
      cudaMemcpy(cuda_scalar, &zero, sizeof(double), cudaMemcpyHostToDevice);
      cuda_dot_product<<<512, 512>>>(N, cuda_r, cuda_r, cuda_scalar);
      cudaMemcpy(&r0r0, cuda_scalar, sizeof(double), cudaMemcpyDeviceToHost);
     
      double initial_residual_squared = r0r0;

      cudaMemset(cuda_dot_products, 0, 3*sizeof(double));
      cuda_tri_dot<<<512, 512>>>(N, csr_rowoffsets, csr_colindices, csr_values, cuda_Ap, cuda_p, cuda_r, cuda_dot_products);
    
      double dot_products[3] = {};
      cudaMemcpy(dot_products, cuda_dot_products, 3*sizeof(double), cudaMemcpyDeviceToHost);
      //cudaMemcpy(&beta, cuda_beta, sizeof(double), cudaMemcpyDeviceToHost);
     
      alpha = dot_products[2]/dot_products[1];
      beta = alpha * alpha * dot_products[0]/dot_products[2]-1;

      int iters = 0;
      cudaDeviceSynchronize();
      timer.reset();
      while (1) {
     
        cuda_update<<<512,512>>>(N, cuda_Ap, cuda_solution, cuda_r, cuda_p, alpha, beta);
        //cudaDeviceSynchronize();
        cudaMemset(cuda_dot_products, 0, 3*sizeof(double));
        cuda_tri_dot<<<512, 512>>>(N, csr_rowoffsets, csr_colindices, csr_values, cuda_Ap, cuda_p, cuda_r, cuda_dot_products);
        //cudaDeviceSynchronize();
        cudaMemcpy(dot_products, cuda_dot_products, 3*sizeof(double), cudaMemcpyDeviceToHost);
     
        alpha = dot_products[2]/dot_products[1];
        beta = alpha * alpha * dot_products[0]/dot_products[2]-1;

        //cudaMemcpy(&residual_norm_squared, cuda_dot_products[2], sizeof(double), cudaMemcpyDeviceToHost);
        double residual_norm_squared = dot_products[2];
     
        if (std::sqrt(residual_norm_squared / initial_residual_squared) < 1e-6) {
          break;
        }
     
        if (iters > 10000)
          break; // solver didn't converge
        ++iters;
      }
      cudaMemcpy(solution, cuda_solution, sizeof(double) * N, cudaMemcpyDeviceToHost);
     
      cudaDeviceSynchronize();
      //std::cout << "Time elapsed: " << timer.get() << " (" << timer.get() / iters << " per iteration)" << std::endl;
      std::cout << "Time elapsed per iteration: " << timer.get() / iters << std::endl;
     
      if (iters > 10000)
        std::cout << "Conjugate Gradient did NOT converge within 10000 iterations"
                  << std::endl;
      else
        std::cout << "Conjugate Gradient converged in " << iters << " iterations."
                  << std::endl;
     
      cudaFree(cuda_p);
      cudaFree(cuda_r);
      cudaFree(cuda_Ap);
      cudaFree(cuda_solution);
      cudaFree(cuda_scalar);
      cudaFree(cuda_dot_products);
    }
     
    /** Solve a system with `points_per_direction * points_per_direction` unknowns
     */
    void solve_system(int points_per_direction) {
     
      int N = points_per_direction *
              points_per_direction; // number of unknows to solve for
     
      std::cout << "Solving Ax=b with " << N << " unknowns." << std::endl;
     
      //
      // Allocate CSR arrays.
      //
      // Note: Usually one does not know the number of nonzeros in the system matrix
      // a-priori.
      //       For this exercise, however, we know that there are at most 5 nonzeros
      //       per row in the system matrix, so we can allocate accordingly.
      //
      int *csr_rowoffsets = (int *)malloc(sizeof(int) * (N + 1));
      int *csr_colindices = (int *)malloc(sizeof(int) * 5 * N);
      double *csr_values = (double *)malloc(sizeof(double) * 5 * N);
     
      int *cuda_csr_rowoffsets, *cuda_csr_colindices;
      double *cuda_csr_values;
      //
      // fill CSR matrix with values
      //
      generate_fdm_laplace(points_per_direction, csr_rowoffsets, csr_colindices,
                           csr_values);
     
      //
      // Allocate solution vector and right hand side:
      //
      double *solution = (double *)malloc(sizeof(double) * N);
      double *rhs = (double *)malloc(sizeof(double) * N);
      std::fill(rhs, rhs + N, 1);
     
      //
      // Allocate CUDA-arrays //
      //
      cudaMalloc(&cuda_csr_rowoffsets, sizeof(int) * (N + 1));
      cudaMalloc(&cuda_csr_colindices, sizeof(int) * 5 * N);
      cudaMalloc(&cuda_csr_values, sizeof(double) * 5 * N);
      cudaMemcpy(cuda_csr_rowoffsets, csr_rowoffsets, sizeof(int) * (N + 1), cudaMemcpyHostToDevice);
      cudaMemcpy(cuda_csr_colindices, csr_colindices, sizeof(int) * 5 * N,   cudaMemcpyHostToDevice);
      cudaMemcpy(cuda_csr_values,     csr_values,     sizeof(double) * 5 * N,   cudaMemcpyHostToDevice);
     
      //
      // Call Conjugate Gradient implementation with GPU arrays
      //
      conjugate_gradient(N, cuda_csr_rowoffsets, cuda_csr_colindices, cuda_csr_values, rhs, solution);
     
      //
      // Check for convergence:
      //
      double residual_norm = relative_residual(N, csr_rowoffsets, csr_colindices, csr_values, rhs, solution);
      std::cout << "Relative residual norm: " << residual_norm
                << " (should be smaller than 1e-6)" << std::endl;
     
      cudaFree(cuda_csr_rowoffsets);
      cudaFree(cuda_csr_colindices);
      cudaFree(cuda_csr_values);
      free(solution);
      free(rhs);
      free(csr_rowoffsets);
      free(csr_colindices);
      free(csr_values);
    }
     
    int main(int argc, char** argv) {
      int N = 1000;
      if(argc > 1){
        N = atoi(argv[1]);
      }
     
      solve_system(N); // solves a system with N*N unknowns
     
      return EXIT_SUCCESS;
    }
     

