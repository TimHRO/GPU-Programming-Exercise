

    //
    // Benchmark skeleton for CSR SpMV on the GPU
    //
    // Based on a ChatGPT generated snippet. Prompt:
    //  - provide a c++ implementation of a reader for matrix market files
    //  - modify the reader such that the output format is always a CSR matrix
    //  - add a benchmark for a sparse matrix-vector product in CUDA without CUBLAS or cusparse
    //  - please add support for the pattern type in the matrix market reader
    // Then modified to degrade performance a bit (for educational purposes) and to use the Timer class instead of CUDA event handling.
    //
     
    #include <iostream>
    #include <fstream>
    #include <sstream>
    #include <vector>
    #include <string>
    #include <stdexcept>
    #include <cuda_runtime.h>
    #include <algorithm>
     
    #include "timer.hpp"
     
    // ========== Host-side CSR reader ==========
    struct CSRMatrix {
        int rows = 0;
        int cols = 0;
        int nnz = 0;
        std::vector<int> row_ptr;
        std::vector<int> col_idx;
        std::vector<double> values;
    };
     
    CSRMatrix readMatrixMarketCSR(const std::string &filename) {
        std::ifstream fin(filename);
        if (!fin.is_open()) {
            throw std::runtime_error("Could not open file: " + filename);
        }
     
        std::string line;
        std::string banner, mtx, format, field, symmetry;
        if (!std::getline(fin, line))
            throw std::runtime_error("Empty file");
     
        std::istringstream header(line);
        header >> banner >> mtx >> format >> field >> symmetry;
     
        if (banner != "%%MatrixMarket" || mtx != "matrix")
            throw std::runtime_error("Invalid Matrix Market header");
     
        bool isSparse = (format == "coordinate");
        bool isPattern = (field == "pattern");
        bool isReal = (field == "real");
     
        if (!isPattern && !isReal)
            throw std::runtime_error("Only 'real' or 'pattern' matrices are supported");
        if (symmetry != "general")
            throw std::runtime_error("Only 'general' matrices are supported");
     
        // Skip comments
        while (std::getline(fin, line)) {
            if (line.empty() || line[0] == '%') continue;
            break;
        }
     
        int rows = 0, cols = 0, nnz = 0;
        std::istringstream dims(line);
        if (isSparse)
            dims >> rows >> cols >> nnz;
        else {
            dims >> rows >> cols;
            nnz = rows * cols;
        }
     
        std::vector<int> row_idx, col_idx;
        std::vector<double> vals;
        row_idx.reserve(nnz);
        col_idx.reserve(nnz);
        vals.reserve(nnz);
     
        if (isSparse) {
            int r, c;
            double v;
            if (isPattern) {
                // pattern matrices: only (row, col)
                while (fin >> r >> c) {
                    row_idx.push_back(r - 1);
                    col_idx.push_back(c - 1);
                    vals.push_back(1.0); // implicit value
                }
            } else {
                // real matrices: (row, col, value)
                while (fin >> r >> c >> v) {
                    row_idx.push_back(r - 1);
                    col_idx.push_back(c - 1);
                    vals.push_back(v);
                }
            }
        } else {
            // Dense (array) format
            double v;
            for (int r = 0; r < rows; ++r) {
                for (int c = 0; c < cols; ++c) {
                    if (!(fin >> v))
                        throw std::runtime_error("Unexpected end of file in dense data");
                    if (v != 0.0) {
                        row_idx.push_back(r);
                        col_idx.push_back(c);
                        vals.push_back(v);
                    }
                }
            }
            nnz = (int)vals.size();
        }
     
        // Build CSR
        CSRMatrix csr;
        csr.rows = rows;
        csr.cols = cols;
        csr.nnz = (int)vals.size();
        csr.row_ptr.assign(rows + 1, 0);
        csr.col_idx.resize(csr.nnz);
        csr.values.resize(csr.nnz);
     
        for (int r : row_idx) csr.row_ptr[r + 1]++;
        for (int i = 0; i < rows; ++i)
            csr.row_ptr[i + 1] += csr.row_ptr[i];
     
        std::vector<int> row_counter = csr.row_ptr;
        for (size_t i = 0; i < row_idx.size(); ++i) {
            int r = row_idx[i];
            int dest = row_counter[r]++;
            csr.col_idx[dest] = col_idx[i];
            csr.values[dest] = vals[i];
        }
     
        return csr;
    }
     
    // ========== CUDA Kernel ==========
    __global__ void spmv_csr_kernel_old(
        int num_rows, 
        const int *row_ptr, 
        const int *col_idx, 
        const double *vals,
        const double *x, 
        double *y)
    {
        int row = blockIdx.x * blockDim.x + threadIdx.x;
        if (row < num_rows) {
            double sum = 0.0;
            int start = row_ptr[row];
            int end = row_ptr[row + 1];
            for (int j = start; j < end; ++j)
                sum += vals[j] * x[col_idx[j]];
            y[row] = sum;
        }
    }

    __global__ void spmv_csr_kernel(
        int num_rows,
        const int *row_ptr,
        const int *col_idx,
        const double *vals,
        const double *x,
        double *y) 
    { 
        // Seperate threads into warps 
        int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32; // 0 for the first 32 threads, 1 for the next 32 ...
        int total_warps = (gridDim.x * blockDim.x + 31) / 32;  // Total warps in grid
        int lane = threadIdx.x % 32; // Position in each warp
    
        // Make shure to dont overlap with other warps
        for (int row = warp_id; row < num_rows; row += total_warps) {
            double val = 0.0;
            int row_start = row_ptr[row];
            int row_end = row_ptr[row + 1];
        
            // Same as before
            for (int jj = row_start + lane; jj < row_end; jj += 32) {
                val += vals[jj] * x[col_idx[jj]];
            }
        
            // Warp-level reduction
            for (int offset = 16; offset > 0; offset /= 2) {
                val += __shfl_down_sync(0xFFFFFFFF, val, offset);
            }
        
            // First thread in warp writes result
            if (lane == 0) {
                y[row] = val;
            }
        }
    }

     
    // ========== Benchmark ==========
    void benchmarkSpMV(const CSRMatrix &csr) {
        Timer timer;
        int rows = csr.rows, cols = csr.cols, nnz = csr.nnz;
        std::cout << "Matrix: " << rows << "x" << cols << "  nnz=" << nnz << "\n";
     
        // Allocate device memory
        int *d_rowptr, *d_colidx;
        double *d_vals, *d_x, *d_y;
        cudaMalloc(&d_rowptr, (rows + 1) * sizeof(int));
        cudaMalloc(&d_colidx, nnz * sizeof(int));
        cudaMalloc(&d_vals, nnz * sizeof(double));
        cudaMalloc(&d_x, cols * sizeof(double));
        cudaMalloc(&d_y, rows * sizeof(double));
     
        // Initialize vector x = 1.0
        std::vector<double> x(cols, 1.0);
     
        // Copy to GPU
        cudaMemcpy(d_rowptr, csr.row_ptr.data(), (rows + 1) * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(d_colidx, csr.col_idx.data(), nnz * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(d_vals, csr.values.data(), nnz * sizeof(double), cudaMemcpyHostToDevice);
        cudaMemcpy(d_x, x.data(), cols * sizeof(double), cudaMemcpyHostToDevice);
     
        // Kernel config
        int blockSize = 1024;
        int gridSize = (rows + blockSize - 1) / blockSize;
     
        // Warm-up
        spmv_csr_kernel<<<gridSize, blockSize>>>(rows, d_rowptr, d_colidx, d_vals, d_x, d_y);
        cudaDeviceSynchronize();
     
        // Benchmark
        timer.reset();
     
        const int nIters = 5;
        for (int i = 0; i < nIters; ++i) {
            spmv_csr_kernel<<<gridSize, blockSize>>>(rows, d_rowptr, d_colidx, d_vals, d_x, d_y);
        }
     
        cudaDeviceSynchronize();
        double avg_time = timer.get() / nIters;
        double gflops = 2.0 * nnz * 1e-9 / avg_time;
     
        std::cout << "Average time: " << avg_time << " ms\n";
        std::cout << "Performance: " << gflops << " GFLOP/s\n";
     
        // Cleanup
        cudaFree(d_rowptr);
        cudaFree(d_colidx);
        cudaFree(d_vals);
        cudaFree(d_x);
        cudaFree(d_y);
    }
     
    int main(int argc, char **argv) {
        if (argc < 2) {
            std::cerr << "Usage: ./mm_csr_spmv <matrix_file.mtx>\n";
            return 1;
        }
        
        std::string filename(argv[1]);
        filename += ".mtx";
     
        try {
            CSRMatrix csr = readMatrixMarketCSR(filename);
            benchmarkSpMV(csr);
        } catch (const std::exception &ex) {
            std::cerr << "Error: " << ex.what() << "\n";
            return 1;
        }
     
        return 0;
    }
     

