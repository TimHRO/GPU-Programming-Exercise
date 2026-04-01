#include "ocl-error.hpp"
#include "timer.hpp"
#include <CL/cl.h>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

// Original kernel stays exactly the same
const char *kernel_source = R"CLC(
__kernel void partial_dot(__global const double* a,
                          __global const double* b,
                          __global double* partial_result,
                          int n)
{
    __local double shared_memory[256];

    int global_indx = get_group_id(0) * get_local_size(0) + get_local_id(0);
    int threadIdx_x = get_local_id(0);
    int blockDim_x = get_local_size(0);
    int blockIdx_x = get_group_id(0);

    shared_memory[threadIdx_x] = 0.0;

    if(global_indx < n) {
        double xp = a[global_indx] + b[global_indx];
        double xm = a[global_indx] - b[global_indx];
        shared_memory[threadIdx_x] = xp * xm;
    }

    for(int stride = blockDim_x / 2; stride > 0; stride /= 2) {
        barrier(CLK_LOCAL_MEM_FENCE);
        if(threadIdx_x < stride)
            shared_memory[threadIdx_x] += shared_memory[threadIdx_x + stride];
    }

    if(threadIdx_x == 0) {
        partial_result[blockIdx_x] = shared_memory[0];
    }
}

__kernel void sum_partial(__global const double* block_result,
                          __global double* total_result,
                          int num_blocks)
{
    __local double shared_memory[256];

    int threadIdx_x = get_local_id(0);
    int blockDim_x = get_local_size(0);

    shared_memory[threadIdx_x] = 0.0;
    barrier(CLK_LOCAL_MEM_FENCE);

    for(int i = threadIdx_x; i < num_blocks; i += blockDim_x) {
        shared_memory[threadIdx_x] += block_result[i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    for(int stride = blockDim_x / 2; stride > 0; stride /= 2) {
        barrier(CLK_LOCAL_MEM_FENCE);
        if(threadIdx_x < stride) {
            shared_memory[threadIdx_x] += shared_memory[threadIdx_x + stride];
        }
    }

    if(threadIdx_x == 0) {
        *total_result = shared_memory[0];
    }
}
)CLC";

int main(int argc, char **argv) {

  std::vector<int> M_values = {1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100};

  // Initialize OpenCL once
  cl_int err;
  cl_uint num_platforms;
  OPENCL_ERR_CHECK(clGetPlatformIDs(0, nullptr, &num_platforms));
  std::vector<cl_platform_id> platforms(num_platforms);
  OPENCL_ERR_CHECK(clGetPlatformIDs(num_platforms, platforms.data(), nullptr));
  cl_platform_id platform = platforms[0];

  cl_uint num_devices;
  OPENCL_ERR_CHECK(
      clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 0, nullptr, &num_devices));
  std::vector<cl_device_id> devices(num_devices);
  OPENCL_ERR_CHECK(clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, num_devices,
                                  devices.data(), nullptr));
  cl_device_id device = devices[0];

  cl_context context =
      clCreateContext(nullptr, 1, &device, nullptr, nullptr, &err);
  OPENCL_ERR_CHECK(err);

  // Warm up - one compilation
  {
    cl_program warmup_program =
        clCreateProgramWithSource(context, 1, &kernel_source, nullptr, &err);
    OPENCL_ERR_CHECK(err);
    err = clBuildProgram(warmup_program, 1, &device, nullptr, nullptr, nullptr);
    clReleaseProgram(warmup_program);
  }

  // Timed compilations
  for (int M : M_values) {
    Timer timer;

    // Create M copies of the kernel with different names
    std::string multi_kernel_source;
    for (int i = 0; i < M; i++) {
      // Create first kernel
      std::string kernel1 =
          "__kernel void partial_dot_" + std::to_string(i) +
          "(__global const double* a,\n                          __global "
          "const double* b,\n                          __global double* "
          "partial_result,\n                          int n)\n{\n    __local "
          "double shared_memory[256];\n\n    int global_indx = get_group_id(0) "
          "* get_local_size(0) + get_local_id(0);\n    int threadIdx_x = "
          "get_local_id(0);\n    int blockDim_x = get_local_size(0);\n    int "
          "blockIdx_x = get_group_id(0);\n\n    shared_memory[threadIdx_x] = "
          "0.0;\n\n    if(global_indx < n) {\n        double xp = "
          "a[global_indx] + b[global_indx];\n        double xm = "
          "a[global_indx] - b[global_indx];\n        "
          "shared_memory[threadIdx_x] = xp * xm + " +
          std::to_string(M) + " - " + std::to_string(M) +
          ";\n    }\n\n    for(int stride "
          "= blockDim_x / 2; stride > 0; stride /= 2) {\n        "
          "barrier(CLK_LOCAL_MEM_FENCE);\n        if(threadIdx_x < stride)\n   "
          "         shared_memory[threadIdx_x] += shared_memory[threadIdx_x + "
          "stride];\n    }\n\n    if(threadIdx_x == 0) {\n        "
          "partial_result[blockIdx_x] = shared_memory[0];\n    }\n}\n\n";

      // Create second kernel
      std::string kernel2 =
          "__kernel void sum_partial_" + std::to_string(i) +
          "(__global const double* block_result,\n                          "
          "__global double* total_result,\n                          int "
          "num_blocks)\n{\n    __local double shared_memory[256];\n\n    int "
          "threadIdx_x = get_local_id(0);\n    int blockDim_x = "
          "get_local_size(0);\n\n    shared_memory[threadIdx_x] = 0.0;\n    "
          "barrier(CLK_LOCAL_MEM_FENCE);\n\n    for(int i = threadIdx_x; i < "
          "num_blocks; i += blockDim_x) {\n        shared_memory[threadIdx_x] "
          "+= block_result[i] + " +
          std::to_string(M) + " - " + std::to_string(M) +
          ";\n    }\n    barrier(CLK_LOCAL_MEM_FENCE);\n\n   "
          " for(int stride = blockDim_x / 2; stride > 0; stride /= 2) {\n      "
          "  barrier(CLK_LOCAL_MEM_FENCE);\n        if(threadIdx_x < stride) "
          "{\n            shared_memory[threadIdx_x] += "
          "shared_memory[threadIdx_x + stride];\n        }\n    }\n\n    "
          "if(threadIdx_x == 0) {\n        *total_result = shared_memory[0];\n "
          "   }\n}\n\n";
      // Concatenate strings to one kernel
      multi_kernel_source += kernel1 + kernel2;
    }

    const char *source_str = multi_kernel_source.c_str();

    timer.reset();

    // Create and build program
    cl_program program =
        clCreateProgramWithSource(context, 1, &source_str, nullptr, &err);
    OPENCL_ERR_CHECK(err);

    err = clBuildProgram(program, 1, &device, nullptr, nullptr, nullptr);

    double compilation_time = timer.get();

    if (err != CL_SUCCESS) {
      std::cerr << "Build failed for M=" << M << std::endl;
      clReleaseProgram(program);
      continue;
    }

    std::cout << compilation_time << ", ";

    clReleaseProgram(program);
  }

  std::cout << "\n";

  // Cleanup
  clReleaseContext(context);

  return 0;
}
