#include "ocl-error.hpp"
#include "timer.hpp"
#include <CL/cl.h>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

std::string generate_kernel_ const char *kernel_source = R"CLC(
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
  Timer timer;

  int N = 100000;
  if (argc > 1)
    N = std::atoi(argv[1]);
  std::cout << "Running with N=" << N << std::endl;

  double *x = (double *)malloc(N * sizeof(double));
  double *y = (double *)malloc(N * sizeof(double));
  for (int i = 0; i < N; ++i) {
    x[i] = 2.0;
    y[i] = 1.0;
  }

  // variable for error checking
  cl_int err;
  cl_uint num_platforms;
  OPENCL_ERR_CHECK(clGetPlatformIDs(0, nullptr, &num_platforms));
  std::vector<cl_platform_id> platforms(num_platforms);
  std::cout << "Found " << num_platforms
            << " plattforms with the following hex Ids" << std::endl;

  OPENCL_ERR_CHECK(clGetPlatformIDs(num_platforms, platforms.data(), nullptr));
  for (const auto &which : platforms) {
    std::cout << which << std::endl;
  }
  cl_platform_id platform = platforms[0];
  // only platform 0 has a GPU

  cl_uint num_devices;
  OPENCL_ERR_CHECK(
      clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 0, nullptr, &num_devices));
  std::vector<cl_device_id> devices(num_devices);
  std::cout << "Found " << num_devices << " GPU devices on platform "
            << platform << "with hex Ids" << std::endl;
  OPENCL_ERR_CHECK(clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, num_devices,
                                  devices.data(), nullptr));
  for (const auto &which : devices) {
    std::cout << which << std::endl;
  }
  cl_device_id device = devices[0];

  char device_name[64];
  size_t device_name_len = 0;
  OPENCL_ERR_CHECK(clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof(char) * 63,
                                   device_name, &device_name_len));

  std::cout << "Using the following device: " << device_name << std::endl;
  cl_context context =
      clCreateContext(nullptr, 1, &device, nullptr, nullptr, &err);
  OPENCL_ERR_CHECK(err);
  cl_command_queue queue = clCreateCommandQueue(context, device, 0, &err);
  OPENCL_ERR_CHECK(err);

  cl_mem d_x = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                              N * sizeof(double), x, &err);
  OPENCL_ERR_CHECK(err);
  cl_mem d_y = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                              N * sizeof(double), y, &err);
  OPENCL_ERR_CHECK(err);

  int threads_per_block = 256;
  int num_blocks = (N + threads_per_block - 1) / threads_per_block;

  cl_mem d_block_result = clCreateBuffer(
      context, CL_MEM_READ_WRITE, num_blocks * sizeof(double), nullptr, &err);
  OPENCL_ERR_CHECK(err);
  cl_mem d_total_result =
      clCreateBuffer(context, CL_MEM_READ_WRITE, sizeof(double), nullptr, &err);
  OPENCL_ERR_CHECK(err);

  cl_program program =
      clCreateProgramWithSource(context, 1, &kernel_source, nullptr, &err);
  OPENCL_ERR_CHECK(err);
  err = clBuildProgram(program, 1, &device, nullptr, nullptr, nullptr);
  if (err != CL_SUCCESS) {
    size_t log_size;
    clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, nullptr,
                          &log_size);
    std::vector<char> log(log_size);
    clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, log_size,
                          log.data(), nullptr);
    std::cerr << log.data() << std::endl;
    return EXIT_FAILURE;
  }

  cl_kernel kernel_partial = clCreateKernel(program, "partial_dot", &err);
  OPENCL_ERR_CHECK(err);
  cl_kernel kernel_sum = clCreateKernel(program, "sum_partial", &err);
  OPENCL_ERR_CHECK(err);

  OPENCL_ERR_CHECK(clSetKernelArg(kernel_partial, 0, sizeof(cl_mem), &d_x));
  OPENCL_ERR_CHECK(clSetKernelArg(kernel_partial, 1, sizeof(cl_mem), &d_y));
  OPENCL_ERR_CHECK(
      clSetKernelArg(kernel_partial, 2, sizeof(cl_mem), &d_block_result));
  OPENCL_ERR_CHECK(clSetKernelArg(kernel_partial, 3, sizeof(int), &N));

  OPENCL_ERR_CHECK(
      clSetKernelArg(kernel_sum, 0, sizeof(cl_mem), &d_block_result));
  OPENCL_ERR_CHECK(
      clSetKernelArg(kernel_sum, 1, sizeof(cl_mem), &d_total_result));
  OPENCL_ERR_CHECK(clSetKernelArg(kernel_sum, 2, sizeof(int), &num_blocks));

  size_t global_size = num_blocks * threads_per_block;
  size_t local_size = threads_per_block;

  // warmp up
  OPENCL_ERR_CHECK(clEnqueueNDRangeKernel(queue, kernel_partial, 1, nullptr,
                                          &global_size, &local_size, 0, nullptr,
                                          nullptr));
  OPENCL_ERR_CHECK(clFinish(queue));
  OPENCL_ERR_CHECK(clEnqueueNDRangeKernel(queue, kernel_sum, 1, nullptr,
                                          &local_size, &local_size, 0, nullptr,
                                          nullptr));
  OPENCL_ERR_CHECK(clFinish(queue));

  // timed kernel call
  timer.reset();
  OPENCL_ERR_CHECK(clEnqueueNDRangeKernel(queue, kernel_partial, 1, nullptr,
                                          &global_size, &local_size, 0, nullptr,
                                          nullptr));
  OPENCL_ERR_CHECK(clFinish(queue));
  OPENCL_ERR_CHECK(clEnqueueNDRangeKernel(queue, kernel_sum, 1, nullptr,
                                          &local_size, &local_size, 0, nullptr,
                                          nullptr));
  OPENCL_ERR_CHECK(clFinish(queue));

  double final_result;
  OPENCL_ERR_CHECK(clEnqueueReadBuffer(queue, d_total_result, CL_TRUE, 0,
                                       sizeof(double), &final_result, 0,
                                       nullptr, nullptr));

  std::cout << "Elapsed: " << timer.get() << " s\n";
  std::cout << "Result: " << final_result << std::endl;

  // Cleanup
  clReleaseMemObject(d_x);
  clReleaseMemObject(d_y);
  clReleaseMemObject(d_block_result);
  clReleaseMemObject(d_total_result);
  clReleaseKernel(kernel_partial);
  clReleaseKernel(kernel_sum);
  clReleaseProgram(program);
  clReleaseCommandQueue(queue);
  clReleaseContext(context);

  free(x);
  free(y);

  return 0;
}
