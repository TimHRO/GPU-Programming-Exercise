# Usage: python3 convert.py < CUDA.cpp > HIP.cpp


import sys
import re


cuda_code = sys.stdin.read()

hip_code = cuda_code

hip_code = hip_code.replace('#include "cuda_errchk.hpp"', '#include "hip/hip_runtime.h"')
hip_code = hip_code.replace('CUDA_ERRCHK(', 'HIP_ASSERT(')

# insert define at top of file, could be more sophisticated
hip_code = '#define HIP_ASSERT(x) (assert((x) == hipSuccess))\n\n#include "hip/hip_runtime.h"' + hip_code
# Replace CUDA calls
hip_code = hip_code.replace('cudaMalloc', 'hipMalloc')
hip_code = hip_code.replace('cudaMemcpy', 'hipMemcpy')
hip_code = hip_code.replace('cudaMemcpyHostToDevice', 'hipMemcpyHostToDevice')
hip_code = hip_code.replace('cudaMemcpyDeviceToHost', 'hipMemcpyDeviceToHost')
hip_code = hip_code.replace('cudaFree', 'hipFree')
hip_code = hip_code.replace('cudaDeviceSynchronize', 'hipDeviceSynchronize')
hip_code = hip_code.replace('cudaDeviceReset', 'hipDeviceReset')

for call in [
    'hipMalloc',
    'hipMemcpy',
    'hipFree',
    'hipDeviceSynchronize',
    'hipDeviceReset',
]:
    hip_code = re.sub(
        rf'\b{call}\s*\(([^;]*)\);',
        rf'HIP_ASSERT({call}(\1));',
        hip_code
    )

# Regex passtern to match <<<512.512>>>
# Can not apply this kernel launches with shared memory arguments
pattern = r'(\w+)\s*<<<\s*([^,]+)\s*,\s*([^>]+)\s*>>>\s*\('

def replace_kernel_launch(match):
    kernel_name = match.group(1)
    gridDim = match.group(2).strip()
    blockDim = match.group(3).strip()
    return f'hipLaunchKernelGGL({kernel_name}, {gridDim}, {blockDim}, 0, 0, '

# Apply the regex replacement
hip_code = re.sub(pattern, replace_kernel_launch, hip_code)

# Output to console such that it can be piped to file
sys.stdout.write(hip_code)