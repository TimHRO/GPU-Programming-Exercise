import subprocess
import matplotlib.pyplot as plt
import numpy as np
import re
import sys
import os

if len(sys.argv) < 2:
    print("Usage: python3 extract_and_plot.py <path_to_source.cpp> [start] [end] <plottitle>")
    sys.exit(1)

source_path = sys.argv[1]
N_start = int(float(sys.argv[2]))
N_stop = int(float(sys.argv[3]))
title = sys.argv[4]

if not os.path.exists(source_path):
    print(f"Error: source file {source_path} not found")
    sys.exit(1)

#N_list = np.linspace(N_start, N_stop, 15)
#N_list = [int(n) for n in N_list]
#N_list = [5, 10, 100,200,1000,5000,10000,50000,100000,1000000, 3000000, 10000000, 100000000]
k_list = np.arange(0,64)

search_pattern = re.compile(re.compile(r"Effective bandwidth:\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"))
run_times = []

for k in k_list:
    print(f"Running {source_path} with k {k}")
    result = subprocess.Popen(
        ["python3", "-u", "compile_wrapper.py",source_path, str(k)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text = True,
        bufsize=1
    )

    time = None

    for line in result.stdout:
        line = line.strip()
        print(line)

        match = search_pattern.search(line)
        if match:
            time = float(match.group(1))
            run_times.append(time)
        #print(f"Elapsed: {time}")
    print(result.stderr)
    result.wait()
    
    if time is None:
        print(f"No Elapsed found, maybee compilation error")
        #print(output)

# save to text

with open("results.txt", "a") as f:
    # Join numbers as a string separated by spaces
    numbers_str = ", ".join(str(num) for num in run_times)
    # Write line in the format: source1: 1 2 3 4 5
    f.write(f"{source_path}: {numbers_str}\n")

print(run_times)
plt.figure(figsize=(8,5))
plt.plot(k_list, run_times, marker = 'o', markersize = 2, linestyle = "-")
plt.xlabel("k")
plt.grid()
plt.ylabel("Bandwidth in GB/sec")
plt.title(title)
plt.savefig("./plots/" + title + ".pdf", 
            bbox_inches='tight',   
            dpi=300,               
            transparent=True)
