import matplotlib.pyplot as plt
import numpy as np

k_list = []
n = 16
while n < 10000:
    k_list.append(n)
    n *= 2
#k_list = [k**2 for k in k_list]
#k_list = [200,500,1000,10000]
#fx = [elem * 1e-3 for elem in k_list]
#logx = [np.log(elem) for elem in k_list]

t1_list = [7e-06, 7e-06, 6e-06, 7e-06, 8e-06, 1.5e-05, 6.5e-05, 0.000263, 0.001022, 0.004124]
t2_list = [7e-06, 7e-06, 7e-06, 8e-06, 9e-06, 1.4e-05, 5.8e-05, 0.000216, 0.000837, 0.00334]
t3_list = [7e-06, 7e-06, 7e-06, 7e-06, 9e-06, 1.5e-05, 6.4e-05, 0.000262, 0.001019, 0.004128]
t4_list = [7e-06, 7e-06, 7e-06, 7e-06, 9e-06, 1.5e-05, 5.8e-05, 0.000216, 0.000835, 0.003338]
t5_list = [0.682667, 2.048, 10.9227, 37.4491, 131.072, 279.62, 258.111, 257.122, 261.633, 260.175]
t6_list = [0.682667, 2.34057, 9.36229, 32.768, 116.508, 279.62, 289.262, 310.689, 321.48, 322.058]
t7_list = [360,360,360,360,360,360,360,360,360,360]



title = "Bandwidth of tiled and non-tiled matrix transpose"

plt.figure(figsize=(8,5))

#plt.loglog(k_list, t1_list, marker = 'o', markersize = 2, linestyle = "solid", label = "CUDA", color = "red")
#plt.loglog(k_list, t2_list, marker = 'o', markersize = 2, linestyle = "solid", label = "CUDA tiled", color="blue")
#plt.loglog(k_list, t3_list, marker = 'o', markersize = 2, linestyle = "dotted", label = "HIP", color = "green")
#plt.loglog(k_list, t4_list, marker = 'o', markersize = 2, linestyle = "dotted", label = "HIP tiled", color="yellow")
plt.loglog(k_list, t5_list, marker = 'o', markersize = 2, linestyle = "-", label = "CUDA")
plt.loglog(k_list, t6_list, marker = 'o', markersize = 2, linestyle = "-", label = "CUDA Tiled")
plt.loglog(k_list, t7_list, marker = 'o', markersize = 2, linestyle = "--", label = "Maximum Bandwidth")
#plt.loglog(k_list, t7_list, marker = 'o', markersize = 2, linestyle = "-", label = "Bost Compute")
#plt.loglog(k_list, t3_list, marker = 'o', markersize = 2, linestyle = "-", label = "CG on GPU")
#plt.loglog(k_list, fx, linestyle = "--", label="f(x)=x")
plt.xlabel("N")
plt.grid(True, which="both")
plt.legend()
plt.ylabel("Bandwidth in GB/sec")
plt.title(title)
plt.savefig("./plots/" + title + ".pdf", 
            bbox_inches='tight',   
            dpi=300,               
            transparent=True)