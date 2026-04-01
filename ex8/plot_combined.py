import matplotlib.pyplot as plt
import numpy as np

k_list = [10,100,1000,10000,100000,1000000,10000000]
#k_list = [k**2 for k in k_list]
#k_list = [200,500,1000,10000]
#fx = [elem * 1e-3 for elem in k_list]
#logx = [np.log(elem) for elem in k_list]

t1_list = [2.3e-05, 2.2e-05, 2.3e-05, 2.6e-05, 4e-05, 0.000205, 0.001809]
t2_list = [7e-06, 9e-06, 5.2e-05, 0.000371, 0.005655, 0.036493, 0.365193]
t3_list = [3.3e-05, 3.2e-05, 3.5e-05, 4e-05, 4.4e-05, 0.000218, 0.000646]
t4_list = [3.2e-05, 3.5e-05, 3.3e-05, 3.1e-05, 7.4e-05, 0.000156, 0.000681]
t5_list = [4.8e-05, 4.9e-05, 5.1e-05, 5.1e-05, 0.000182, 0.00102, 0.006057]
t6_list = [3.3e-05, 3.3e-05, 3.4e-05, 3.3e-05, 5.1e-05, 0.000209, 0.001783]
t7_list = [0.000138, 0.000131, 0.000141, 0.000131, 0.000134, 0.00028, 0.000723]


title = "Performance of CUDA and OpenCL dot product"

plt.figure(figsize=(8,5))

plt.loglog(k_list, t1_list, marker = 'o', markersize = 2, linestyle = "-", label = "CUDA")
#plt.loglog(k_list, t2_list, marker = 'o', markersize = 2, linestyle = "-", label = "Boost uBLAS")
#plt.loglog(k_list, t3_list, marker = 'o', markersize = 2, linestyle = "-", label = "Thrust")
#plt.loglog(k_list, t4_list, marker = 'o', markersize = 2, linestyle = "-", label = "VexCL")
#plt.loglog(k_list, t5_list, marker = 'o', markersize = 2, linestyle = "-", label = "ViennaCL")
plt.loglog(k_list, t6_list, marker = 'o', markersize = 2, linestyle = "-", label = "openCL")
#plt.loglog(k_list, t7_list, marker = 'o', markersize = 2, linestyle = "-", label = "Bost Compute")
#plt.loglog(k_list, t3_list, marker = 'o', markersize = 2, linestyle = "-", label = "CG on GPU")
#plt.loglog(k_list, fx, linestyle = "--", label="f(x)=x")
plt.xlabel("N")
plt.grid(True, which="both")
plt.legend()
plt.ylabel("elapsed time in seconds")
plt.title(title)
plt.savefig("./plots/" + title + ".pdf", 
            bbox_inches='tight',   
            dpi=300,               
            transparent=True)