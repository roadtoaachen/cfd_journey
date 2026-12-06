import numpy as np
from ode import rk4, euler_explicit, euler_implicit, heun
from falling import f_lin, f_quad, v_lin, v_quad, solve_quad, vt_quad, slope

#Kiem tra mo hinh tuyen tinh
dts = np.array([2.0, 1.0, 0.5, 0.2, 0.1])
T = 20.0
v_exact = v_lin(T)
errs_rk4 = np.array([abs(rk4(f_lin, 0.0, dt, T)[1][-1] - v_exact) for dt in dts])

print(f"RK4 slope          : {slope(dts, errs_rk4):.2f}")
print(f"Error at dt = 0.1s : {errs_rk4[-1]:.2e} m/s")
#So voi Euler hien o cung buoc dt, RK$ ton gap 4 lan so lan goi ham f moi buoc nhung cho do chinh xac cao hon rat nhieu

#Khao sat hoi tu cho mo hinh bac hai
v_exact_quad = v_quad(T)
def test_conv_quad(dts, T = 20.0):
    errs = np.zeros((len(dts), 3))
    #Ham enumerate vua duyet qua tung gia tri dt trong dts vua dem chi so hang i tuong ung
    for i, dt in enumerate (dts):
        errs[i, 0] = abs(euler_explicit(f_quad, 0.0, dt, T)[1][-1] - v_exact_quad)
        errs[i, 1] = abs(euler_implicit(solve_quad, 0.0, dt, T)[1][-1] - v_exact_quad)
        errs[i, 2] = abs(heun(f_quad, 0.0, dt, T)[1][-1] - v_exact_quad)
    return [slope(dts, errs[:, j]) for j in range(3)]

#Dai 1: dt tho (giong mo hinh tuyen tinh)
#Duyet qua tung do doc s trong 3 gia tri tra ve va lam tron den 3 chu so thap phan
print("Range dt = 2.0 ... 0.1 s :", [float(round(s, 3)) for s in test_conv_quad(np.array([2.0, 1.0, 0.5, 0.2, 0.1]))])
#Dai 2: dt min hon 10 lan
print("Range dt = 0.2 ... 0.01 s :", [float(round(s, 3)) for s in test_conv_quad(np.array([0.2, 0.1, 0.05, 0.02, 0.01]))])