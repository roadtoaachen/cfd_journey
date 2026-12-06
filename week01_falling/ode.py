"""Three single-step ODE solvers for scalar equations dv/dt = f(t, v)."""
import numpy as np

#Ham dung chung cho ca 3 bo giai
#Dau _ o dau: ham noi bo, khong danh cho ben ngoai goi
def _time_grid(dt, T):
    #Tra ve so buoc n va luoi thoi gian t_0 = 0, ..., t_n = n*dt
    """Return step count n and time grid t_0 = 0, ..., t_n = n*dt."""
    #T: tong khoang thoi gian mo phong
    n = round(T/dt)
    t = np.linspace(0.0, n*dt, n+1)
    return n, t

#Bo giai Euler hien
def euler_explicit(f, v0, dt, T):
    """Explicit Euler: v[i+1] = v[i] + dt*f(t[i], v[i])."""
    n, t = _time_grid(dt, T)
    #Cap phat san 1 mang NumPy trong co kich thuoc n+1 phan tu => ghi de sau moi vong lap
    v = np.empty(n+1)
    v[0] = v0
    #Vong lap chay tu 0 den n-1
    for i in range(n):
        v[i+1] = v[i] + dt*f(t[i], v[i])
    return t, v

#Bo giai Euler an
def euler_implicit(solve, v0, dt, T):
    """Implicit Euler: v[i+1] = v[i] + dt*f(t[i+1], v[i+1])"""
    n, t = _time_grid(dt, T)
    v = np.empty(n+1)
    v[0] = v0
    for i in range(n):
        #solve la ham giai phuong trinh v[i+1] = v[i] + dt*f(t[i+1], v[i+1]) do an v[i+1] nam o ca 2 ve ptrinh
        #Ham solve chi phu thuoc vao v[i] va dt do van toc trong cac mo hinh roi deu khong phu thuoc vao bien thoi gian
        v[i+1] = solve(v[i], dt)
    return t, v

#Bo giai Heun
def heun(f, v0, dt, T):
    """Heun: explicit predictor, slope-averaged corrector."""
    n, t = _time_grid(dt, T)
    v = np.empty(n+1)
    v[0] = v0
    for i in range(n):
        k1 = f(t[i], v[i])
        v_temp = v[i] + dt*k1
        k2 = f(t[i+1], v_temp)
        v[i+1] = v[i] + 0.5*dt*(k1+k2)
    return t, v

#Do do doc hoi tu
def rk4(f, v0, dt, T):
    n, t = _time_grid(dt, T)
    v = np.empty(n+1)
    v[0] = v0
    for i in range(n):
        k1 = f(t[i], v[i])
        k2 = f(t[i] + 0.5*dt, v[i] + 0.5*dt*k1)
        k3 = f(t[i] + 0.5*dt, v[i] + 0.5*dt*k2)
        k4 = f(t[i] + dt, v[i] + dt*k3)
        v[i+1] = v[i] + dt*(k1 + 2*k2 + 2*k3 + k4)/(6.0)
    return t, v