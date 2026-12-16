"""Lab 2: Experimental stability threshold search for the 1D FTCS scheme."""
import numpy as np
from heat1d import alpha, L, T_amp, nx, ftcs, initial, diffusion_number, initial_pulse

dx = L/(nx-1)
#Nguong dt ly thuyet:
dt_theory = 0.5*dx**2/alpha

def run_steps(r, n_steps, initial_pulse):
    """Run FTCS for n_steps with a given diffusion number r and square pulse initial condition."""
    dt = r*dx**2/alpha
    t_end = n_steps*dt
    _, T, _ = ftcs(L, nx, alpha, dt, t_end, initial_pulse)
    return T

#Ham kiem tra co gia tri vuot qua muc cho phep khong
def violates_max_principle(T, tol=1e-9):
    """Return True if T contains non-finite values or falls outside [0, T_amp]."""
    #Kiem tra trong mang T co gia tri vo cung hay nan khong
    if not np.all(np.isfinite(T)):
        return True
    return T.max() > T_amp + tol or T.min() < 0.0 - tol

def find_critical_r(lo=0.3, hi=1.0, n_steps=400, iters=30):
    """Use bisection search to find the critical diffusion number r_c."""
    for _ in range(iters):
        mid = 0.5*(lo+hi)
        if violates_max_principle(run_steps(mid, n_steps, initial_pulse)):
            hi = mid
        else:
            lo = mid
    return 0.5*(lo+hi)

if __name__ == "__main__":
    print(f"dx = {dx:.4f}m, theoretical dt = {dt_theory:.4f}s")
    print("\n Sweep dt, 80 steps, square pulse: ")
    print("dt      r       max |T|            min T")
    for dt in [0.05, 0.10, 0.12, 0.125, 0.13, 0.15, 0.20]:
        r = diffusion_number(nx, dt, L, alpha)
        _, T, _ = ftcs(L, nx, alpha, dt, 80*dt, initial_pulse)
        print(f"{dt:.2f}  {r:.4f}  {np.abs(T).max():12.4e}     {T.min():12.4e}")

    print("\nBisection search for critical r:")
    print(f"   r_c = {find_critical_r():.4f}")