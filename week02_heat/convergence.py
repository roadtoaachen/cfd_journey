import numpy as np
from heat1d import (initial, ftcs, exact_sine, diffusion_number, alpha, L, T_amp)
import matplotlib.pyplot as plt

def error_max(L, nx, alpha, dt, t_end, n, initial, T_amp):
    """Maximum absolute error |T_numerical - T_exact| across the entire rod at the final time."""
    _, T_sim, ndt = ftcs(L, nx, alpha, dt, t_end, initial)
    T_exact = exact_sine(T_amp, L, alpha, nx, ndt)
    return np.max(np.abs(T_sim - T_exact))

def study(nxs, t_end, r):
    """Refine the grid with fixed r; return an array of rows (dx, dt, n_steps, error)."""
    rows = []
    for nx in nxs:
        dx = L/(nx-1)
        dt = r*dx**2/alpha
        n = round(t_end/dt)
        err = error_max(L, nx, alpha, dt, t_end, n, initial, T_amp)
        rows.append((dx, dt, n, err))
    return np.array(rows)

def slope(nxs, t_end, r):
    """Convergence order: slope of log(err) vs. log(dx)."""
    data = study(nxs, t_end, r)
    errs = data[:, 3]
    p, _ = np.polyfit(np.log(data[:, 0]), np.log(errs), 1)
    return p

if __name__ == "__main__":
    nxs = [11, 21, 41, 81]
    print("dx           dt       step       error")
    data = study(nxs, 5.0, 0.4)
    p = slope(nxs, 5.0, 0.4)
    for row in data:
        print(f"{1e3*row[0]:5.2f}     {row[1]:.4f}     {int(row[2]):4d}{row[3]:12.4f}")
    print(f"Slope (convergence order in dx) = {p:.2f}")

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.loglog(data[:, 0]*1e3, data[:, 3], "--", label=f"FTCS, r = 0.4 (slope {p:.2f})")
    ref = data[0, 3]*(data[:, 0]/data[0, 0])**2
    ax.loglog(data[:, 0]*1e3, ref, "-", label="2nd-order reference")
    ax.set_xlabel("Grid spacing dx [mm]")
    ax.set_ylabel("Maximum error at t = 5 s [°C]")
    ax.set_title("Spatial Convergence of the FTCS Scheme")
    ax.grid(True, which="both", alpha = 0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig("figures/convergence_dx.png", dpi=150)

    nx_s = [11, 21, 41]
    print("\nKeep dt = 0.1 s fixed, refine grid:")
    print("nx     r         error")
    for nx in nx_s:
        _, T_sim, _ = ftcs(L, nx, alpha, 0.1, 5.0, initial)
        T_exact = exact_sine(T_amp, L, alpha, nx, 5.0)
        err = np.max(np.abs(T_sim - T_exact))
        r = diffusion_number(nx, 0.1, L, alpha)
        print(f"{nx}  {r:.4f} {err:12.4f}")