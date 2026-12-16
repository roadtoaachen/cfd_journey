import numpy as np
import matplotlib.pyplot as plt
from heat1d import L, alpha, T_amp, nx, ftcs, exact_sine, space_grid, initial

x = space_grid(L, nx)
x_exact = np.linspace(0.0, L, 201)
fig, ax = plt.subplots(figsize=(6.5, 4.5))

times = (0.0, 2.0, 5.0, 10.0)
markers = ("o", "s", "^", "d")

for t_end, mk in zip(times, markers):
    _, T_sim, t = ftcs(L, nx, alpha, 0.1, t_end, initial)
    T_exact = exact_sine(T_amp, L, alpha, 201, t_end)
    #Bien line chua thuoc tinh cua duong
    line, = ax.plot(x_exact, T_exact, "-", lw = 2, label = f"exact {t:g}s")
    #Lay thuoc tinh color cua line
    #ms: markersize
    ax.plot(x, T_sim, mk, color=line.get_color(), ms=5, label = f"sim {t:g}s")

ax.set_xlabel("Position x [m]")
ax.set_ylabel("Temperature T [C degree]")
ax.set_title("1D Heat Conduction (FTCS vs. Exact Solution)")
ax.grid(alpha = 0.3)
ax.legend()
fig.tight_layout()
fig.savefig("figures/profiles.png", dpi=150)