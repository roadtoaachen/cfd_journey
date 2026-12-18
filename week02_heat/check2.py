"""Week 2 self-check: run `python check2.py`. Every assert must pass."""
import numpy as np
from heat1d import (initial, initial_pulse, ftcs, 
                    exact_sine, diffusion_number, space_grid, 
                    alpha, L, T_amp)
from stability import run_steps, violates_max_principle, find_critical_r
from convergence import error_max, study, slope

#Kiem tra dieu kien thoi gian dau
_, T_sim, ndt = ftcs(L, 21, alpha, 0.1, 0.0, initial)
T = exact_sine(T_amp, L, alpha, 21, ndt)
assert ndt == 0 and np.allclose(T, T_sim, atol = 1e-12), "t_end = 0.0 is incorrect"

#Ham dieu kien dau gan cho ca thanh co nhiet do T_amp => dieu kien bien bi vi pham
# => Neu trong ham ftcs khong thiet lap dieu kien dau thi bao loi
def all_hot(nx, T_amp, L):
    x = space_grid(L, nx)
    return np.full_like(x, T_amp)

#Kiem tra bien = 0.0 (kiem tra truong hop ca thanh duoc gan bang 0.0)
_, T_sim, ndt = ftcs(L, 21, alpha, 0.1, 0.0, all_hot)
assert T_sim[0] == 0.0 and T_sim[-1] == 0.0 and T_sim[10] == T_amp, "boundaries are not forced to 0 °C"

#Kiem tra tinh doi xung: xung doi xung thi nghiem doi xung
_, T_sim, _ = ftcs(L, 21, alpha, 0.1, 5.0, initial_pulse)
assert np.allclose(T_sim, T_sim[::-1], atol = 1e-10), "solution lost symmetry"

#Kiem tra voi sai so
_, T_sim, ndt = ftcs(L, 21, alpha, 0.1, 5.0, initial)
T = exact_sine(T_amp, L, alpha, 21, ndt)
n = round(5.0/0.1)
err = error_max(L, 21, alpha, 0.1, 5.0, n, initial, T_amp)
assert 0.08 < err < 0.095, f"error {err:.4e} is far from 8.71e-2"

#Kiem tra do doc hoi tu
nxs = [11, 21, 41, 81]
p = slope(nxs, 5.0, 0.4)
assert abs(p-2) < 0.1, f"slope {p:.3f}, expected ~2"

#Kiem tra on dinh dung o r <= 1/2
for r in (0.2, 0.4, 0.5):
    T = run_steps(r, 400, initial_pulse)
    assert not violates_max_principle(T), f"r = {r} should be stable"
for r in (0.6, 0.8):
    T = run_steps(r, 400, initial_pulse)
    assert violates_max_principle(T), f"r = {r} should be unstable"

#Tim nguong on dinh voi 2000 buoc
r_c = find_critical_r(n_steps = 2000)
assert 0.50 <= r_c <= 0.51, f"r_c = {r_c:.4f}"

#Kiem tra so buoc lam tron
_, _, ndt = ftcs(L, 21, alpha, 0.1, 4.3, initial)
assert abs(ndt - 4.3) < 1e-12, f"t_final = {ndt}, expected 4.3 (you may have used int instead of round)"

print(f"Convergence slope {p:.3f}, r_c = {r_c:.4f}")
print("All checks passed")