"""Lab 4: Automatic verification checks for ODE solvers and skydiver models."""
import numpy as np
from ode import euler_explicit, euler_implicit, heun
from falling import (f_lin, f_quad, solve_lin, solve_quad,
                     vt_lin, vt_quad, convergence, slope)

#Kiem tra bac hoi tu
data = convergence()
dts = data[:, 0]
p_exp = slope(dts, data[:, 1])
p_imp = slope(dts, data[:, 2])
p_heun = slope(dts, data[:, 3])
assert abs(p_exp - 1.0) < 0.1, f"Expected slope ~1, got {p_exp:.3f}"
assert abs(p_imp - 1.0) < 0.1, f"Expected slope ~1, got {p_imp:.3f}"
assert abs(p_heun - 2.0) < 0.15, f"Expected slope ~2, got {p_heun:.3f}"

#Kiem tra doi chieu tinh tay
_, v = euler_explicit(f_lin, 0.0, 15.0, 45.0)
#v[1:]: cat bo phan tu dau tien, so sanh voi danh sach tinh tay
#atol=0.01: sai so tuyet doi
assert np.allclose(v[1:], [147.15, -50.58, 215.12], atol=0.01), (
    f"Explicit Euler mismatch: got {v[1:]}"
)

#Kiem tra tinh on dinh vo dieu kien cua Euler an
_, v = euler_implicit(solve_lin, 0.0, 15.0, 150.0)
assert np.all(v[1:] > 0.0), f"Implicit Euler gave negative velocity"
assert abs(v[-1] - vt_lin) < 0.5, f"Implicit Euler did not converge to v_t: {v[-1]:.2f}"

#Kiem tra hoi tu ve van toc toi han tren mo hinh bac hai
for solver, arg in [
    (euler_explicit, f_quad),
    (euler_implicit, solve_quad),
    (heun, f_quad)
]:
    _, v = solver(arg, 0.0, 0.05, 100.0)
    assert abs(v[-1] - vt_quad) < 1e-3, (
        f"{solver.__name__} failed quadratic v_t: got {v[-1]:.4f}, expected {vt_quad:.4f}"
    )
print("All checks passed")