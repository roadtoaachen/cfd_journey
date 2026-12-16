"""1D heat equation solved with the FTCS scheme (Forward Time, Central Space)."""
import numpy as np

#------THAM SO VAT LY------

#Do khuech tan nhiet alpha     [m^2/s]
alpha = 1.0e-4        

#Chieu dai thanh kim loai      [m]
L = 0.1

#Nhiet do ban dau tai chinh giua thanh kim loai    [do C]
T_amp = 100.0

#So nut                        [nut]
nx = 21

#Luoi khong gian phan bo nhiet do
def space_grid(L, nx):
    """Create a 1D uniform spatial grid of nx points from 0 to L."""
    x = np.linspace(0.0, L, nx)
    return x

#Ham phan bo nhiet do tai t = 0
def initial(nx, T_amp, L):
    """Sinusoidal initial condition: has an exact analytical solution."""
    x = space_grid(L, nx)
    return T_amp*np.sin(np.pi*x/L)

#Ham cho xung vuong
def initial_pulse(nx, T_amp, L):
    """Square pulse: middle section of the rod (0.4L to 0.6L) at 100 °C, elsewhere 0 °C."""
    #Chon tat ca cac nut luoi ca khoang cach den tam thanh <= 0.1L
    in_pulse = np.abs(space_grid(L, nx)-0.5*L) <= 0.1*L*(1.0+1e-9)
    #Tra ve 1 mang numpy co kich thuoc bang x, cac nut nam trong khoang da chon duoc gan 100 do, cac nut con lai la 0 do.
    return np.where(in_pulse, T_amp, 0.0)

#Ham tinh so khuech tan r:
def diffusion_number(nx, dt, L, alpha):
    """Diffusion number r = alpha * dt / dx^2 for a grid of nx points."""
    dx = L/(nx-1)
    return alpha*dt/(dx**2)

def ftcs(L, nx, alpha, dt, t_end, initial):
    """Solve T_t = alpha * T_xx using FTCS, with both ends held at 0 °C.
    Returns (x, T, t_final) where t_final = n * dt and n = round(t_end / dt).
    """
    x = space_grid(L, nx)
    dx = L/(nx-1)

    n = round(t_end/dt)

    r = alpha*dt/(dx**2)

    T = initial(nx, T_amp, L)
    T[0] = 0.0
    T[-1] = 0.0
    for _ in range(n):
        T_new = T.copy()
        T_new[1:-1] = T[1:-1] + r*(T[2:] - 2*T[1:-1] + T[:-2])
        T = T_new
    return x, T, n*dt

#Ham tinh nghiem chinh xac:
def exact_sine(T_amp, L, alpha, nx, t):
    """Exact analytical solution for the sinusoidal initial condition with ends held at 0 °C."""
    x = space_grid(L, nx)
    return T_amp*np.sin(np.pi*x/L)*np.exp(-alpha*(np.pi)**2*t/(L**2))

if __name__ == "__main__":

    #Ket qua chinh xac tren toan thanh tai t = 5s:
    exact = exact_sine(T_amp, L, alpha, nx, 5.0)

    #Ket qua mo phong tren toan thanh tai t = 5s:
    _, simulate, _ = ftcs(L, nx, alpha, 0.1, 5.0, initial)

    np.set_printoptions(precision=4, suppress=True)
    print("T at rod center (exact): ", exact[10])
    print("T at rod center (numerical): ", simulate[10])