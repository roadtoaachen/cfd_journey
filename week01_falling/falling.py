"""Lab 3: Skydiver model, convergence analysis and plotting"""
import numpy as np
import matplotlib.pyplot as plt
#Goi 3 bo giai tu ode.py
from ode import euler_explicit, euler_implicit, heun

#--------THAM SO VAT LY----------

#Gia toc trong truong [m/s^2]
g = 9.81
#Khoi luong nguoi nhay [kg]
m = 80
#He so can tuyen tinh [kg/s]
c = 12.5
#He so can bac hai [kg/m]
c_d = 0.25

#Hang so thoi gian [s]
t_const = m/c
#Van toc gioi han - mo hinh tuyen tinh [m/s]
vt_lin = m*g/c
#Van toc gioi han - mo hinh bac hai [m/s]
vt_quad = np.sqrt(m*g/c_d)

#---------DAO HAM CUA V - HAM F-------
#Ham f khong dung vt vi van toc gioi han chi tom tai khi trong luc va cac he so can deu la hang so
# => khong dung duoc voi cac mo hinh thay doi

#Ham f cho mo hinh tuyen tinh
def f_lin(t, v):
    return g - (c/m)*v

#Ham f cho mo hinh bac hai
def f_quad(t, v):
    #Dung v*np.abs(v) de dam bao dung chieu cua luc can:
    #Neu bung du qua som hoac buoc nhay dt qua lon => van toc am => vat/nguoi bay nguoc len troi
    # => chieu cua luc can thay doi 
    return g - (c_d/m)*v*np.abs(v)

#---------NGHIEM CHINH XAC----------

#Nghiem chinh xac cho mo hinh tuyen tinh
def v_lin(t):
    return vt_lin*(1-np.exp(-t/t_const))

#Nghiem chinh xac cho mo hinh bac hai
def v_quad(t):
    return vt_quad*np.tanh(g*t/vt_quad)

#---------HAM SOLVE CHO EULER AN--------

#Ham solve cho mo hinh tuyen tinh
def solve_lin(v_old, dt):
    return (v_old + g*dt)/(1+dt/t_const)

#Ham solve cho mo hinh bac hai
def solve_quad(v_old, dt):
    return m*(-1+np.sqrt(1+(c_d*dt/m)*4*(v_old + g*dt)))/(2*c_d*dt)

#---------GIAI TIM V CHO MO HINH TUYEN TINH - TIM SAI SO-----------
#t_check: thoi gian chay mo phong
#dts: danh sach 5 buoc thoi gian
def convergence(t_check = 20.0, dts = (2.0, 1.0, 0.5, 0.2, 0.1)):
    """Errors at t_check vs. dt for all three methods (linear drag model)."""
    #Khoi tao danh sach lam noi luu tru tam thoi cac ket qua
    rows = []
    for dt in dts:
        #Moi bo giai tra ve 1 cap (t, v)
        #Vi ta chi quan tam den van toc ne dau _ de quy uoc bo qua bien t
        _, v_e = euler_explicit(f_lin, 0.0, dt, t_check)
        _, v_i = euler_implicit(solve_lin, 0.0, dt, t_check)
        _, v_h = heun(f_lin, 0.0, dt, t_check)
        ex = v_lin(t_check)
        #Gom dt va sai so tinh tu phan tu cuoi cung cua mang van toc tinh bang cac bo giai
        #Moi bo gia tri chiem 1 o trong rows
        rows.append((dt, abs(v_e[-1] - ex), abs(v_i[-1] - ex), abs(v_h[-1] - ex)))
    #Sau khi vong lap for chay xong, bien rows la mot danh sach long nhau
    #Vi kieu list khong the trich xuat rieng tung sai so
    #Lenh return chuyen doi cau  truc thanh mang 2 chieu 5 hang 4 cot
    return np.array(rows)

#-----------TINH BAC HOI TU THUC NGHIEM CHO TUNG BO GIAI-----------
#Bac hoi tu la do doc cua duong thang trong do thi loglog

def slope(dts, errs):
    #Nhan dau vao 2 mang 1 chieu co cung do dai
    #errs: danh sach cac sai so tuyet doi tuong ung cua mot bo giai tai t = 20s
    """Slope of the best-fit line for log(err) vs. log(dt) = convergence order."""
    #Ham np.polyfit tim da thuc bac 1 di sat qua 5 diem du lieu
    #Tu dong tach 2  gia tri tra ve: p - do doc, lnC - tung do goc (bo qua)
    p, _ = np.polyfit(np.log(dts), np.log(errs), 1)
    return p

#-----------TU DONG VE HINH---------------

#Khi chay file falling.py truc tiep tu terminal, tu dong gan cho bien noi bo __name__ gia tri __main__ => True
#Khi file khac nhap no vao __name__ duoc gan cho ten file goi no => False
#Khi import trong file khac python chay tu dong 1 den dong cuoi cung: nua tren chua cac ham nen khong thuc hien tinh toan
#Nhung nua duoi se bi thuc thi => Khong can thiet
if __name__ == "__main__":
    print(f"t_const = {t_const:.2f} s, v_t (linear) = {vt_lin:.2f} m/s, v_t (quadratic)) = {vt_quad:.2f} m/s")
    
    #Hinh 1: 4 nghiem voi dt = 8s

    #dt = 8s nam giua t_const va 2*t_const: Euler hien dao dong nhung van on dinh - khac biet giua 3 bo giai la ro nhat
    dt = 8.0
    T = 64.0
    #Tao luoi thoi gian gom 400 diem
    t_fine = np.linspace(0, T, 400)
    t, v_e = euler_explicit(f_lin, 0.0, dt, T)
    _, v_i = euler_implicit(solve_lin, 0.0, dt, T)
    _, v_h = heun(f_lin, 0.0, dt, T)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    #lw: linewidth - do day net
    ax.plot(t_fine, v_lin(t_fine), "-k", lw=2, label="Exact")
    ax.plot(t, v_e, "o--", label="Explicit Euler")
    ax.plot(t, v_i, "s--", label="Implicit Euler")
    ax.plot(t, v_h, "^--", label="Heun")

    ax.set_xlabel("Time t[s]")
    ax.set_ylabel("Velocity v [m/s]")
    # :g tu dong cat bo phan .0 thua cua so thuc, in 8.0 thanh 8
    ax.set_title(f"Linear drag, dt = {dt:g} s")
    #Bat luoi toa do mo 30%
    ax.grid(alpha=0.3)
    #Hien thi hop chu giai dua tren cac label da khai bao
    ax.legend()
    #Tu dong can chinh le
    fig.tight_layout()
    #Xuat anh
    fig.savefig("figures/solutions_dt8.png", dpi=150)

    #Hinh 2: Hoi tu

    #Goi ham de lay du lieu mang 2 chieu
    data = convergence()
    #Cat cot dau tien cua bang data lam truc hoanh
    dts = data[:, 0]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    #Vong lap ve 3 duong sai so
    #Ham enumerate dem chi so bat dau tu 1 den 3 gan cho j
    #Moi chi so ung voi 1 cap name, mk
    for j, (name, mk) in enumerate([("Explicit Euler", "o"), ("Implicit Euler", "s"), ("Heun", "^")], start=1):
        p = slope(dts, data[:, j])
        ax.loglog(dts, data[:, j], mk + "-", label=f"{name} (slope {p:.2f})")
        print(f"{name:11s}: slope = {p:.3f}")
    #Sai so E = E0*(dt/dt0)^p
    #Voi p = 1, lay toa do diem dau tien cua Euler hien lam diem neo
    #Voi p = 2, lay toa do diem dau tien cua Heun lam diem neo
    ax.loglog(dts, data[0, 1]*(dts/dts[0])**1, "k--", lw=1, label="Order 1 reference")
    ax.loglog(dts, data[0, 3]*(dts/dts[0])**2, "k:", lw=1, label="Order 2 reference")
    ax.set_xlabel("Time step dt [s]")
    ax.set_ylabel("Error |v_num - v_exact| at t = 20 s [m/s]")
    ax.set_title("Convergence with respect to dt")
    #Bat luoi cho ca vach chia chinh va vach chia phu
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig("figures/convergence.png", dpi=150)

    print("\n dt [s]   Explicit Euler   Implicit Euler   Heun")
    #Dung cau truc for cho mang 2 chieu thi bien duoc mac dinh gan cho hang
    for row in data:
        print(f"{row[0]:5.1f}      {row[1]:10.4e}       {row[2]:10.4e}   {row[3]:10.4e}")

    #Thu tang dan dt de quan sat khi nao nghiem cua Euler hien bat dau dao dong va mat on dinh
    #Quet dt cho mo hinh tuyen tinh den thoi diem T= 120 s
    print("\ndt sweep, Explicit Euler, linear drag, T = 120 s:")
    for dt in [0.5, 2, 5, 8, 12, 13, 15]:
        _, v = euler_explicit(f_lin, 0.0, dt, 120)
        print(f"dt = {dt:5.1f} s -> final v = {v[-1]:12.3f} m/s")
    print("\ndt sweep, Explicit Euler, quadratic drag, T = 120 s:")
    for dt in [2, 4, 5, 5.5, 5.8, 6, 7]:
        _, v = euler_explicit(f_quad, 0.0, dt, 120)
        print(f"dt = {dt:5.1f} s -> final v = {v[-1]:12.3f} m/s")