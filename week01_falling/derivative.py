"""Lab1: Numerical derivative errors - truncation and round-off"""
import numpy as np
import matplotlib.pyplot as plt

#Diem can tinh dao ham
x0 = 1.0
#Tinh nghiem chinh xac cua dao ham ham sinx tai x0
exact = np.cos(x0)
#Tao day so nguyen tu 1 den 16 chuyen thanh mu cua 10
#10.0  de giu ket qua khong bi ep thanh 0.
# => Tao 1 mang cho h
h = 10.0** -np.arange(1, 17)

#Sai phan tien
forward = (np.sin(x0+h)-np.sin(x0))/h
#Sai phan trung tam
central = (np.sin(x0+h)-np.sin(x0-h))/(2*h)

#Sai so cat cut cho sai phan tien
err_f = np.abs(forward - exact)
#Sai so cat cut cho sai phan trung tam
err_c = np.abs(central - exact)

#Vong lap gan hi, ef, ec cho tung bo 3 gia tri h, err_f, err_c 
#zip() gop cac cac phan tu co cung index o 3 mang lai voi nhau
for hi, ef, ec in zip(h, err_f, err_c):
    print(f"h = {hi:7.0e}    forward error = {ef:9.2e}    central error = {ec:9.2e}")

#Tao 1 hinh (fig) chua he truc ax (truc hoanh x va truc tung y) voi kich thuoc figsize
fig, ax = plt.subplots(figsize = (6, 4.5))
#loglog chia truc hoanh va truc trung theo thang logarit co so 10
ax.loglog(h, err_f, "o-", label="Forward error")
ax.loglog(h, err_c, "s-", label="Central error")

ax.set_xlabel("Step size h")
ax.set_ylabel("Absolute error")
ax.set_title("Numerical derivative of sin(x) at x0 = 1")
#Luoi nen cho ca vach chinh (cac moc ghi so) va vach phu (cac vach giua cac vach chinh) (both)
#mo 30% de khong lan du lieu
ax.grid(True, which="both", alpha=0.3)
#Hien chu thich tu cac label
ax.legend()
#Tu can le de nhan khong bi cat
fig.tight_layout()
#Luu PNG do phan giai 150 dpi
fig.savefig("figures/derivative_error.png", dpi=150)