import os
import numpy as np
from scipy import integrate, special
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT_DIR = "artifacts/file_generation/ttl=63d/intermediate"
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 10.5,
    "axes.titlesize": 11,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
})

def J_n(n, s, a):
    if s == 0:
        return 0.5 * special.gamma(n + 1) / a**(n + 1)
    return 0.5 * s**(n+1) * special.gamma(n + 1.5) * special.hyperu(n + 1.5, n + 2, a*s)

def gaussian_variances(m, T, sigma, xi=0.0):
    a = T**2 + sigma**2
    s_min = 4 * m**2
    pref_exp = np.exp(-4 * m**2 * T**2)
    def eval_scaled(idx):
        def f(u):
            s = s_min + u / T**2
            if s <= 0:
                return 0.0
            beta = np.sqrt(max(0.0, 1.0 - s_min / s))
            J0 = J_n(0, s, a)
            J1 = J_n(1, s, a)
            J2 = J_n(2, s, a)
            ew = np.exp(-u) / T**2
            c_xi = (1.0 - 6.0*xi + 2.0*m**2/s)**2
            if idx == 0:
                return ew * beta**5 * (s**2/2 * J0 + 2*s/3 * J1 + 19/90 * J2)
            elif idx == 1:
                return ew * beta**5 * (2*s**2/3 * J0 + 8*s/9 * J1 + 16/45 * J2)
            elif idx == 2:
                return ew * c_xi * beta * (J2 / 15.0)
            else:
                return ew * c_xi * beta * (s**2 * J0 + 4*s/3 * J1 + 8/15 * J2)
        val, _ = integrate.quad(f, 0, np.inf, limit=150, epsabs=0, epsrel=1e-9)
        return val
    c2 = T**4 / (60 * np.pi**2)
    c0 = T**4 / (72 * np.pi**2)
    return (c2*eval_scaled(0)*pref_exp, c2*eval_scaled(1)*pref_exp,
            c0*eval_scaled(2)*pref_exp, c0*eval_scaled(3)*pref_exp)

def causal_variances(m, T=1.0, sigma=1.0, xi=0.0):
    s_min = 4 * m**2
    def inner_p(s, mode):
        def g(p):
            w2 = s + p**2
            r2 = T**4 / (1 + w2 * T**2)**4
            f2 = np.exp(-sigma**2 * p**2)
            meas = p**2 / np.sqrt(w2)
            if mode == 0: poly = s**2/2 + 2*s*p**2/3 + 19*p**4/90
            elif mode == 1: poly = 2*s**2/3 + 8*s*p**2/9 + 16*p**4/45
            elif mode == 2: poly = p**4 / 15.0
            else: poly = s**2 + 4*s*p**2/3 + 8*p**4/15
            return meas * r2 * f2 * poly
        val, _ = integrate.quad(g, 0, np.inf, epsrel=1e-8, limit=80)
        return val
    res = []
    scale = max(1.0, s_min)
    for mode in range(4):
        pref = 1/(60*np.pi**2) if mode < 2 else 1/(72*np.pi**2)
        def outer(u):
            s = s_min + scale * u
            if s <= 0:
                return 0.0
            beta = np.sqrt(max(0.0, 1.0 - s_min / s))
            fac = beta**5 if mode < 2 else (1 - 6*xi + 2*m**2/s)**2 * beta
            return scale * fac * inner_p(s, mode)
        val, _ = integrate.quad(outer, 0, np.inf, epsrel=1e-7, limit=100)
        res.append(pref * val)
    return res

# ---- FIGURE 1: Massless-limit Anisotropy Ratio vs tau ----
taus = np.logspace(-2, 2, 45)
ratios_xi = {}
# At m=0, we only need spin-2 (alpha=0) and spin-0 (alpha=1) components once!
sp2_arr, sl2_arr, sp0_arr, sl0_arr = [], [], [], []
for tau in taus:
    sp2, sl2, sp0, sl0 = gaussian_variances(0.0, tau, 1.0, xi=0.0)
    sp2_arr.append(sp2); sl2_arr.append(sl2)
    sp0_arr.append(sp0); sl0_arr.append(sl0)
sp2_arr = np.array(sp2_arr); sl2_arr = np.array(sl2_arr)
sp0_arr = np.array(sp0_arr); sl0_arr = np.array(sl0_arr)

fig, ax = plt.subplots(figsize=(6.8, 3.6))
curves = [
    (1.0, r'$\xi = 0,\,1/3$ ($\alpha = 1$, universal $SO(3)$)', '#1f4e79', '-', 2.0),
    (0.25, r'$\xi = 1/12$ ($\alpha = 1/4$)', '#2e8b8b', '-.', 1.6),
    (0.0, r'$\xi = 1/6$ ($\alpha = 0$, conformal)', '#b22222', '-', 1.8),
    (4.0, r'$\xi = 1/2$ ($\alpha = 4$)', '#483d8b', '--', 1.7),
]
for alpha_val, label, color, ls, lw in curves:
    r = (sl2_arr + alpha_val * sl0_arr) / (sp2_arr + alpha_val * sp0_arr)
    ax.semilogx(taus, r, label=label, color=color, linestyle=ls, linewidth=lw)

ax.set_xlim(1e-2, 1e2)
ax.set_ylim(1.0, 8.6)
ax.set_xlabel(r'Aspect Ratio $\tau = T/\sigma$')
ax.set_ylabel(r'Directional Anisotropy Ratio $\sigma_\parallel^2/\sigma_\perp^2$')
ax.set_title(r'Massless-Limit ($m \to 0^+$) Anisotropy Ratio vs. $\tau$ Across Curvature Couplings $\xi$')
ax.grid(True, which='both', linestyle=':', alpha=0.45)
ax.annotate(r'$\tau \to 0: (4+5\alpha)/3 = 8$', xy=(0.015, 8.15), fontsize=8.5, color='#483d8b')
ax.annotate(r'$\tau \to \infty: 576/87 \approx 6.62$', xy=(10.0, 6.1), fontsize=8.5, color='#483d8b')
ax.annotate(r'$\tau \to 0: 4/3 \approx 1.333$', xy=(0.014, 1.07), fontsize=8.5, color='#b22222')
ax.annotate(r'$\tau \to \infty: 96/67 \approx 1.433$', xy=(8.5, 1.09), fontsize=8.5, color='#b22222')
ax.legend(loc='center right', framealpha=0.95)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "fig1_anisotropy_tau.pdf"))
plt.close(fig)
print("Generated fig1_anisotropy_tau.pdf")

# ---- FIGURE 2: (a) Heavy-Mass & Causal Filter, (b) Short-Time Regime ----
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.8))

# Panel (a): mT from 0.1 to 10 at T = sigma = 1
mTs = np.logspace(-1, 1, 24)
r_g0, r_gc = [], []
for mT in mTs:
    sp2, sl2, sp0, sl0 = gaussian_variances(mT, 1.0, 1.0, xi=0.0)
    r_g0.append((sl2 + sl0) / (sp2 + sp0))
    sp2c, sl2c, sp0c, sl0c = gaussian_variances(mT, 1.0, 1.0, xi=1.0/6.0)
    r_gc.append((sl2c + sl0c) / (sp2c + sp0c))

mTs_caus = np.array([0.1, 0.3, 0.6, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0])
r_caus = []
for mT in mTs_caus:
    sp2, sl2, sp0, sl0 = causal_variances(mT, 1.0, 1.0, xi=0.0)
    r_caus.append((sl2 + sl0) / (sp2 + sp0))

mT_as = np.logspace(0.25, 1.0, 20)
as_0 = 16 * mT_as**4 / (1 + 1/16)
as_c = 16 * (1/9) * mT_as**4 / (1 + (1/9)/16)

ax1.loglog(mTs, r_g0, color='#1f4e79', lw=2.0, label=r'Gaussian ($\xi=0$), exact')
ax1.loglog(mT_as, as_0, color='#1f4e79', ls='--', lw=1.3, label=r'Asymptote $\propto 16(mT)^4$')
ax1.loglog(mTs, r_gc, color='#b22222', lw=1.8, label=r'Gaussian ($\xi=1/6$), exact')
ax1.loglog(mT_as, as_c, color='#b22222', ls='--', lw=1.3, label=r'Asymptote $\propto \frac{16}{9}(mT)^4$')
ax1.loglog(mTs_caus, r_caus, color='#2e8b8b', lw=1.8, label=r'Causal power-law ($\xi=0$)')
ax1.set_xlim(1e-1, 1e1)
ax1.set_ylim(1, 3e5)
ax1.set_xlabel(r'Dimensionless Mass-Time Parameter $mT$ ($T=\sigma$)')
ax1.set_ylabel(r'Directional Anisotropy Ratio $\sigma_\parallel^2/\sigma_\perp^2$')
ax1.set_title(r'(a) Heavy-Mass Anisotropy & Window Sensitivity')
ax1.grid(True, which='both', ls=':', alpha=0.45)
ax1.legend(loc='upper left', fontsize=7.8, framealpha=0.92)

# Panel (b): Short-time regime tau = 5e-3 (T=0.05, sigma=10), mT in [0, 1.6]
T_s, sig_s = 0.05, 10.0
mT_grid = np.linspace(0.0, 1.6, 50)
sp_an, sl_an = [], []
for u in mT_grid:
    F2, _ = integrate.quad(lambda z: np.exp(-z)*z**1.5*(1 - 4*u**2/z)**2.5, 4*u**2, np.inf, epsrel=1e-9)
    F0, _ = integrate.quad(lambda z: np.exp(-z)*z**1.5*(1 + 2*u**2/z)**2*np.sqrt(1 - 4*u**2/z), 4*u**2, np.inf, epsrel=1e-9)
    sp_an.append(F2 / (480 * np.pi**1.5))
    sl_an.append(F2 / (360 * np.pi**1.5) + F0 / (288 * np.pi**1.5))

mT_pts = np.linspace(0.05, 1.6, 12)
sp_ex, sl_ex = [], []
scale_fac = sig_s**3 * T_s
for u in mT_pts:
    m_val = u / T_s
    sp2, sl2, sp0, sl0 = gaussian_variances(m_val, T_s, sig_s, xi=0.0)
    sp_ex.append(scale_fac * (sp2 + sp0))
    sl_ex.append(scale_fac * (sl2 + sl0))

ax2.semilogy(mT_grid, sl_an, color='#1f4e79', lw=1.8, label=r'$\sigma_\parallel^2$ analytic Eq. (37)')
ax2.semilogy(mT_pts, sl_ex, 'o', color='#1f4e79', ms=4.2, label=r'$\sigma_\parallel^2$ exact ($m\sigma \leq 320$)')
ax2.semilogy(mT_grid, sp_an, color='#d97706', lw=1.8, label=r'$\sigma_\perp^2$ analytic Eq. (37)')
ax2.semilogy(mT_pts, sp_ex, 's', color='#d97706', ms=4.2, label=r'$\sigma_\perp^2$ exact ($m\sigma \leq 320$)')
ax2.set_xlim(0.0, 1.65)
ax2.set_ylim(1e-9, 5e-3)
ax2.set_xlabel(r'Dimensionless Mass-Time Parameter $mT$ ($\tau = 5\times 10^{-3}$)')
ax2.set_ylabel(r'Rescaled Variance $(\sigma^3 T / L^2 G^2)\,\sigma_{\parallel,\perp}^2$')
ax2.set_title(r'(b) Short-Time Regime ($T \ll \sigma$, No $e^{-4m^2\sigma^2}$ Suppression)')
ax2.grid(True, which='both', ls=':', alpha=0.45)
ax2.legend(loc='lower left', fontsize=7.8, framealpha=0.92)

fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "fig2_heavy_and_short_time.pdf"))
plt.close(fig)
print("Generated fig2_heavy_and_short_time.pdf")
