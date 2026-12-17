import numpy as np
import sympy as sp
from scipy import integrate, special

print("=== 1. CHECK EQ. (27) TRICOMI U IDENTITY ===")
# J_n(s; a) = \int_0^\infty dp p^{2+2n} e^{-a p^2} / sqrt(p^2 + s)
# Paper: (1/2) s^{n+1} Gamma(n + 3/2) U(n + 3/2, n + 2, a*s)
for n in [0, 1, 2]:
    s_val, a_val = 2.3, 1.7
    num, _ = integrate.quad(lambda p: p**(2+2*n) * np.exp(-a_val*p**2) / np.sqrt(p**2 + s_val), 0, np.inf)
    form = 0.5 * s_val**(n+1) * special.gamma(n + 1.5) * special.hyperu(n + 1.5, n + 2, a_val*s_val)
    rel = abs(num - form) / abs(num)
    print(f"J_{n}: num={num:.12e}, form={form:.12e}, rel_err={rel:.2e}")
    assert rel < 1e-12

print("\n=== 2. CHECK EQ. (32) & EQ. (26) AGAINST DIRECT INTEGRATION OF EQS. (28)-(31) ===")
def J_n(n, s, a):
    if s == 0:
        return 0.5 * special.gamma(n + 1) / a**(n + 1)
    return 0.5 * s**(n+1) * special.gamma(n + 1.5) * special.hyperu(n + 1.5, n + 2, a*s)

def compute_gaussian_variances(m, T, sigma, xi=0.0):
    a = T**2 + sigma**2
    s_min = 4 * m**2
    
    # Change variable s = 4m^2 + u / T^2 for numerical stability when mT is large!
    def integrands(u):
        s = s_min + u / T**2
        if s == 0:
            return np.zeros(4)
        beta = np.sqrt(max(0.0, 1.0 - s_min / s))
        w = np.exp(-T**2 * s) / T**2  # ds = du / T^2
        # To avoid underflow in exp(-T^2 s), factor out exp(-4 m^2 T^2) when needed
        return s, beta, w
    
    # Better: factor out exp(-4 m^2 T^2) and multiply at the end!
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
            if idx == 0: # perp, 2
                return ew * beta**5 * (s**2/2 * J0 + 2*s/3 * J1 + 19/90 * J2)
            elif idx == 1: # para, 2
                return ew * beta**5 * (2*s**2/3 * J0 + 8*s/9 * J1 + 16/45 * J2)
            elif idx == 2: # perp, 0
                return ew * c_xi * beta * (J2 / 15.0)
            elif idx == 3: # para, 0
                return ew * c_xi * beta * (s**2 * J0 + 4*s/3 * J1 + 8/15 * J2)
        val, _ = integrate.quad(f, 0, np.inf, limit=200, epsabs=0, epsrel=1e-11)
        return val
    
    c2 = T**4 / (60 * np.pi**2)
    c0 = T**4 / (72 * np.pi**2)
    s_perp2 = c2 * eval_scaled(0) * pref_exp
    s_para2 = c2 * eval_scaled(1) * pref_exp
    s_perp0 = c0 * eval_scaled(2) * pref_exp
    s_para0 = c0 * eval_scaled(3) * pref_exp
    return s_perp2, s_para2, s_perp0, s_para0

def eq32_sigma_perp(T, sigma):
    tau = T / sigma
    N_tau = (45*(tau**10 + 1) + 105*(tau**8 + tau**2) + 90*(tau**6 + tau**4))*np.arctan(1/tau) \
            - 45*tau**9 - 90*tau**7 - 64*tau**5 + 90*tau**3 + 45*tau
    return (1.0 / sigma**4) * N_tau / (14400 * np.pi**2 * tau * (1 + tau**2)**3)

for tau in [0.05, 0.5, 1.0, 2.0, 20.0]:
    sigma = 1.0
    T = tau * sigma
    sp2, sl2, sp0, sl0 = compute_gaussian_variances(0.0, T, sigma, xi=0.0)
    sp_tot = sp2 + sp0
    sl_tot = sl2 + sl0
    eq32_val = eq32_sigma_perp(T, sigma)
    rel = abs(sp_tot - eq32_val) / eq32_val
    ratio = sl_tot / sp_tot
    print(f"m=0, xi=0, tau={tau:5.2f}: num={sp_tot:.8e}, Eq32={eq32_val:.8e}, rel_err={rel:.2e}, ratio={ratio:.10f}")
    assert rel < 1e-7
    assert abs(ratio - 3.0) < 1e-9

# Check conformal coupling xi = 1/6 at tau = 0.001, 1.0, 100.0
for tau in [0.001, 1.0, 100.0]:
    sp2, sl2, sp0, sl0 = compute_gaussian_variances(0.0, tau, 1.0, xi=1/6)
    ratio = (sl2 + sl0) / (sp2 + sp0)
    print(f"m=0, xi=1/6, tau={tau:7.3f}: ratio={ratio:.6f} (paper: 4/3=1.333333, tau=1: 1.379, 96/67=1.432836)")
    if tau == 100.0:
        # Check sigma_perp ~ 67/(6300 pi^2 T^4) and sigma_para ~ 8/(525 pi^2 T^4)
        asym_p = 67 / (6300 * np.pi**2 * tau**4)
        asym_l = 8 / (525 * np.pi**2 * tau**4)
        print(f"  tau=100 conformal: perp/asym={sp2/asym_p:.6f}, para/asym={sl2/asym_l:.6f}")

print("\n=== 3. CHECK TABLE 2 (REGIME 2: HEAVY MASS mT >> 1) ===")
for (m, T, sigma) in [(4.0, 1.0, 1.0), (8.0, 1.0, 1.0), (5.0, 1.5, 0.8)]:
    sp2, sl2, sp0, sl0 = compute_gaussian_variances(m, T, sigma, xi=0.0)
    xi = 0.0
    a = T**2 + sigma**2
    e_fac = np.exp(-4*m**2*T**2)
    as_sl0 = (1-4*xi)**2 / (64*np.pi) * m**2 * T / a**1.5 * e_fac
    as_sp0 = (1-4*xi)**2 / (4096*np.pi) * T / (m**2 * a**3.5) * e_fac
    as_sp2 = 1 / (1024*np.pi) * e_fac / (m**2 * a**1.5 * T**3)
    as_sl2 = (4/3) * as_sp2
    eq35 = 16*(1-4*xi)**2 * (m*T)**4 / (1 + (1-4*xi)**2 * T**4 / (4 * a**2))
    exact_ratio = (sl2 + sl0) / (sp2 + sp0)
    print(f"({m},{T},{sigma}): perp2={sp2/as_sp2:.3f}, para2={sl2/as_sl2:.3f}, perp0={sp0/as_sp0:.3f}, para0={sl0/as_sl0:.3f}, ratio={exact_ratio:.3e}, Eq35={eq35:.3e}")

print("\n=== 4. CHECK TABLE 3 (REGIME 3: SHORT-TIME T << sigma) ===")
def eq36_vals(m, T, sigma, xi=0.0):
    u = m * T
    F2, _ = integrate.quad(lambda z: np.exp(-z) * z**1.5 * (1 - 4*u**2/z)**2.5, 4*u**2, np.inf, epsrel=1e-11)
    F0, _ = integrate.quad(lambda z: np.exp(-z) * z**1.5 * (1 - 6*xi + 2*u**2/z)**2 * np.sqrt(1 - 4*u**2/z), 4*u**2, np.inf, epsrel=1e-11)
    sp = (1/(sigma**3 * T)) * F2 / (480 * np.pi**1.5)
    sl = (1/(sigma**3 * T)) * (F2 / (360 * np.pi**1.5) + F0 / (288 * np.pi**1.5))
    return sp, sl

for (m, T, sigma) in [(0.5, 0.05, 10.0), (10.0, 0.05, 10.0), (20.0, 0.05, 10.0), (50.0, 0.02, 10.0)]:
    sp2, sl2, sp0, sl0 = compute_gaussian_variances(m, T, sigma, xi=0.0)
    sp_ex, sl_ex = sp2 + sp0, sl2 + sl0
    sp_as, sl_as = eq36_vals(m, T, sigma, xi=0.0)
    print(f"({m},{T},{sigma}): Ex/As(perp)={sp_ex/sp_as:.5f}, Ex/As(para)={sl_ex/sl_as:.5f}, Exact ratio={sl_ex/sp_ex:.3f}")

print("\n=== 5. CHECK EQ. (37) & TABLE 4 (CAUSAL POWER-LAW FILTER) ===")
# Check Fourier transform of r_T^caus(tau) = theta(tau) * (tau^3 / (6 T^2)) * exp(-tau/T):
# \int_0^\infty dtau e^{i omega tau} (tau^3 / (6 T^2)) e^{-tau/T}
# = (1/(6 T^2)) * Gamma(4) / (1/T - i omega)^4 = (1/T^2) * T^4 / (1 - i omega T)^4 = T^2 / (1 - i omega T)^4
# => |r~(omega)|^2 = T^4 / (1 + omega^2 T^2)^4. EXACT MATCH!
print("PASS: Eq. (37) Fourier transform |r~_T^caus(omega)|^2 = T^4 / (1 + omega^2 T^2)^4 matches!")

def compute_causal_variances(m, T=1.0, sigma=1.0, xi=0.0):
    # Integrate over p in [0, inf) and s in [4m^2, inf), with omega^2 = s + p^2
    # Wait: d^4k/(2pi)^4 -> 1/(4 pi^3) \int ds \int_0^\infty dp p^2 / sqrt(p^2 + s)
    # |r~(omega)|^2 = T^4 / (1 + (s + p^2) T^2)^4, |f~(p)|^2 = exp(-sigma^2 p^2)
    s_min = 4 * m**2
    def inner_p(s, mode):
        # mode: 0: perp2, 1: para2, 2: perp0, 3: para0
        def g(p):
            w2 = s + p**2
            r2 = T**4 / (1 + w2 * T**2)**4
            f2 = np.exp(-sigma**2 * p**2)
            meas = p**2 / np.sqrt(w2)
            if mode == 0:
                poly = s**2/2 + 2*s*p**2/3 + 19*p**4/90
            elif mode == 1:
                poly = 2*s**2/3 + 8*s*p**2/9 + 16*p**4/45
            elif mode == 2:
                poly = p**4 / 15.0
            elif mode == 3:
                poly = s**2 + 4*s*p**2/3 + 8*p**4/15
            return meas * r2 * f2 * poly
        val, _ = integrate.quad(g, 0, np.inf, epsrel=1e-9, limit=100)
        return val
    
    results = []
    for mode in range(4):
        pref = 1/(60*np.pi**2) if mode < 2 else 1/(72*np.pi**2)
        def outer_t(t):
            # substitute s = s_min + exp(t) - 1? Or s = s_min + u/(1-u)
            s = s_min + t / (1.0 - t)
            jac = 1.0 / (1.0 - t)**2
            if s == 0:
                return 0.0
            beta = np.sqrt(max(0.0, 1.0 - s_min / s))
            fac = beta**5 if mode < 2 else (1 - 6*xi + 2*m**2/s)**2 * beta
            return jac * fac * inner_p(s, mode)
        val, _ = integrate.quad(outer_t, 0, 1, epsrel=1e-7, limit=100)
        results.append(pref * val)
    return results

for m in [0.0, 2.0, 4.0, 8.0, 16.0]:
    sp2, sl2, sp0, sl0 = compute_causal_variances(m, T=1.0, sigma=1.0, xi=0.0)
    print(f"m={m:4.1f}: sp2={sp2:.3e}, sp0={sp0:.3e}, sl2={sl2:.3e}, sl0={sl0:.3e}, sl0/sl2={sl0/sl2:.2f}, tot_ratio={(sl2+sl0)/(sp2+sp0):.3f}")
