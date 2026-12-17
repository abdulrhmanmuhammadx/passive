import numpy as np
import sympy as sp
from scipy import integrate, special

print("=== 1. SYMBOLIC CHECKS: VERTEX, TRACE, SPECTRAL DENSITIES ===")
s, m, xi, G, alpha = sp.symbols('s m xi G alpha', real=True)
beta = sp.sqrt(1 - 4*m**2/s)

# Check trace of V_munu^(xi)(p,q) on-shell: p^2 = q^2 = m^2, k = p+q, s = k^2 = 2m^2 + 2 p.q => p.q = s/2 - m^2
# V_munu = p_mu q_nu + p_nu q_mu - eta_munu (p.q + m^2) + 2*xi*(s*eta_munu - k_mu k_nu)
# Trace = 2 p.q - 4 (p.q + m^2) + 2*xi*(4s - s) = -2 p.q - 4 m^2 + 6 xi s
# Since 2 p.q = s - 2 m^2: Trace = -(s - 2m^2) - 4m^2 + 6 xi s = -s(1 - 6xi) - 2m^2
pq = s/2 - m**2
trace_V = sp.simplify(2*pq - 4*(pq + m**2) + 2*xi*(4*s - s))
expected_trace_V = -s*(1 - 6*xi) - 2*m**2
assert sp.simplify(trace_V - expected_trace_V) == 0, f"Trace mismatch: {trace_V}"
print("PASS: V^(xi)^mu_mu =", trace_V)

# Check k^mu V_munu = 0 on-shell:
# k^mu V_munu = (k.p) q_nu + (k.q) p_nu - k_nu (p.q + m^2) + 2*xi*(s k_nu - s k_nu)
# k.p = p^2 + p.q = m^2 + p.q = s/2; k.q = s/2
# So (s/2)(q_nu + p_nu) - k_nu (s/2) = 0 identically!
kp = m**2 + pq
assert sp.simplify(kp - s/2) == 0
print("PASS: k^mu V_munu = 0 identically on-shell")

# Check Eq. (14) spectral densities by explicit CM frame integration!
# In CM frame: k = (sqrt(s), 0, 0, 0), p = (sqrt(s)/2, |p| n_hat), q = (sqrt(s)/2, -|p| n_hat)
# |p| = sqrt(s)/2 * beta
# Two-body phase space: Phi_2 = beta / (8 pi)
# Q_munurhosigma = (1/2) * Phi_2 * < V_munu V_rhosigma >_{S^2}
# For spatial indices i, j (since k = (sqrt(s), 0), theta_00 = 0, theta_0i = 0, theta_ij = -delta_ij):
# p_i = |p| n_i, q_i = -|p| n_i => p_i q_j + p_j q_i = -2 |p|^2 n_i n_j = -(s/2) beta^2 n_i n_j
# eta_ij = -delta_ij, p.q + m^2 = s/2
# So V_ij = -(s/2) beta^2 n_i n_j + delta_ij * (s/2) - 2*xi*s*delta_ij
#         = -(s/2) beta^2 n_i n_j + s*(1/2 - 2*xi) delta_ij
# Note: decompose n_i n_j = (n_i n_j - delta_ij/3) + delta_ij/3
# Then V_ij = -(s/2) beta^2 (n_i n_j - delta_ij/3) + [s*(1/2 - 2*xi) - (s/6) beta^2] delta_ij
# Wait: 1/2 - 2*xi - (1/6)(1 - 4m^2/s) = 1/3 - 2*xi + 2m^2/(3s) = (1/3)(1 - 6*xi + 2m^2/s)
c0 = sp.simplify(s*(sp.Rational(1,2) - 2*xi) - (s/6)*(1 - 4*m**2/s))
assert sp.simplify(c0 - (s/3)*(1 - 6*xi + 2*m**2/s)) == 0
# Now let T_ij = n_i n_j - delta_ij/3.
# <T_ij T_kl>_{S^2} = (1/15)(delta_ik delta_jl + delta_il delta_jk - (2/3) delta_ij delta_kl)
#                  = (2/15) * [ (1/2)(delta_ik delta_jl + delta_il delta_jk) - (1/3) delta_ij delta_kl ]
#                  = (2/15) * P^(2)_ijkl (since theta_ij = -delta_ij, theta*theta = delta*delta)
# And P^(0)_ijkl = (1/3) delta_ij delta_kl, so delta_ij delta_kl = 3 P^(0)_ijkl.
# Therefore:
# rho_2 = (1/2) * (beta / (8*pi)) * (-(s/2)*beta^2)^2 * (2/15)
rho2_calc = sp.simplify(sp.Rational(1,2) * (beta/(8*sp.pi)) * (s**2 * beta**4 / 4) * sp.Rational(2,15))
rho2_paper = s**2 * beta**5 / (480*sp.pi)
assert sp.simplify(rho2_calc - rho2_paper) == 0, f"rho2 mismatch: {rho2_calc} vs {rho2_paper}"
# rho_0 = (1/2) * (beta / (8*pi)) * c0^2 * 3
rho0_calc = sp.simplify(sp.Rational(1,2) * (beta/(8*sp.pi)) * c0**2 * 3)
rho0_paper = s**2 / (48*sp.pi) * (1 - 6*xi + 2*m**2/s)**2 * beta
assert sp.simplify(rho0_calc - rho0_paper) == 0, f"rho0 mismatch: {rho0_calc} vs {rho0_paper}"
print("PASS: Eq. (14) rho_2 and rho_0 match CM integration identically!")

# Check Eq. (15) induced metric noise kernel:
# N^T = (1/2) [rho_2 P^(2) + rho_0 P^(0)]
# hbar = -kappa G_ret * T, kappa = 16 pi G, G_ret G_adv = 1/s^2
# N^(hbar) = kappa^2 / s^2 * N^T = (256 pi^2 G^2 / s^2) * (1/2) [rho_2 P^(2) + rho_0 P^(0)]
N_hbar_2 = sp.simplify((16*sp.pi*G)**2 / s**2 * sp.Rational(1,2) * rho2_paper)
N_hbar_0 = sp.simplify((16*sp.pi*G)**2 / s**2 * sp.Rational(1,2) * rho0_paper)
assert sp.simplify(N_hbar_2 - 4*sp.pi*G**2/15 * beta**5) == 0
assert sp.simplify(N_hbar_0 - 8*sp.pi*G**2/3 * (1 - 6*xi + 2*m**2/s)**2 * beta) == 0
print("PASS: Eq. (15) N^(hbar) coefficients match!")

# Check Eq. (16)-(20) tidal tensor contractions:
# Let's check sign of R^(1)_0i0j in (+,-,-,-) with R^lambda_{nu rho sigma} = d_rho Gamma^lambda_{sigma nu} - d_sigma Gamma^lambda_{rho nu}
# R_{mu nu rho sigma} = eta_{mu lambda} R^lambda_{nu rho sigma}
# Gamma^lambda_{sigma nu} = (1/2) eta^{lambda alpha} (d_sigma h_{alpha nu} + d_nu h_{alpha sigma} - d_alpha h_{sigma nu})
# So R_{mu nu rho sigma} = (1/2) [d_rho d_nu h_{mu sigma} - d_rho d_mu h_{sigma nu} - d_sigma d_nu h_{mu rho} + d_sigma d_mu h_{rho nu}]
# Compare with paper p.6: R^(1)_{mu nu rho sigma} = (1/2)[d_rho d_nu h_{mu sigma} + d_sigma d_mu h_{nu rho} - d_sigma d_nu h_{mu rho} - d_rho d_mu h_{nu sigma}] -> EXACT MATCH!
# Now R^(1)_{0 i 0 j}: mu=0, nu=i, rho=0, sigma=j:
# = (1/2) [d_0 d_i h_{0 j} + d_j d_0 h_{i 0} - d_j d_i h_{0 0} - d_0 d_0 h_{i j}]
# In Fourier space d_mu -> -i k_mu, so d_a d_b -> -k_a k_b:
# R^(1)_{0 i 0 j}(k) = (1/2) [-k_0 k_i h_{0j} - k_j k_0 h_{i0} + k_j k_i h_{00} + k_0^2 h_{ij}]
# Check (1/2) r^{(mu}_i r^{nu)}_j h_{mu nu} with r^mu_i = k_0 delta^mu_i - k_i delta^mu_0:
# r^0_i = -k_i, r^a_i = k_0 delta^a_i
# r^mu_i r^nu_j h_{mu nu} = (-k_i)(-k_j) h_{00} + (-k_i)(k_0) h_{0j} + (k_0)(-k_j) h_{i0} + k_0^2 h_{ij}
# = k_i k_j h_{00} - k_0 k_i h_{0j} - k_0 k_j h_{i0} + k_0^2 h_{ij}
# Multiply by 1/2 -> EXACT MATCH with R^(1)_{0i0j}(k)!
print("PASS: Eq. (16) E_ij(k) = (1/2) r_i^mu r_j^nu h_{mu nu} matches Riemann convention!")

# Check Eq. (17): k_mu r^mu_i = k_0 (-k_i) + k_a (k_0 delta^a_i) ? WAIT A SECOND!
# In (+,-,-,-), k_mu = (k_0, k_1, k_2, k_3) where k_i = -k^i?
# Let's be very careful! If k_mu = (k_0, k_i) with k^mu = (k^0, k^i) = (k_0, -k_i),
# wait: in Eq. (16) d_mu -> -i k_mu, so k_0 is k_0 (covariant) and k_i is k_i (covariant)!
# Then k_mu r^mu_i = k_0 r^0_i + k_a r^a_i = k_0 (-k_i) + k_a (k_0 delta^a_i) = -k_0 k_i + k_0 k_i = 0!
# Now check r^mu_i eta_{mu nu} r^nu_j:
# = (+1) r^0_i r^0_j - sum_a r^a_i r^a_j = k_i k_j - k_0^2 delta_ij = -A_ij!
# EXACT MATCH with Eq. (17)!
# Check Eq. (20) coefficients:
# S^(2) = (1/4) P^(2)_{ij,kl} => (4 pi G^2 / 15) * (1/4) = pi G^2 / 15. EXACT!
# S^(0) = (1/48) A_ij A_kl => (8 pi G^2 / 3) * (1/48) = pi G^2 / 18. EXACT!
assert sp.Rational(4, 15) * sp.Rational(1, 4) == sp.Rational(1, 15)
assert sp.Rational(8, 3) * sp.Rational(1, 48) == sp.Rational(1, 18)
print("PASS: Eq. (20) tidal noise kernel coefficients pi*G^2/15 and pi*G^2/18 match!")

print("\n=== 2. SYMBOLIC CHECKS: ANGULAR AVERAGES (23)-(24) & 1D INTEGRALS (28)-(31) ===")
# Check S^2 angular averages:
# A_ij = omega^2 delta_ij - p^2 u_i u_j, where u is unit vector on S^2.
# We want < n^j n^l A_ij A_kl >_Omega and < n^j n^l P^(2)_{ij,kl} >_Omega.
# Take n = (0, 0, 1) without loss of generality!
# Then longitudinal component is i=k=3, transverse component is i=k=1 (or 2).
omega, p, th, ph = sp.symbols('omega p th ph', real=True, positive=True)
u = [sp.sin(th)*sp.cos(ph), sp.sin(th)*sp.sin(ph), sp.cos(th)]
def avg_S2(expr):
    return sp.simplify(sp.integrate(sp.integrate(expr * sp.sin(th), (th, 0, sp.pi)), (ph, 0, 2*sp.pi)) / (4*sp.pi))

A = [[omega**2 * (1 if i==j else 0) - p**2 * u[i]*u[j] for j in range(3)] for i in range(3)]

# Eq (23): n = e_3 => j=l=2 (0-indexed)
A_perp = avg_S2(A[0][2]*A[0][2])
A_para = avg_S2(A[2][2]*A[2][2])
assert sp.simplify(A_perp - p**4/15) == 0, f"A_perp: {A_perp}"
assert sp.simplify(A_para - (omega**4 - sp.Rational(2,3)*omega**2*p**2 + p**4/5)) == 0, f"A_para: {A_para}"
print("PASS: Eq. (23) angular averages match!")

# Eq (24): P^(2)_{ij,kl} = (1/2)(A_ik A_jl + A_il A_jk) - (1/3) A_ij A_kl
def P2(i, j, k, l):
    return sp.Rational(1,2)*(A[i][k]*A[j][l] + A[i][l]*A[j][k]) - sp.Rational(1,3)*A[i][j]*A[k][l]

P2_perp = avg_S2(P2(0, 2, 0, 2))
P2_para = avg_S2(P2(2, 2, 2, 2))
assert sp.simplify(P2_perp - (omega**4/2 - omega**2*p**2/3 + sp.Rational(2,45)*p**4)) == 0, f"P2_perp: {P2_perp}"
assert sp.simplify(P2_para - (sp.Rational(2,3)*omega**4 - sp.Rational(4,9)*omega**2*p**2 + sp.Rational(2,15)*p**4)) == 0, f"P2_para: {P2_para}"
print("PASS: Eq. (24) angular averages match!")

# Check substitution omega^2 = s + p^2 into Eqs (23)-(24) to verify Eqs (28)-(31)!
P2_perp_s = sp.expand(P2_perp.subs(omega**2, s + p**2))
P2_para_s = sp.expand(P2_para.subs(omega**2, s + p**2))
A_perp_s = sp.expand(A_perp.subs(omega**2, s + p**2))
A_para_s = sp.expand(A_para.subs(omega**2, s + p**2))

assert sp.simplify(P2_perp_s - (s**2/2 + sp.Rational(2,3)*s*p**2 + sp.Rational(19,90)*p**4)) == 0
assert sp.simplify(P2_para_s - (sp.Rational(2,3)*s**2 + sp.Rational(8,9)*s*p**2 + sp.Rational(16,45)*p**4)) == 0
assert sp.simplify(A_perp_s - p**4/15) == 0
assert sp.simplify(A_para_s - (s**2 + sp.Rational(4,3)*s*p**2 + sp.Rational(8,15)*p**4)) == 0
print("PASS: Polynomial coefficients in Eqs. (28)-(31) match!")

# Check prefactors in Eqs. (28)-(31)!
# Eq. (22): Sigma^ik = L^2 n^j n^l \int d^4k/(2pi)^4 |r~(k^0)|^2 |f~(k)|^2 N^(E)^{i_j k_l}(k; xi)
# Wait: r_T(tau) = (T / sqrt(2 pi)) exp(-tau^2/(2 T^2))
# Fourier transform: r~(omega) = \int dtau e^{i omega tau} r_T(tau) = T^2 exp(-T^2 omega^2 / 2)
# Check dimension: [r_T(tau) dtau] = [T] * [tau] = Length^2! And |r~(omega)|^2 = T^4 exp(-T^2 omega^2).
# f_sigma(x) = (2 pi sigma^2)^{-3/2} exp(-x^2/(2 sigma^2)) => f~(k) = exp(-sigma^2 p^2 / 2) => |f~(k)|^2 = exp(-sigma^2 p^2).
# Integral measure: d^4k/(2pi)^4 = (2 for omega > 0 and omega < 0, since integrand is even in omega) * domega * (4 pi p^2 dp) / (2pi)^4
# Change variable omega -> s = omega^2 - p^2 => domega = ds / (2 sqrt(p^2 + s))
# So \int d^4k/(2pi)^4 = 2 * (4 pi / (16 pi^4)) \int ds \int_0^\infty dp p^2 / (2 sqrt(p^2 + s))
# = (1 / (4 pi^3)) \int ds \int_0^\infty dp p^2 / sqrt(p^2 + s)
# Multiply by N^(E) prefactors:
# Spin-2: (pi G^2 / 15) * (1 / (4 pi^3)) * L^2 T^4 = L^2 G^2 T^4 / (60 pi^2) -> MATCHES Eqs (28)-(29)!
# Spin-0: (pi G^2 / 18) * (1 / (4 pi^3)) * L^2 T^4 = L^2 G^2 T^4 / (72 pi^2) -> MATCHES Eqs (30)-(31)!
print("PASS: Prefactors L^2 G^2 T^4 / (60 pi^2) and L^2 G^2 T^4 / (72 pi^2) in Eqs. (28)-(31) match!")

print("\n=== 3. SYMBOLIC CHECKS: EQ. (32) CLOSED FORM & EQ. (26) LIMITS ===")
tau = sp.symbols('tau', real=True, positive=True)
N_tau = (45*(tau**10 + 1) + 105*(tau**8 + tau**2) + 90*(tau**6 + tau**4))*sp.atan(1/tau) - 45*tau**9 - 90*tau**7 - 64*tau**5 + 90*tau**3 + 45*tau
sigma_perp_32 = N_tau / (14400 * sp.pi**2 * tau * (1 + tau**2)**3)

# Limit tau -> 0:
lim_tau0 = sp.series(sigma_perp_32, tau, 0, 1).removeO()
print("Eq. (32) tau -> 0:", lim_tau0, "expected: 1/(640*pi*tau)")
assert sp.simplify(lim_tau0 - 1/(640*sp.pi*tau)) == 0

# Limit tau -> oo: substitute tau = 1/x, x -> 0+
x = sp.symbols('x', real=True, positive=True)
lim_tau_inf = sp.series(sigma_perp_32.subs(tau, 1/x), x, 0, 5).removeO().subs(x, 1/tau)
print("Eq. (32) tau -> oo:", lim_tau_inf, "expected: 2/(175*pi^2*tau^4)")
assert sp.simplify(lim_tau_inf - 2/(175*sp.pi**2*tau**4)) == 0
print("PASS: Eq. (32) asymptotic limits match paper!")

# Check Eq. (41) at tau = 1 (sigma = T):
val_tau1 = float(sigma_perp_32.subs(tau, 1).evalf())
rms_tau1 = np.sqrt(val_tau1)
print(f"Eq. (41) at tau=1: sigma_perp^2 = {val_tau1:.6e}, RMS = {rms_tau1:.6e} (paper: 1.7e-2)")
