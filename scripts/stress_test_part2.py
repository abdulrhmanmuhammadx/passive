import numpy as np

def V_invariants_vec(omega, k, E, m, xi):
    s = omega**2 - k**2
    p_z = (omega * E - 0.5 * s) / k
    p_perp_sq = np.maximum(0.0, E**2 - m**2 - p_z**2)
    u1_sq = omega**2 * p_perp_sq
    u3 = k * E - omega * p_z
    u3_sq = u3**2
    c = 0.5 * (xi * s - m**2)
    V11 = -u1_sq + c * omega**2
    V22 = c * omega**2
    V33 = -u3_sq + c * s
    trV = V11 + V22 + V33
    trV2 = V11**2 + V22**2 + V33**2 + 2.0 * u1_sq * u3_sq
    inv_s2 = 1.0 / (s**2)
    I_para = (trV**2 + 2.0 * trV2) * inv_s2 / 15.0
    I_perp = (3.0 * trV2 - trV**2) * inv_s2 / 30.0
    return I_perp, I_para

def nB_vec(E, T_th):
    x = np.clip(E / T_th, 1e-12, 500.0)
    return 1.0 / np.expm1(x)

def compute_landau_only(T_th, T_det=1.0, sigma=1.0, m=0.0, xi=1.0/6.0, N=36, eps_lc=1e-5, causal=False):
    xk, wk = np.polynomial.legendre.leggauss(N)
    xw, ww = np.polynomial.legendre.leggauss(N)
    xu, wu = np.polynomial.laguerre.laggauss(N)
    wu_exp = wu * np.exp(xu)

    pref_global = 4.0 * T_det**4 / (np.pi**2)
    k_max = 6.5 / sigma
    k_nodes = 0.5 * k_max * (xk + 1.0)
    k_weights = 0.5 * k_max * wk * k_nodes * np.exp(-sigma**2 * k_nodes**2)

    if causal:
        w_lim = k_nodes * (1.0 - eps_lc)
    else:
        w_lim = np.minimum(k_nodes * (1.0 - eps_lc), 6.5 / T_det)

    W_L = 0.5 * w_lim[:, None, None] * (xw[None, :, None] + 1.0)
    jac_WL = 0.5 * w_lim[:, None, None] * ww[None, :, None]
    K_L = k_nodes[:, None, None]
    s_L = W_L**2 - K_L**2  # < 0

    # Exact kinematic minimum energy for m >= 0 in Landau channel:
    # E_min = (omega + k * sqrt(1 + 4 m^2 / |s|)) / 2
    E_min_L = 0.5 * (W_L + K_L * np.sqrt(1.0 + 4.0 * m**2 / (-s_L)))
    E_L = E_min_L + xu[None, None, :] * T_th

    ip_L, il_L = V_invariants_vec(W_L, K_L, E_L, m, xi)
    n1_L = nB_vec(E_L, T_th)
    n2_L = nB_vec(E_L - W_L, T_th)
    M_L = 2.0 * (n1_L + n2_L + 2.0 * n1_L * n2_L)
    if causal:
        rw_L = 1.0 / (1.0 + (T_det * W_L)**2)**4
    else:
        rw_L = np.exp(-T_det**2 * W_L**2)

    base_w = k_weights[:, None, None] * jac_WL * rw_L * (wu_exp[None, None, :] * T_th) * M_L
    return pref_global * np.sum(base_w * ip_L), pref_global * np.sum(base_w * il_L)

print("=== STRESS TEST 1: QUADRATURE & LIGHT-CONE CUTOFF CONVERGENCE ===")
print("(xi=1/6, m=0, T_th=10, T=1, sigma=1)")
for N in [24, 36, 48]:
    for eps_lc in [1e-4, 1e-6, 1e-8]:
        lp, ll = compute_landau_only(10.0, 1.0, 1.0, m=0.0, xi=1.0/6.0, N=N, eps_lc=eps_lc)
        print(f"N={N:2d}, eps_lc={eps_lc:.0e}: sig_perp^2={lp:.8e}, ratio={ll/lp:.8f}")

print("\n=== STRESS TEST 2: EXACT ANALYTIC HIGH-T FORMULA vs NUMERICAL ===")
# Let's derive the exact high-T_th limit for m=0, arbitrary tau = T/sigma!
# At T_th >> 1/sigma, 1/T: E >> k, omega, so:
#   V_11 = -omega^2 E^2 (1 - y^2) [where y = omega/k] -> wait:
#   u1^2 = omega^2 E^2 (1 - y^2) = k^2 E^2 y^2 (1 - y^2)
#   u3^2 = k^2 E^2 (1 - y^2)^2
#   And s = -k^2 (1 - y^2)!
#   WAIT A SECOND! Look at V_{ij} / s in the high-T (E >> k, omega) limit:
#     V_11 / s = +E^2 y^2
#     V_22 / s = 0
#     V_33 / s = +E^2 (1 - y^2)
#     V_13^2 / s^2 = E^4 y^2 (1 - y^2)
#   HOLD EVERYTHING!! COMPUTE Tr(V/s) and Tr((V/s)^2)!!
#     Tr(V/s) = E^2 y^2 + 0 + E^2 (1 - y^2) = E^2   (INDEPENDENT OF y = omega/k !!)
#     Tr((V/s)^2) = E^4 [ y^4 + (1-y^2)^2 + 2 y^2 (1-y^2) ] = E^4 (y^2 + 1 - y^2)^2 = E^4 (INDEPENDENT OF y !!)
#   WHOA!! STOP THE PRESSES!!
#   AT HIGH TEMPERATURE (E >> k, omega):
#     I_para = (E^4 + 2 E^4) / 15 = E^4 / 5   (EXACTLY INDEPENDENT OF y = omega/k !!)
#     I_perp = (3 E^4 - E^4) / 30 = E^4 / 15  (EXACTLY INDEPENDENT OF y = omega/k !!)
#     RATIO = I_para / I_perp = 3 IDENTICALLY FOR ALL y = omega/k IN [0, 1) — NOT JUST AT omega = 0 !!
#   AND COMPUTE THE EXACT CLOSED-FORM COEFFICIENT!!
#     \int_0^\infty dE E^4 * 2 * [2 nB(E) (1 + nB(E))] = 4 * (4 pi^4 / 15) T_th^5 = (16 pi^4 / 15) T_th^5.
#     Wait: at E >> omega, M_L = 2 * [2 nB(E) + 2 nB(E)^2] = 4 nB(E)(1+nB(E)).
#     And \int_0^\infty dk k e^{-sigma^2 k^2} \int_0^k domega e^{-T^2 omega^2}:
#       Let omega = y * k: \int_0^1 dy \int_0^\infty dk k^2 e^{-(sigma^2 + T^2 y^2) k^2}
#       = (sqrt(pi) / 4) \int_0^1 dy (sigma^2 + T^2 y^2)^{-3/2}
#       = (sqrt(pi) / 4) * [ y / (sigma^2 sqrt(sigma^2 + T^2 y^2)) ]_0^1
#       = sqrt(pi) / (4 sigma^2 sqrt(sigma^2 + T^2)) !!
#     MULTIPLY EVERYTHING TOGETHER:
#       pref_global = 4 T^4 / pi^2
#       I_perp = E^4 / 15
#       E-integral = (16 pi^4 / 15) T_th^5
#       (k, omega)-integral = sqrt(pi) / (4 sigma^2 sqrt(sigma^2 + T^2))
#     PRODUCT:
#       sigma_perp^2(high T_th) = (4 T^4 / pi^2) * (1/15) * (16 pi^4 / 15) T_th^5 * sqrt(pi) / (4 sigma^2 sqrt(sigma^2 + T^2))
#                               = (16 pi^(5/2) / 225) * L^2 G^2 * T^4 T_th^5 / (sigma^2 sqrt(sigma^2 + T^2)) !!
for tau in [0.5, 1.0, 2.0, 4.0]:
    T_th = 20.0
    lp, ll = compute_landau_only(T_th, T_det=tau, sigma=1.0, m=0.0, xi=1.0/6.0, N=40, eps_lc=1e-6)
    exact_formula = (16.0 * np.pi**2.5 / 225.0) * tau**4 * T_th**5 / np.sqrt(1.0 + tau**2)
    print(f"tau={tau:3.1f}, T_th=20: num={lp:.6e}, analytic={exact_formula:.6e}, num/an={lp/exact_formula:.6f}, ratio={ll/lp:.6f}")

print("\n=== STRESS TEST 3: ARBITRARY COUPLING xi & NONZERO MASS m > 0 ===")
for (m_val, xi_val) in [(0.0, 0.0), (0.0, 1/6), (0.0, 1/4), (0.0, 0.5), (1.0, 1/6), (2.0, 1/6), (2.0, 0.0)]:
    lp, ll = compute_landau_only(10.0, T_det=1.0, sigma=1.0, m=m_val, xi=xi_val, N=40, eps_lc=1e-6)
    print(f"m={m_val:3.1f}, xi={xi_val:5.3f}, T_th=10: sig_perp^2={lp:.4e}, ratio={ll/lp:.6f}")

print("\n=== STRESS TEST 4: STRICTLY CAUSAL POWER-LAW FILTER Eq. (37) ===")
for T_th in [1.0, 5.0, 10.0, 20.0]:
    lp, ll = compute_landau_only(T_th, T_det=1.0, sigma=1.0, m=0.0, xi=1.0/6.0, N=40, eps_lc=1e-6, causal=True)
    print(f"Causal filter (xi=1/6, tau=1), T_th={T_th:4.1f}: sig_perp^2={lp:.4e}, ratio={ll/lp:.6f}")
