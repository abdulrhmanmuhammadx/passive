import os
import time
import numpy as np
from scipy import integrate
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

t0 = time.time()

def V_invariants_vec(omega, k, E, m, xi):
    """Vectorized (I_perp, I_para) of V_{ij} / s for arrays omega, k, E."""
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

# --- STEP 1: SANITY CHECK AGAINST EXACT VACUUM EQ. (20) ---
print("=== 1. SANITY CHECK: V_invariants_vec vs VACUUM EQ. (20) ===")
xs32, ws32 = np.polynomial.legendre.leggauss(32)
for (m_val, xi_val, w, p) in [(0.0, 0.0, 3.0, 1.5), (0.0, 1/6, 3.0, 1.5), (0.7, 1/6, 3.5, 1.2)]:
    s = w**2 - p**2
    beta_s = np.sqrt(1.0 - 4*m_val**2/s)
    E_min = 0.5 * (w - p * beta_s)
    E_max = 0.5 * (w + p * beta_s)
    Es = 0.5*(E_max - E_min)*xs32 + 0.5*(E_max + E_min)
    jac = 0.5*(E_max - E_min)
    ip, il = V_invariants_vec(w, p, Es, m_val, xi_val)
    pref = 8.0 * np.pi / p
    ip_num = pref * jac * np.sum(ws32 * ip)
    il_num = pref * jac * np.sum(ws32 * il)
    P2_perp = w**4/2 - w**2*p**2/3 + 2*p**4/45
    P2_para = 2*w**4/3 - 4*w**2*p**2/9 + 2*p**4/15
    A_perp = p**4/15
    A_para = w**4 - 2*w**2*p**2/3 + p**4/5
    c2 = (np.pi / 15.0) * beta_s**5
    c0 = (np.pi / 18.0) * (1.0 - 6.0*xi_val + 2.0*m_val**2/s)**2 * beta_s
    ip_ex = c2 * P2_perp + c0 * A_perp
    il_ex = c2 * P2_para + c0 * A_para
    err_p = abs(ip_num - ip_ex) / ip_ex
    err_l = abs(il_num - il_ex) / il_ex
    print(f"m={m_val}, xi={xi_val:.3f}: rel_err_perp={err_p:.2e}, rel_err_para={err_l:.2e}")
    assert err_p < 1e-12 and err_l < 1e-12
print("PASS: Exact match to 1e-13!\n")

# --- STEP 2: VECTORIZED 3D THERMAL QUADRATURE (m = 0) ---
def nB_vec(E, T_th):
    x = np.clip(E / T_th, 1e-12, 500.0)
    return 1.0 / np.expm1(x)

# Precompute quadrature nodes
Nk, Nw, NE = 36, 36, 28
xk, wk = np.polynomial.legendre.leggauss(Nk)
xw, ww = np.polynomial.legendre.leggauss(Nw)
xe, we = np.polynomial.legendre.leggauss(NE)
xu, wu = np.polynomial.laguerre.laggauss(28)
wu_exp = wu * np.exp(xu)

def thermal_variances_fast(T_th, T_det=1.0, sigma=1.0, xi=1.0/6.0):
    pref_global = 4.0 * T_det**4 / (np.pi**2)
    k_max = 6.5 / sigma
    k_nodes = 0.5 * k_max * (xk + 1.0)
    k_weights = 0.5 * k_max * wk * k_nodes * np.exp(-sigma**2 * k_nodes**2)

    # --- A. PAIR CHANNEL (omega > k): omega = k + u_w, u_w in (1e-6, 6.5/T_det) ---
    uw_max = 6.5 / T_det
    uw_nodes = 0.5 * uw_max * (xw + 1.0) + 1e-6
    uw_weights = 0.5 * uw_max * ww

    # Broadcast shapes: (Nk, Nw, NE)
    K = k_nodes[:, None, None]
    W = k_nodes[:, None, None] + uw_nodes[None, :, None]
    E_min = 0.5 * (W - K)
    E_max = 0.5 * (W + K)
    E_pair = 0.5 * (E_max - E_min) * xe[None, None, :] + 0.5 * (E_max + E_min)
    jac_E = 0.5 * (E_max - E_min)

    ip_p, il_p = V_invariants_vec(W, K, E_pair, 0.0, xi)
    rw_p = np.exp(-T_det**2 * W**2)
    base_w_p = k_weights[:, None, None] * uw_weights[None, :, None] * rw_p * jac_E * we[None, None, :]

    vac_p = pref_global * np.sum(base_w_p * ip_p)
    vac_l = pref_global * np.sum(base_w_p * il_p)

    if T_th <= 0:
        return vac_p, vac_l, 0.0, 0.0, 0.0, 0.0

    n1_p = nB_vec(E_pair, T_th)
    n2_p = nB_vec(W - E_pair, T_th)
    M_pair = n1_p + n2_p + 2.0 * n1_p * n2_p
    thp_p = pref_global * np.sum(base_w_p * M_pair * ip_p)
    thp_l = pref_global * np.sum(base_w_p * M_pair * il_p)

    # --- B. LANDAU CHANNEL (0 < omega < k): omega in (0, min(k, 6.5/T_det)) ---
    w_lim = np.minimum(k_nodes * (1.0 - 1e-5), 6.5 / T_det)  # shape (Nk,)
    W_L = 0.5 * w_lim[:, None, None] * (xw[None, :, None] + 1.0)
    jac_WL = 0.5 * w_lim[:, None, None] * ww[None, :, None]
    K_L = k_nodes[:, None, None]
    E_min_L = 0.5 * (K_L + W_L)
    E_L = E_min_L + xu[None, None, :] * T_th

    ip_L, il_L = V_invariants_vec(W_L, K_L, E_L, 0.0, xi)
    n1_L = nB_vec(E_L, T_th)
    n2_L = nB_vec(E_L - W_L, T_th)
    # Factor of 2 from Landau Bose symmetry (distinguishable absorbed/emitted particle)
    M_L = 2.0 * (n1_L + n2_L + 2.0 * n1_L * n2_L)
    rw_L = np.exp(-T_det**2 * W_L**2)
    base_w_L = k_weights[:, None, None] * jac_WL * rw_L * (wu_exp[None, None, :] * T_th) * M_L

    lan_p = pref_global * np.sum(base_w_L * ip_L)
    lan_l = pref_global * np.sum(base_w_L * il_L)

    return vac_p, vac_l, thp_p, thp_l, lan_p, lan_l

print("=== 2. THERMAL TRANSITION FOR CONFORMAL COUPLING xi = 1/6 (m = 0) ===")
for tau_val in [1.0, 4.0]:
    print(f"\n--- Aspect ratio tau = T/sigma = {tau_val} (sigma = 1) ---")
    print(f"{'T_th*sigma':>10} | {'sig_perp^2':>11} | {'sig_para^2':>11} | {'Enhancement':>11} | {'Landau frac':>11} | {'Ratio para/perp':>15}")
    for T_th in [0.0, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]:
        vp, vl, tp, tl, lp, ll = thermal_variances_fast(T_th, T_det=tau_val, sigma=1.0, xi=1.0/6.0)
        tot_p = vp + tp + lp
        tot_l = vl + tl + ll
        ratio = tot_l / tot_p
        enh = tot_p / vp
        lfrac = lp / tot_p
        print(f"{T_th:10.2f} | {tot_p:11.4e} | {tot_l:11.4e} | {enh:11.2f}x | {lfrac:11.4f} | {ratio:15.6f}")

# --- STEP 3: GENERATE PLOT ---
T_grid = np.logspace(-1.2, 1.3, 28)
ratios_tau1, ratios_tau4, ratios_xi0, enh_tau1 = [], [], [], []
for T_th in T_grid:
    vp, vl, tp, tl, lp, ll = thermal_variances_fast(T_th, T_det=1.0, sigma=1.0, xi=1.0/6.0)
    ratios_tau1.append((vl + tl + ll) / (vp + tp + lp))
    enh_tau1.append((vp + tp + lp) / vp)
    vp4, vl4, tp4, tl4, lp4, ll4 = thermal_variances_fast(T_th, T_det=4.0, sigma=1.0, xi=1.0/6.0)
    ratios_tau4.append((vl4 + tl4 + ll4) / (vp4 + tp4 + lp4))
    vp0, vl0, tp0, tl0, lp0, ll0 = thermal_variances_fast(T_th, T_det=1.0, sigma=1.0, xi=0.0)
    ratios_xi0.append((vl0 + tl0 + ll0) / (vp0 + tp0 + lp0))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.9))
ax1.semilogx(T_grid, ratios_tau4, '-o', color='#b22222', lw=2.0, ms=3.5, label=r'Conformal $\xi=1/6$, $\tau=4$')
ax1.semilogx(T_grid, ratios_tau1, '-s', color='#1f4e79', lw=2.0, ms=3.5, label=r'Conformal $\xi=1/6$, $\tau=1$')
ax1.semilogx(T_grid, ratios_xi0, '--^', color='#2e8b8b', lw=1.8, ms=3.5, label=r'Minimal $\xi=0$, $\tau=1$')
ax1.axhline(3.0, color='gray', ls=':', lw=1.3, label=r'Static Landau limit ($3:1$)')
ax1.set_xlabel(r'Dimensionless Temperature $T_{\mathrm{th}}\sigma$')
ax1.set_ylabel(r'Directional Anisotropy Ratio $\sigma_\parallel^2/\sigma_\perp^2$')
ax1.set_title(r'(a) Thermal Restoration of $3:1$ Anisotropy ($m=0$)')
ax1.set_ylim(1.2, 3.2)
ax1.grid(True, which='both', ls=':', alpha=0.45)
ax1.legend(loc='lower right', fontsize=8.2)

ax2.loglog(T_grid, enh_tau1, '-o', color='#1f4e79', lw=2.0, ms=3.5, label=r'Exact thermal/vacuum ($\xi=1/6, \tau=1$)')
T_ref = T_grid[T_grid >= 1.5]
ax2.loglog(T_ref, enh_tau1[-1] * (T_ref / T_grid[-1])**5, '--', color='#d97706', lw=1.5, label=r'Asymptote $\propto (T_{\mathrm{th}}\sigma)^5$')
ax2.set_xlabel(r'Dimensionless Temperature $T_{\mathrm{th}}\sigma$')
ax2.set_ylabel(r'Variance Enhancement $\sigma_\perp^2(T_{\mathrm{th}}) / \sigma_\perp^2(0)$')
ax2.set_title(r'(b) Thermal Variance Enhancement vs. $T_{\mathrm{th}}\sigma$')
ax2.grid(True, which='both', ls=':', alpha=0.45)
ax2.legend(loc='upper left', fontsize=8.2)

os.makedirs("artifacts/file_generation/ttl=63d/output", exist_ok=True)
out_png = "artifacts/file_generation/ttl=63d/output/part2_thermal_anisotropy.png"
fig.tight_layout()
fig.savefig(out_png, dpi=200)
plt.close(fig)
print(f"\nCompleted in {time.time() - t0:.2f}s! Saved plot: {out_png}")
