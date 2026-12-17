import os
import numpy as np
from scipy import integrate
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
    "legend.fontsize": 8.3,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
})

def resonant_variances(Omega0, m=1.0, xi=0.0, T=0.5, sigma=1.0, Q=5.0):
    """
    Evaluates the smeared tidal variances (sigma_perp^2, sigma_para^2) in units of L^2 G^2
    for the damped harmonic-oscillator detector Eq. (21)-(22) with transfer function
      |r_res(omega)|^2 = exp(-T^2 omega^2) / [(Omega0^2 - omega^2)^2 + 4 gamma^2 omega^2],
    where gamma = Omega0 / (2 Q).
    """
    gamma = Omega0 / (2.0 * Q)
    s_min = 4.0 * m**2

    # Vectorized 2D Gauss-Legendre quadrature over p and s for speed and high precision
    Np, Ns = 40, 64
    xp, wp = np.polynomial.legendre.leggauss(Np)
    xs, ws = np.polynomial.legendre.leggauss(Ns)

    p_max = 6.0 / sigma
    p = 0.5 * p_max * (xp + 1.0)
    wp_scaled = 0.5 * p_max * wp * (p**2) * np.exp(-sigma**2 * p**2)

    # Split s = 4m^2 + u with u in [0, 30] using clustered mapping u = 30 * t^2
    # to resolve the beta(s) threshold and sharp Omega0^2 resonance cleanly!
    t = 0.5 * (xs + 1.0)
    wt = 0.5 * ws
    u_max = 35.0
    u = u_max * (t**2)
    du_dt = 2.0 * u_max * t
    s = s_min + u  # shape (Ns,)
    beta = np.sqrt(np.maximum(0.0, 1.0 - s_min / s))

    # Broadcast (Ns, Np)
    S = s[:, None]
    P2 = (p**2)[None, :]
    W2 = S + P2
    denom = (Omega0**2 - W2)**2 + 4.0 * (gamma**2) * W2
    kernel = np.exp(-T**2 * W2) / (denom * np.sqrt(W2))

    weight_2d = (wt * du_dt)[:, None] * wp_scaled[None, :] * kernel

    b5 = (beta**5)[:, None]
    c0 = (((1.0 - 6.0 * xi + 2.0 * m**2 / s)**2) * beta)[:, None]

    poly_p2 = 0.5 * S**2 + (2.0 / 3.0) * S * P2 + (19.0 / 90.0) * P2**2
    poly_l2 = (2.0 / 3.0) * S**2 + (8.0 / 9.0) * S * P2 + (16.0 / 45.0) * P2**2
    poly_p0 = P2**2 / 15.0
    poly_l0 = S**2 + (4.0 / 3.0) * S * P2 + (8.0 / 15.0) * P2**2

    sp2 = (1.0 / (60.0 * np.pi**2)) * np.sum(weight_2d * b5 * poly_p2)
    sl2 = (1.0 / (60.0 * np.pi**2)) * np.sum(weight_2d * b5 * poly_l2)
    sp0 = (1.0 / (72.0 * np.pi**2)) * np.sum(weight_2d * c0 * poly_p0)
    sl0 = (1.0 / (72.0 * np.pi**2)) * np.sum(weight_2d * c0 * poly_l0)
    return sp2 + sp0, sl2 + sl0

print("=== RESONANT DETECTOR THRESHOLD BENCHMARK (m=1, sigma=1, T=0.5, Q=5) ===")
for xi_val, name in [(0.0, "xi=0 (minimal)"), (1.0/6.0, "xi=1/6 (conformal)"), (0.25, "xi=1/4 (threshold-cancel)")]:
    print(f"\n--- {name} ---")
    for r_w in [0.5, 0.9, 1.0, 1.1, 1.5, 2.0]:
        sp, sl = resonant_variances(2.0 * r_w, m=1.0, xi=xi_val, T=0.5, sigma=1.0, Q=5.0)
        print(f"  Omega0/(2m) = {r_w:4.2f}: sig_perp^2 = {sp:.3e}, sig_para^2 = {sl:.3e}, ratio = {sl/sp:.3f}")

# Generate Figure: Anisotropy Ratio vs Omega0/(2m)
w_ratios = np.linspace(0.4, 2.4, 60)
r_xi0_Q5, r_xi0_Q2, r_conformal_Q5, r_cancel_Q5 = [], [], [], []
for rw in w_ratios:
    Om0 = 2.0 * rw
    sp, sl = resonant_variances(Om0, m=1.0, xi=0.0, T=0.5, sigma=1.0, Q=5.0)
    r_xi0_Q5.append(sl / sp)
    sp, sl = resonant_variances(Om0, m=1.0, xi=0.0, T=0.5, sigma=1.0, Q=2.0)
    r_xi0_Q2.append(sl / sp)
    sp, sl = resonant_variances(Om0, m=1.0, xi=1.0/6.0, T=0.5, sigma=1.0, Q=5.0)
    r_conformal_Q5.append(sl / sp)
    sp, sl = resonant_variances(Om0, m=1.0, xi=0.25, T=0.5, sigma=1.0, Q=5.0)
    r_cancel_Q5.append(sl / sp)

fig, ax = plt.subplots(figsize=(6.8, 3.6))
ax.plot(w_ratios, r_xi0_Q5, color='#1f4e79', lw=2.1, label=r'$\xi = 0$ (minimal), $Q = 5$')
ax.plot(w_ratios, r_xi0_Q2, color='#1f4e79', ls='--', lw=1.6, label=r'$\xi = 0$ (minimal), $Q = 2$')
ax.plot(w_ratios, r_conformal_Q5, color='#b22222', lw=1.9, label=r'$\xi = 1/6$ (conformal), $Q = 5$')
ax.plot(w_ratios, r_cancel_Q5, color='#2e8b8b', ls='-.', lw=1.8, label=r'$\xi = 1/4$ (threshold cancellation), $Q = 5$')
ax.axvline(1.0, color='gray', ls=':', lw=1.3, label=r'Pair-creation threshold $\Omega_0 = 2m$')
ax.set_xlim(0.4, 2.4)
ax.set_ylim(0, 27.5)
ax.set_xlabel(r'Resonant Frequency Ratio $\Omega_0 / (2m)$')
ax.set_ylabel(r'Directional Anisotropy Ratio $\sigma_\parallel^2 / \sigma_\perp^2$')
ax.set_title(r'Resonant Anisotropy Across the $2m$ Threshold ($m\sigma = 1,\, T = 0.5\sigma$)')
ax.grid(True, ls=':', alpha=0.45)
ax.legend(loc='upper right', framealpha=0.94)
fig.tight_layout()
out_pdf = os.path.join(OUT_DIR, "fig3_resonant_threshold.pdf")
fig.savefig(out_pdf, bbox_inches='tight', pad_inches=0.05)
plt.close(fig)
print("\nGenerated resonant threshold figure:", out_pdf)
