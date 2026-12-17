# Passive Tidal Curvature Fluctuations from a Quantum Scalar Field

Reproducibility package, numerical verification scripts, and supplementary **Lean 4** algebraic verification scripts accompanying the manuscript:

> *Directional Anisotropy, Curvature-Coupling Dependence, and Vacuum-to-Thermal Regimes of Smeared Passive Tidal Curvature Fluctuations from a Quantum Scalar Field*

## Repository Structure

```text
.
├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── lean/
│   ├── VerifyPaper.lean                   # Lean 4 checks of vacuum algebraic identities (Theorem 1, Eqs. 16–32)
│   └── VerifyPart2Thermal.lean            # Lean 4 checks of thermal Landau-channel algebraic identities (Theorem 2)
├── scripts/
│   ├── verify_symbolic.py                 # SymPy checks of vertex conservation, trace, spectral densities, and Eq. (33)
│   ├── verify_numerical.py                # Independent quadrature benchmarks for Tables III–V and Eq. (28)
│   ├── verify_resonant_detector.py        # Underdamped resonant oscillator sweep across Omega0 = 2m (Figure 3)
│   ├── verify_part2_thermal_numerical.py  # Vectorized 3D Bose–Einstein thermal quadrature (Figure 4)
│   ├── stress_test_part2.py               # Convergence, light-cone, arbitrary-(m, xi), and causal-filter stress tests (Table VI)
│   └── generate_figures.py                # Vector PDF figure generator (Figures 1–2)
└── manuscript/
    ├── passive_tidal_fluctuations_final_revtex42.tex
    ├── fig1_anisotropy_tau.pdf
    ├── fig2_heavy_and_short_time.pdf
    ├── fig3_resonant_threshold.pdf
    └── fig3_thermal_landau.pdf
```

## Quick Start

```bash
pip install -r requirements.txt
python3 scripts/verify_symbolic.py
python3 scripts/verify_numerical.py
python3 scripts/verify_resonant_detector.py
python3 scripts/stress_test_part2.py
lean lean/VerifyPaper.lean
lean lean/VerifyPart2Thermal.lean
```
