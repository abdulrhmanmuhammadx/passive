/-!
Formal Verification in Lean 4 of Core Algebraic & Structural Theorems in:
"Directional Anisotropy, Curvature-Coupling Dependence, and Mass-Time Regimes
of Smeared Passive Tidal Curvature Fluctuations from a Quantum Scalar Field"
-/

namespace PassiveTidalVerification

/-! ## 1. Exact Rational Arithmetic (Kernel-Verified, Zero Axioms) -/

structure Q where
  num : Int
  den : Int
  hden : den > 0

def Q.equiv (a b : Q) : Prop := a.num * b.den = b.num * a.den

infix:50 " ≈ " => Q.equiv

instance (a b : Q) : Decidable (a ≈ b) :=
  inferInstanceAs (Decidable (a.num * b.den = b.num * a.den))

def Q.ofInt (n : Int) : Q := ⟨n, 1, by omega⟩
def Q.mkPos (n : Int) (d : Int) (hd : d > 0) : Q := ⟨n, d, hd⟩

def Q.add (a b : Q) : Q :=
  ⟨a.num * b.den + b.num * a.den, a.den * b.den, Int.mul_pos a.hden b.hden⟩

def Q.sub (a b : Q) : Q :=
  ⟨a.num * b.den - b.num * a.den, a.den * b.den, Int.mul_pos a.hden b.hden⟩

def Q.mul (a b : Q) : Q :=
  ⟨a.num * b.num, a.den * b.den, Int.mul_pos a.hden b.hden⟩

instance : Add Q := ⟨Q.add⟩
instance : Sub Q := ⟨Q.sub⟩
instance : Mul Q := ⟨Q.mul⟩

/-! ## 2. Theorem 1: Universal SO(3) 3:1 Ratio iff alpha = 1 (xi = 0 or xi = 1/3) -/

/-- In Eq. (20) at m -> 0+, the coefficient of (A_ik A_jl + A_il A_jk) is 1/30,
    and the coefficient of A_ij A_kl is alpha/18 - 1/45 (in units of pi*G^2).
    Cleared of denominators: alpha/18 - 1/45 = 1/30 <-> alpha = 1. -/
theorem total_symmetry_iff_alpha_eq_one (alpha : Q) :
    (Q.mkPos 1 18 (by omega) * alpha - Q.mkPos 1 45 (by omega)) ≈ Q.mkPos 1 30 (by omega)
    ↔ alpha ≈ Q.ofInt 1 := by
  simp only [Q.equiv, HSub.hSub, HMul.hMul, Sub.sub, Mul.mul, Q.sub, Q.mul, Q.mkPos, Q.ofInt]
  grind

/-- alpha = (1 - 6*xi)^2 = 1 iff xi = 0 or xi = 1/3.
    Proved over exact rationals Q (zero sorry). -/
theorem coupling_universality_iff (xi : Q) :
    let one := Q.ofInt 1
    let six := Q.ofInt 6
    let diff := one - six * xi
    (diff * diff) ≈ one ↔ (xi ≈ Q.ofInt 0 ∨ xi ≈ Q.mkPos 1 3 (by omega)) := by
  simp only [Q.equiv, HSub.hSub, HMul.hMul, Sub.sub, Mul.mul, Q.sub, Q.mul, Q.ofInt, Q.mkPos]
  constructor
  · intro h
    have hfactor : xi.num * (3 * xi.num - xi.den) = 0 := by
      have h12 : 12 * (xi.num * (3 * xi.num - xi.den)) = 0 := by grind
      omega
    rcases Int.mul_eq_zero.mp hfactor with h0 | h3
    · left; grind
    · right; grind
  · intro h
    rcases h with h0 | h3 <;> grind

/-- Pointwise contraction of the unique totally symmetric isotropic rank-4 tensor
    T_{ijkl} = delta_ij delta_kl + delta_ik delta_jl + delta_il delta_jk
    with unit vector n = (0, 0, 1) yields transverse weight 1 and longitudinal weight 3. -/
def kron (i j : Fin 3) : Int := if i = j then 1 else 0

def totSymTensor (i j k l : Fin 3) : Int :=
  kron i j * kron k l + kron i k * kron j l + kron i l * kron j k

theorem so3_totally_symmetric_3_to_1 :
    totSymTensor 2 2 2 2 = 3 ∧
    totSymTensor 0 2 0 2 = 1 ∧
    totSymTensor 1 2 1 2 = 1 ∧
    totSymTensor 0 2 1 2 = 0 ∧
    totSymTensor 0 2 2 2 = 0 := by
  decide

/-! ## 3. Threshold Cancellation at s = 4*m^2 (Section 3) -/

/-- At s = 4*m^2 (with m != 0), 1 - 6*xi + 2*m^2/(4*m^2) = 3/2 - 6*xi = (3/2)*(1 - 4*xi).
    This vanishes iff xi = 1/4. -/
theorem threshold_cancellation_iff (xi : Q) :
    (Q.ofInt 1 - Q.ofInt 6 * xi + Q.mkPos 1 2 (by omega)) ≈ Q.ofInt 0
    ↔ xi ≈ Q.mkPos 1 4 (by omega) := by
  simp only [Q.equiv, HAdd.hAdd, HSub.hSub, HMul.hMul, Add.add, Sub.sub, Mul.mul,
             Q.add, Q.sub, Q.mul, Q.ofInt, Q.mkPos]
  grind

/-- At conformal coupling xi = 1/6, (1 - 4*xi)^2 = 1/9 != 0. -/
theorem conformal_threshold_nonzero :
    let xi := Q.mkPos 1 6 (by omega)
    let f := Q.ofInt 1 - Q.ofInt 4 * xi
    (f * f) ≈ Q.mkPos 1 9 (by omega) := by
  decide

/-! ## 4. Fixed-Observer Tidal Tensor Algebra in (+,-,-,-) (Eqs. 16-20) -/

/-- r^mu_i(k) = k_0 delta^mu_i - k_i delta^mu_0, for spatial index i in {0,1,2} (representing 1,2,3) -/
def rVec (k : Fin 4 → Int) (i : Fin 3) (mu : Fin 4) : Int :=
  if mu.val = 0 then -(k ⟨i.val + 1, by omega⟩)
  else if mu.val = i.val + 1 then k 0
  else 0

/-- Spatial projector A_{ij}(k) = k_0^2 delta_{ij} - k_i k_j -/
def Aproj (k : Fin 4 → Int) (i j : Fin 3) : Int :=
  (if i = j then k 0 * k 0 else 0) - k ⟨i.val + 1, by omega⟩ * k ⟨j.val + 1, by omega⟩

/-- Eq. (17a): k_mu r^mu_i = 0 identically for all 4-momenta k and spatial indices i. -/
theorem eq17_transversality (k : Fin 4 → Int) (i : Fin 3) :
    (k 0 * rVec k i 0 + k 1 * rVec k i 1 + k 2 * rVec k i 2 + k 3 * rVec k i 3) = 0 := by
  match i with
  | ⟨0, _⟩ | ⟨1, _⟩ | ⟨2, _⟩ => simp [rVec]; grind

/-- Eq. (17b): r^mu_i eta_{mu nu} r^nu_j = -A_{ij}(k) identically in (+,-,-,-). -/
theorem eq17_contraction (k : Fin 4 → Int) (i j : Fin 3) :
    (rVec k i 0 * rVec k j 0 - rVec k i 1 * rVec k j 1
     - rVec k i 2 * rVec k j 2 - rVec k i 3 * rVec k j 3) = -(Aproj k i j) := by
  match i, j with
  | ⟨0, _⟩, ⟨0, _⟩ | ⟨0, _⟩, ⟨1, _⟩ | ⟨0, _⟩, ⟨2, _⟩
  | ⟨1, _⟩, ⟨0, _⟩ | ⟨1, _⟩, ⟨1, _⟩ | ⟨1, _⟩, ⟨2, _⟩
  | ⟨2, _⟩, ⟨0, _⟩ | ⟨2, _⟩, ⟨1, _⟩ | ⟨2, _⟩, ⟨2, _⟩ =>
    simp [rVec, Aproj]; grind

/-- Eq. (20) prefactor reductions from Eq. (15) and Eqs. (18)-(19):
    (4/15)*(1/4) = 1/15 and (8/3)*(1/48) = 1/18. -/
theorem eq20_prefactors :
    (Q.mkPos 4 15 (by omega) * Q.mkPos 1 4 (by omega)) ≈ Q.mkPos 1 15 (by omega) ∧
    (Q.mkPos 8 3 (by omega) * Q.mkPos 1 48 (by omega)) ≈ Q.mkPos 1 18 (by omega) := by
  decide

/-! ## 5. Polynomial Reduction from Eqs. (23)-(24) to Eqs. (28)-(31) -/

/-- Substituting omega^2 = s + p^2 into Eq. (24) transverse polynomial:
    (1/2)*w^4 - (1/3)*w^2*p^2 + (2/45)*p^4 = (1/2)*s^2 + (2/3)*s*p^2 + (19/90)*p^4.
    Cleared of denominator 90. -/
theorem eq28_poly_reduction (s p2 : Int) :
    45 * (s + p2) * (s + p2) - 30 * (s + p2) * p2 + 4 * p2 * p2
    = 45 * s * s + 60 * s * p2 + 19 * p2 * p2 := by
  grind

/-- Substituting omega^2 = s + p^2 into Eq. (24) longitudinal polynomial:
    (2/3)*w^4 - (4/9)*w^2*p^2 + (2/15)*p^4 = (2/3)*s^2 + (8/9)*s*p^2 + (16/45)*p^4.
    Cleared of denominator 45. -/
theorem eq29_poly_reduction (s p2 : Int) :
    30 * (s + p2) * (s + p2) - 20 * (s + p2) * p2 + 6 * p2 * p2
    = 30 * s * s + 40 * s * p2 + 16 * p2 * p2 := by
  grind

/-- Substituting omega^2 = s + p^2 into Eq. (23) longitudinal polynomial:
    w^4 - (2/3)*w^2*p^2 + (1/5)*p^4 = s^2 + (4/3)*s*p^2 + (8/15)*p^4.
    Cleared of denominator 15. -/
theorem eq31_poly_reduction (s p2 : Int) :
    15 * (s + p2) * (s + p2) - 10 * (s + p2) * p2 + 3 * p2 * p2
    = 15 * s * s + 20 * s * p2 + 8 * p2 * p2 := by
  grind

/-! ## 6. Eq. (26) Asymptotic Anisotropy Ratios -/

/-- Both tau -> 0 limit (4 + 5*alpha)/3 and tau -> inf limit (96 + 120*alpha)/(67 + 5*alpha)
    equal 3 iff alpha = 1. -/
theorem eq26_limits_equal_three_iff (alpha : Q) :
    ((Q.ofInt 4 + Q.ofInt 5 * alpha) ≈ Q.ofInt 9 ↔ alpha ≈ Q.ofInt 1) ∧
    ((Q.ofInt 96 + Q.ofInt 120 * alpha) ≈ Q.ofInt 3 * (Q.ofInt 67 + Q.ofInt 5 * alpha)
      ↔ alpha ≈ Q.ofInt 1) := by
  simp only [Q.equiv, HAdd.hAdd, HMul.hMul, Add.add, Mul.mul, Q.add, Q.mul, Q.ofInt]
  have hd : alpha.den ≠ 0 := Int.ne_of_gt alpha.hden
  constructor
  · grind
  · constructor
    · intro h
      have h0 : (alpha.num - alpha.den) * alpha.den = 0 := by
        have h105 : 105 * ((alpha.num - alpha.den) * alpha.den) = 0 := by grind
        omega
      rcases Int.mul_eq_zero.mp h0 with h1 | h2
      · grind
      · exact absurd h2 hd
    · intro h; grind

end PassiveTidalVerification
