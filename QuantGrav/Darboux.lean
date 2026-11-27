import Mathlib

/-!
# The polarized Darboux chart (Lemma 4.2 and Theorem 4.3)

Formal versions of the algebraic and one-variable identities behind the global Darboux chart:

* the polarized conformal metric `q̄ = exp(x H) = cosh x · 1 + sinh x · H` with `H² = 1`,
  `tr H = 0` has determinant one, inverse `q̄(-x)`, derivative `q̄ H`, and
  `tr((a H)(b H)) = 2 a b`, which gives `tr(q̄⁻¹ ∂q̄ q̄⁻¹ δq̄) = 2 x' δx`;
* the pointwise identity `K x' δx = X' δX - X X' δκ / 2` for `K = e^κ`, `x = e^{-κ/2} X`;
* the corner identity `e^κ δΓ = δ(e^κ Γ) - Γ e^κ δκ` (product rule) and the coefficient of `δκ`;
* the integration by parts `∫ v² X X' = -∫ v X²` for `X` vanishing at the ends;
* nondegeneracy: `v (v X)' = 0` and `X(1) = 0` force `X = 0`;
* the chiral variables: `t ↦ e^t X(e^t)` has derivative `v (v X)'` at `v = e^t`.
-/

namespace QuantGrav

open Real Matrix

section Polar

variable (H : Matrix (Fin 2) (Fin 2) ℝ)

/-- The polarized conformal metric `exp(x H)` for `H² = 1`. -/
noncomputable def polar (x : ℝ) : Matrix (Fin 2) (Fin 2) ℝ := Real.cosh x • 1 + Real.sinh x • H

theorem polar_mul_polar_neg (hH : H * H = 1) (x : ℝ) : polar H x * polar H (-x) = 1 := by
  have e : polar H x * polar H (-x) = (Real.cosh x * Real.cosh x) • (1 : Matrix (Fin 2) (Fin 2) ℝ)
      + (Real.cosh x * -Real.sinh x) • H + (Real.sinh x * Real.cosh x) • H
      + (Real.sinh x * -Real.sinh x) • (H * H) := by
    simp only [polar, Real.cosh_neg, Real.sinh_neg, add_mul, mul_add, Matrix.smul_mul,
      Matrix.mul_smul, Matrix.one_mul, Matrix.mul_one, smul_smul]
    module
  calc polar H x * polar H (-x)
      = (Real.cosh x * Real.cosh x + Real.sinh x * -Real.sinh x) • (1 : Matrix (Fin 2) (Fin 2) ℝ)
        + (Real.cosh x * -Real.sinh x + Real.sinh x * Real.cosh x) • H := by
        rw [e, hH]; module
    _ = (1 : ℝ) • (1 : Matrix (Fin 2) (Fin 2) ℝ) + (0 : ℝ) • H := by
        congr 2
        · linear_combination Real.cosh_sq_sub_sinh_sq x
        · ring
    _ = 1 := by simp

/-- `∂ₓ exp(x H) = exp(x H) H`: the derivative of the entries is `sinh x · 1 + cosh x · H`. -/
theorem polar_deriv_eq (hH : H * H = 1) (x : ℝ) :
    Real.sinh x • (1 : Matrix (Fin 2) (Fin 2) ℝ) + Real.cosh x • H = polar H x * H := by
  simp only [polar, add_mul, smul_mul_assoc, one_mul, hH]
  abel

theorem polar_hasDerivAt_entry (i j : Fin 2) (x : ℝ) :
    HasDerivAt (fun x => polar H x i j)
      (Real.sinh x * (1 : Matrix (Fin 2) (Fin 2) ℝ) i j + Real.cosh x * H i j) x := by
  simp only [polar, Matrix.add_apply, Matrix.smul_apply, smul_eq_mul]
  exact ((Real.hasDerivAt_cosh x).mul_const _).add ((Real.hasDerivAt_sinh x).mul_const _)

theorem trace_smul_mul_smul (hH : H * H = 1) (a b : ℝ) : trace ((a • H) * (b • H)) = 2 * a * b := by
  rw [smul_mul_assoc, mul_smul_comm, smul_smul, hH, trace_smul, trace_one]
  simp
  ring

theorem det_polar (hH : H * H = 1) (htr : trace H = 0) (x : ℝ) : det (polar H x) = 1 := by
  have h00 : H 0 0 * H 0 0 + H 0 1 * H 1 0 = 1 := by
    have := congrFun (congrFun hH 0) 0
    simpa [Matrix.mul_apply, Fin.sum_univ_two] using this
  have htr' : H 0 0 + H 1 1 = 0 := by simpa [Matrix.trace, Fin.sum_univ_two] using htr
  have hcs := Real.cosh_sq_sub_sinh_sq x
  rw [Matrix.det_fin_two]
  simp only [polar, Matrix.add_apply, Matrix.smul_apply, smul_eq_mul, Matrix.one_apply_eq,
    Matrix.one_apply_ne (show (0 : Fin 2) ≠ 1 by decide),
    Matrix.one_apply_ne (show (1 : Fin 2) ≠ 0 by decide)]
  linear_combination (Real.cosh x * Real.sinh x + Real.sinh x ^ 2 * H 0 0) * htr'
    - Real.sinh x ^ 2 * h00 + hcs

end Polar

/-- Pointwise identity of Theorem 4.3: with `K = e^κ` and `x = e^{-κ/2} X`,
`K x' δx = X' (δX - X δκ / 2)`. -/
theorem darboux_pointwise (κ X X' dX dκ : ℝ) :
    Real.exp κ * (Real.exp (-κ / 2) * X') * (Real.exp (-κ / 2) * (dX - X * dκ / 2))
      = X' * dX - X * X' * dκ / 2 := by
  have h : Real.exp κ * Real.exp (-κ / 2) * Real.exp (-κ / 2) = 1 := by
    rw [← Real.exp_add, ← Real.exp_add, show κ + -κ / 2 + -κ / 2 = 0 by ring, Real.exp_zero]
  calc Real.exp κ * (Real.exp (-κ / 2) * X') * (Real.exp (-κ / 2) * (dX - X * dκ / 2))
      = (Real.exp κ * Real.exp (-κ / 2) * Real.exp (-κ / 2)) * (X' * (dX - X * dκ / 2)) := by ring
    _ = X' * dX - X * X' * dκ / 2 := by rw [h]; ring

/-- Coefficient of `δκ` in Theorem 4.3: `W/4 - e^κ Γ̃ = -D` with `W = e^κ I`,
`D = e^κ (Γ̃ - I/4)` and `I = ∫ v x² dv`. -/
theorem darboux_coeff (κ Γt I : ℝ) :
    Real.exp κ * I / 4 - Real.exp κ * Γt = -(Real.exp κ * (Γt - I / 4)) := by ring

/-- Corner identity `e^κ δΓ = δ(e^κ Γ) - Γ e^κ δκ`, as a product rule. -/
theorem corner_exact {κ Γ : ℝ → ℝ} {κ' Γ' s : ℝ} (hκ : HasDerivAt κ κ' s)
    (hΓ : HasDerivAt Γ Γ' s) :
    HasDerivAt (fun t => Real.exp (κ t) * Γ t)
      (Real.exp (κ s) * Γ' + Γ s * (Real.exp (κ s) * κ')) s := by
  exact (hκ.exp.mul hΓ).congr_deriv (by ring)

/-- Integration by parts `∫ v² X X' = -∫ v X²` for `X` vanishing at the end points. -/
theorem ibp_vsq {X X' : ℝ → ℝ} {a b : ℝ}
    (hX : ∀ v ∈ Set.uIcc a b, HasDerivAt X (X' v) v) (hX' : ContinuousOn X' (Set.uIcc a b))
    (ha : X a = 0) (hb : X b = 0) :
    ∫ v in a..b, v ^ 2 * X v * X' v = -∫ v in a..b, v * X v ^ 2 := by
  have hXc : ContinuousOn X (Set.uIcc a b) := fun v hv => (hX v hv).continuousAt.continuousWithinAt
  have hF : ∀ v ∈ Set.uIcc a b, HasDerivAt (fun v => v ^ 2 * X v ^ 2 / 2)
      (v * X v ^ 2 + v ^ 2 * X v * X' v) v := by
    intro v hv
    have h1 := ((hasDerivAt_pow 2 v).mul ((hX v hv).pow 2)).div_const 2
    refine h1.congr_deriv ?_
    norm_num
    ring
  have hc1 : ContinuousOn (fun v => v * X v ^ 2) (Set.uIcc a b) :=
    continuousOn_id.mul (hXc.pow 2)
  have hc2 : ContinuousOn (fun v => v ^ 2 * X v * X' v) (Set.uIcc a b) :=
    ((continuousOn_id.pow 2).mul hXc).mul hX'
  have hint := intervalIntegral.integral_eq_sub_of_hasDerivAt hF
    ((hc1.add hc2).intervalIntegrable)
  rw [intervalIntegral.integral_add hc1.intervalIntegrable hc2.intervalIntegrable] at hint
  simp only [ha, hb] at hint
  linarith

/-- Nondegeneracy of the radiative form: if `v (v X)' = 0`, so `(v X)' = 0`, on `[v₀, 1]`,
and `X 1 = 0`, then `X v₀ = 0`. -/
theorem kernel_trivial {X : ℝ → ℝ} {v₀ : ℝ} (hv₀ : 0 < v₀)
    (hX : ∀ v ∈ Set.uIcc v₀ 1, HasDerivAt (fun v => v * X v) 0 v) (h1 : X 1 = 0) : X v₀ = 0 := by
  have h := intervalIntegral.integral_eq_sub_of_hasDerivAt hX (intervalIntegrable_const)
  simp only [intervalIntegral.integral_zero, h1, mul_zero, zero_sub] at h
  have : v₀ * X v₀ = 0 := by linarith
  rcases mul_eq_zero.mp this with h' | h'
  · exact absurd h' hv₀.ne'
  · exact h'

/-- Chiral variables: `Y(t) = e^t X(e^t)` satisfies `∂ₜ Y = v (v X)'` at `v = e^t`. -/
theorem chiral_chain {X : ℝ → ℝ} {d t : ℝ} (h : HasDerivAt (fun v => v * X v) d (Real.exp t)) :
    HasDerivAt (fun t => Real.exp t * X (Real.exp t)) (Real.exp t * d) t := by
  exact (h.comp t (Real.hasDerivAt_exp t)).congr_deriv (mul_comm _ _)

end QuantGrav
