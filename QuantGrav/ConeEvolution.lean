import Mathlib

/-!
# The evolution between the cones

The phase of Theorems 9.19 and 9.21 (Theorem G of the introduction) of
*Quantization of Gravity in Every Dimension*:
`S_L(ω) = Γ(iω) Γ(L+1-iω) / (Γ(-iω) Γ(L+1+iω))` with `L = ℓ + (D-4)/2`.

* `‖S_L(ω)‖ = 1` for every real `ω ≠ 0` and every real `L`: the evolution is unitary on each
  mode.
* For integer `L`, that is for even `D`, `S_L(ω) = -∏_{j=1}^{L} (j - iω)/(j + iω)`.
-/

namespace QuantGrav

open Complex Finset

/-- The phase of the evolution between the cones. -/
noncomputable def phaseSL (L ω : ℝ) : ℂ :=
  Gamma (I * ω) * Gamma (L + 1 - I * ω) / (Gamma (-(I * ω)) * Gamma (L + 1 + I * ω))

/-- A complex number with nonzero imaginary part is not a pole of `Γ`. -/
theorem Gamma_ne_zero_of_im_ne_zero {s : ℂ} (hs : s.im ≠ 0) : Gamma s ≠ 0 := by
  apply Gamma_ne_zero
  intro m hm
  apply hs
  rw [hm]
  simp

/-- The denominator of `S_L(ω)` is the complex conjugate of the numerator. -/
theorem phaseSL_den_eq_conj (L ω : ℝ) :
    Gamma (-(I * ω)) * Gamma (L + 1 + I * ω) =
      (starRingEnd ℂ) (Gamma (I * ω) * Gamma (L + 1 - I * ω)) := by
  rw [map_mul, ← Gamma_conj, ← Gamma_conj]
  congr 2
  · simp [Complex.conj_ofReal]
  · simp [Complex.conj_ofReal]

/-- Theorems 9.19 and 9.21: `|S_L(ω)| = 1` for real `ω ≠ 0` and real `L`. -/
theorem norm_phaseSL (L ω : ℝ) (hω : ω ≠ 0) : ‖phaseSL L ω‖ = 1 := by
  have h1 : Gamma (I * ω) ≠ 0 := Gamma_ne_zero_of_im_ne_zero (by simpa using hω)
  have h2 : Gamma (L + 1 - I * ω) ≠ 0 := Gamma_ne_zero_of_im_ne_zero (by simpa using hω)
  have hz : Gamma (I * ω) * Gamma (L + 1 - I * ω) ≠ 0 := mul_ne_zero h1 h2
  rw [phaseSL, phaseSL_den_eq_conj, norm_div, Complex.norm_conj]
  exact div_self (norm_ne_zero_iff.mpr hz)

/-- `Γ(L + 1 + s) = Γ(1 + s) ∏_{j=1}^{L} (j + s)` when no factor vanishes. -/
theorem Gamma_nat_add_one_add {s : ℂ} (hs : s.im ≠ 0) (L : ℕ) :
    Gamma (L + 1 + s) = Gamma (1 + s) * ∏ j ∈ range L, ((j : ℂ) + 1 + s) := by
  induction L with
  | zero => simp
  | succ n ih =>
    have hne : (n : ℂ) + 1 + s ≠ 0 := by
      intro h
      apply hs
      have := congrArg Complex.im h
      simpa using this
    rw [prod_range_succ, ← mul_assoc, ← ih]
    rw [show ((n + 1 : ℕ) : ℂ) + 1 + s = ((n : ℂ) + 1 + s) + 1 by push_cast; ring]
    rw [Gamma_add_one _ hne]
    ring

/-- Theorems 9.19 and 9.21 for even `D`: with integer `L`,
`S_L(ω) = -∏_{j=1}^{L} (j - iω)/(j + iω)`. -/
theorem phaseSL_nat (L : ℕ) {ω : ℝ} (hω : ω ≠ 0) :
    phaseSL L ω = -∏ j ∈ range L, (((j : ℂ) + 1 - I * ω) / ((j : ℂ) + 1 + I * ω)) := by
  have him1 : (-(I * (ω : ℂ))).im ≠ 0 := by simpa using hω
  have him2 : (I * (ω : ℂ)).im ≠ 0 := by simpa using hω
  have hA := Gamma_nat_add_one_add him1 L
  have hB := Gamma_nat_add_one_add him2 L
  have hg1 : Gamma (I * ω) ≠ 0 := Gamma_ne_zero_of_im_ne_zero him2
  have hg2 : Gamma (-(I * ω)) ≠ 0 := Gamma_ne_zero_of_im_ne_zero him1
  have hiω : I * (ω : ℂ) ≠ 0 := mul_ne_zero I_ne_zero (ofReal_ne_zero.mpr hω)
  -- `Γ(1 + s) = s Γ(s)`
  have hC : Gamma (1 + -(I * ω)) = -(I * ω) * Gamma (-(I * ω)) := by
    rw [add_comm, Gamma_add_one _ (neg_ne_zero.mpr hiω)]
  have hD : Gamma (1 + I * ω) = I * ω * Gamma (I * ω) := by
    rw [add_comm, Gamma_add_one _ hiω]
  have hprod : ∀ j ∈ range L, ((j : ℂ) + 1 + I * ω) ≠ 0 := by
    intro j _ h
    have := congrArg Complex.im h
    simp at this
    exact hω this
  have hP : ∏ j ∈ range L, ((j : ℂ) + 1 + I * ω) ≠ 0 := prod_ne_zero_iff.mpr hprod
  rw [phaseSL]
  rw [show ((L : ℝ) : ℂ) + 1 - I * ω = (L : ℂ) + 1 + -(I * ω) by push_cast; ring,
    show ((L : ℝ) : ℂ) + 1 + I * ω = (L : ℂ) + 1 + I * ω by push_cast; ring, hA, hB, hC, hD,
    prod_div_distrib]
  simp only [sub_eq_add_neg]
  have hω' : (ω : ℂ) ≠ 0 := ofReal_ne_zero.mpr hω
  field_simp

end QuantGrav
