import Mathlib

/-!
# Classical limit estimates (Theorem 5.4)

In the displaced Fock state the expectation of a Weyl operator is `e^{i ℓ} e^{-ħ ‖kF‖²/4}`. Its
distance to the classical value `e^{i ℓ}` is at most `ħ ‖kF‖² / 4`, and the area correction factor
`e^{ħ c / 4}` tends to one.
-/

namespace QuantGrav

open Real Filter Topology

theorem one_sub_exp_neg_le (x : ℝ) : 1 - Real.exp (-x) ≤ x := by
  linarith [Real.add_one_le_exp (-x)]

/-- `‖e^{iℓ} e^{-x} - e^{iℓ}‖ ≤ x` for `x ≥ 0`. -/
theorem coherent_weyl_error (ℓ x : ℝ) (hx : 0 ≤ x) :
    ‖Complex.exp (ℓ * Complex.I) * (Real.exp (-x) : ℂ) - Complex.exp (ℓ * Complex.I)‖ ≤ x := by
  rw [show Complex.exp (ℓ * Complex.I) * (Real.exp (-x) : ℂ) - Complex.exp (ℓ * Complex.I)
      = Complex.exp (ℓ * Complex.I) * ((Real.exp (-x) - 1 : ℝ) : ℂ) by push_cast; ring]
  rw [norm_mul, Complex.norm_exp_ofReal_mul_I, one_mul, Complex.norm_real, Real.norm_eq_abs]
  have h1 : Real.exp (-x) ≤ 1 := Real.exp_le_one_iff.mpr (by linarith)
  rw [abs_of_nonpos (by linarith)]
  linarith [one_sub_exp_neg_le x]

/-- The area correction `e^{ħ c / 4}` of Theorem 5.4 tends to `1` as `ħ → 0`. -/
theorem area_correction_tendsto (c : ℝ) :
    Tendsto (fun ħ : ℝ => Real.exp (ħ * c / 4)) (𝓝 0) (𝓝 1) := by
  have : Continuous fun ħ : ℝ => Real.exp (ħ * c / 4) := by fun_prop
  simpa using this.tendsto 0

end QuantGrav
