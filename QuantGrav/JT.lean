import Mathlib

/-!
# Orthogonality of the Jackiw-Teitelboim clock states (Example 6.2)

Chandrasekaran's states `Ψₙ = h e^{2π i n F(u*)} ξ` have overlaps `∫₀¹ e^{2π i (n - m) s} ds = δₙₘ`
after the substitution `s = F(u*)`. We prove the Fourier orthogonality relation.
-/

namespace QuantGrav

open Complex Real

theorem jt_orthogonal (n : ℤ) (hn : n ≠ 0) :
    ∫ x in (0 : ℝ)..1, Complex.exp (2 * π * Complex.I * n * x) = 0 := by
  have hc : (2 * π * Complex.I * n : ℂ) ≠ 0 := by
    have hpi : (π : ℂ) ≠ 0 := by exact_mod_cast Real.pi_ne_zero
    have hn' : (n : ℂ) ≠ 0 := by exact_mod_cast hn
    simp [hpi, hn', Complex.I_ne_zero]
  rw [integral_exp_mul_complex hc]
  have h1 : Complex.exp (2 * π * Complex.I * n * ((1 : ℝ) : ℂ)) = 1 := by
    rw [show (2 * π * Complex.I * n * ((1 : ℝ) : ℂ)) = n * (2 * π * Complex.I) by push_cast; ring]
    exact Complex.exp_int_mul_two_pi_mul_I n
  rw [h1]
  simp

theorem jt_normalized : ∫ x in (0 : ℝ)..1, Complex.exp (2 * π * Complex.I * (0 : ℤ) * x) = 1 := by
  simp

/-- Orthonormality of the phases `e^{2π i n s}` on `[0, 1]`. -/
theorem jt_orthonormal (m n : ℤ) :
    ∫ x in (0 : ℝ)..1, Complex.exp (2 * π * Complex.I * (n - m : ℤ) * x) = if m = n then 1 else 0 := by
  split_ifs with h
  · subst h; simp
  · exact jt_orthogonal (n - m) (sub_ne_zero.mpr (Ne.symm h))

end QuantGrav
