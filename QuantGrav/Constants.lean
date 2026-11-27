import Mathlib

/-!
# Arithmetic checks of constants (Remark 10.4, Theorem 7.2)

* Chandrasekaran's ratio `q = 257/302` gives `q/(1-q) = 257/45` and `q/(2(1-q)) - 1/2 = 106/45`,
  and `2 · 106/45 = 212/45 = C_local` (Sen's mixed ensemble).
* `q = 2x²/(1+x²)` solves `q = x²(2 - q)`, and then `q/(2(1-q)) = x²/(1-x²)`.
* The boost ratio of the two point function: `4 e^η / (1 + e^η)² = 1 / cosh²(η/2)`.
* The constant `c₁ = (1 - π²/24)⁻¹` of Theorem 7.2(3) is well defined and positive, and the
  remainder coefficient: `(1/(2 s²)) ((2/s)³/72) = 1/(18 s⁵)`.
-/

namespace QuantGrav

open Real

theorem ch_q_ratio : ((257 : ℚ) / 302) / (1 - 257 / 302) = 257 / 45 := by norm_num

theorem ch_log_coeff : ((257 : ℚ) / 302) / (2 * (1 - 257 / 302)) - 1 / 2 = 106 / 45 := by norm_num

theorem sen_mixed_coeff : (2 : ℚ) * (106 / 45) = 212 / 45 := by norm_num

theorem ch_q_solves (x : ℝ) : 2 * x ^ 2 / (1 + x ^ 2) = x ^ 2 * (2 - 2 * x ^ 2 / (1 + x ^ 2)) := by
  have h : (1 + x ^ 2) ≠ 0 := by positivity
  field_simp
  ring

theorem ch_q_entropy (x : ℝ) (hx : x ^ 2 < 1) :
    (2 * x ^ 2 / (1 + x ^ 2)) / (2 * (1 - 2 * x ^ 2 / (1 + x ^ 2))) = x ^ 2 / (1 - x ^ 2) := by
  have h1 : (1 + x ^ 2) ≠ 0 := by positivity
  have h2 : (1 - x ^ 2) ≠ 0 := by linarith
  have h3 : 1 - 2 * x ^ 2 / (1 + x ^ 2) = (1 - x ^ 2) / (1 + x ^ 2) := by
    field_simp
    ring
  rw [h3]
  field_simp

theorem boost_ratio (η : ℝ) : 4 * Real.exp η / (1 + Real.exp η) ^ 2 = 1 / Real.cosh (η / 2) ^ 2 := by
  have he : Real.exp η = Real.exp (η / 2) * Real.exp (η / 2) := by
    rw [← Real.exp_add]; ring_nf
  have hneg : Real.exp (-(η / 2)) = (Real.exp (η / 2))⁻¹ := Real.exp_neg _
  have hpos : 0 < Real.exp (η / 2) := Real.exp_pos _
  rw [Real.cosh_eq, hneg, he]
  field_simp
  ring

theorem c1_denominator_pos : 0 < 1 - π ^ 2 / 24 := by
  nlinarith [Real.pi_lt_four, Real.pi_pos]

theorem pair_remainder_coeff (s : ℝ) (hs : s ≠ 0) : 1 / (2 * s ^ 2) * ((2 / s) ^ 3 / 72) = 1 / (18 * s ^ 5) := by
  field_simp
  ring

end QuantGrav
