import Mathlib

/-!
# Sums over intermediate states (Proposition 10.3)

For an orthonormal family the series `∑ ‖⟪x, vᵢ⟫‖ ‖⟪vᵢ, y⟫‖` converges and is at most `‖x‖ ‖y‖`
(Bessel and Cauchy-Schwarz), and for a Hilbert basis `∑ ⟪φ, A bᵢ⟫ ⟪bᵢ, B ψ⟫ = ⟪φ, A B ψ⟫`. These are
general Hilbert space facts and hold for any bounded `A, B`.
-/

namespace QuantGrav

open scoped InnerProductSpace

variable {ι 𝕜 E : Type*} [RCLike 𝕜] [NormedAddCommGroup E] [InnerProductSpace 𝕜 E]

/-- Absolute convergence with the bound `‖x‖ ‖y‖`, for any orthonormal family. -/
theorem summable_and_tsum_le {v : ι → E} (hv : Orthonormal 𝕜 v) (x y : E) :
    (Summable fun i => ‖⟪v i, x⟫_𝕜‖ * ‖⟪v i, y⟫_𝕜‖) ∧
      ∑' i, ‖⟪v i, x⟫_𝕜‖ * ‖⟪v i, y⟫_𝕜‖ ≤ ‖x‖ * ‖y‖ := by
  have hx := hv.inner_products_summable x
  have hy := hv.inner_products_summable y
  have hpq : (2 : ℝ).HolderConjugate 2 := Real.HolderConjugate.two_two
  have hx' : Summable fun i => ‖⟪v i, x⟫_𝕜‖ ^ (2 : ℝ) := by simpa [Real.rpow_two] using hx
  have hy' : Summable fun i => ‖⟪v i, y⟫_𝕜‖ ^ (2 : ℝ) := by simpa [Real.rpow_two] using hy
  obtain ⟨hs, hle⟩ := Real.summable_and_inner_le_Lp_mul_Lq_tsum_of_nonneg hpq
    (fun i => norm_nonneg _) (fun i => norm_nonneg _) hx' hy'
  refine ⟨hs, hle.trans ?_⟩
  have bx : (∑' i, ‖⟪v i, x⟫_𝕜‖ ^ (2 : ℝ)) ^ (1 / (2 : ℝ)) ≤ ‖x‖ := by
    have hb := hv.tsum_inner_products_le x
    have h0 : 0 ≤ ∑' i, ‖⟪v i, x⟫_𝕜‖ ^ (2 : ℝ) := tsum_nonneg fun i => by positivity
    calc (∑' i, ‖⟪v i, x⟫_𝕜‖ ^ (2 : ℝ)) ^ (1 / (2 : ℝ))
        ≤ (‖x‖ ^ (2 : ℝ)) ^ (1 / (2 : ℝ)) := by
          apply Real.rpow_le_rpow h0 _ (by norm_num)
          simpa [Real.rpow_two] using hb
      _ = ‖x‖ := by
          rw [← Real.rpow_mul (norm_nonneg _)]
          norm_num
  have by' : (∑' i, ‖⟪v i, y⟫_𝕜‖ ^ (2 : ℝ)) ^ (1 / (2 : ℝ)) ≤ ‖y‖ := by
    have hb := hv.tsum_inner_products_le y
    have h0 : 0 ≤ ∑' i, ‖⟪v i, y⟫_𝕜‖ ^ (2 : ℝ) := tsum_nonneg fun i => by positivity
    calc (∑' i, ‖⟪v i, y⟫_𝕜‖ ^ (2 : ℝ)) ^ (1 / (2 : ℝ))
        ≤ (‖y‖ ^ (2 : ℝ)) ^ (1 / (2 : ℝ)) := by
          apply Real.rpow_le_rpow h0 _ (by norm_num)
          simpa [Real.rpow_two] using hb
      _ = ‖y‖ := by
          rw [← Real.rpow_mul (norm_nonneg _)]
          norm_num
  exact mul_le_mul bx by' (by positivity) (norm_nonneg _)

/-- Composition through a complete basis of intermediate states. -/
theorem tsum_inner_comp [CompleteSpace E] (b : HilbertBasis ι 𝕜 E) (A B : E →L[𝕜] E) (φ ψ : E) :
    ∑' i, ⟪φ, A (b i)⟫_𝕜 * ⟪b i, B ψ⟫_𝕜 = ⟪φ, A (B ψ)⟫_𝕜 := by
  simp_rw [← ContinuousLinearMap.adjoint_inner_left A]
  rw [b.tsum_inner_mul_inner]

end QuantGrav
