import Mathlib

/-!
# Finite counts at finite resolution (Proposition 6.13)

At finite resolution the clock is a sum of `N` harmonic oscillators with symplectic eigenvalues
`ν_k > 0` and eigenvalues `ħ ∑ ν_k (2 n_k + 1)`. The set of occupation numbers below a bound is
finite, and it is empty when the zero point value `ħ ∑ ν_k` exceeds the bound. We state this with
`ħ` absorbed into `ν`.
-/

namespace QuantGrav

/-- The number of oscillator states with energy at most `Λ` is finite. -/
theorem oscillator_count_finite {N : ℕ} (ν : Fin N → ℝ) (hν : ∀ k, 0 < ν k) (Λ : ℝ) :
    {n : Fin N → ℕ | ∑ k, ν k * (2 * (n k : ℝ) + 1) ≤ Λ}.Finite := by
  refine (Set.Finite.pi (t := fun k => Set.Iic (⌈Λ / (2 * ν k)⌉₊))
    (fun k => Set.finite_Iic _)).subset ?_
  intro n hn
  simp only [Set.mem_ofPred_eq] at hn
  simp only [Set.mem_pi, Set.mem_univ, Set.mem_Iic, true_implies]
  intro k
  have hterm : ν k * (2 * (n k : ℝ) + 1) ≤ Λ := by
    refine le_trans ?_ hn
    exact Finset.single_le_sum (f := fun j => ν j * (2 * (n j : ℝ) + 1))
      (fun j _ => by have := hν j; positivity) (Finset.mem_univ k)
  have hk : (n k : ℝ) ≤ Λ / (2 * ν k) := by
    rw [le_div_iff₀ (by have := hν k; positivity)]
    nlinarith [hν k]
  exact_mod_cast hk.trans (Nat.le_ceil _)

/-- If the zero point value `∑ ν_k` exceeds `Λ`, no state has energy at most `Λ`. -/
theorem oscillator_count_empty {N : ℕ} (ν : Fin N → ℝ) (hν : ∀ k, 0 < ν k) (Λ : ℝ)
    (h : Λ < ∑ k, ν k) :
    {n : Fin N → ℕ | ∑ k, ν k * (2 * (n k : ℝ) + 1) ≤ Λ} = ∅ := by
  ext n
  simp only [Set.mem_ofPred_eq, Set.mem_empty_iff_false, iff_false, not_le]
  refine lt_of_lt_of_le h (Finset.sum_le_sum fun k _ => ?_)
  have := hν k
  have hn : (0 : ℝ) ≤ n k := Nat.cast_nonneg _
  nlinarith

end QuantGrav
