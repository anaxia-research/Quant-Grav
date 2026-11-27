import Mathlib

/-!
# Zero-point bound for sums of squares of canonical pairs

Algebraic core of Lemma 6.8 of the paper. In any complex `*`-algebra, if `R₁ R₂` are
self-adjoint and `R₁ R₂ - R₂ R₁ = i c` (with `c = ħ μ` real), then
`R₁² + R₂² = c + B⋆ B` with `B = R₁ + i R₂`. In a C⋆-algebra this gives `R₁² + R₂² ≥ c`, and
summing over commuting pairs gives the lower bound `∑ ħ μⱼ` used in Theorem 6.9.
-/

namespace QuantGrav

open Complex

section ComplexAlgebra

variable {A : Type*} [Ring A] [Algebra ℂ A]

/-- The product `(R₁ - i R₂)(R₁ + i R₂)` equals `R₁² + R₂² + i [R₁, R₂]` in any complex algebra. -/
theorem sub_I_mul_add_I (R₁ R₂ : A) :
    (R₁ - I • R₂) * (R₁ + I • R₂) = R₁ * R₁ + R₂ * R₂ + I • (R₁ * R₂ - R₂ * R₁) := by
  simp only [sub_mul, mul_add, smul_mul_assoc, mul_smul_comm, smul_smul, smul_sub, I_mul_I,
    neg_one_smul]
  abel

end ComplexAlgebra

section StarAlgebra

variable {A : Type*} [Ring A] [StarRing A] [Algebra ℂ A] [StarModule ℂ A]

/-- The adjoint of `R₁ + i R₂` for self-adjoint `R₁, R₂` is `R₁ - i R₂`. -/
theorem star_add_I_smul (R₁ R₂ : A) (h₁ : star R₁ = R₁) (h₂ : star R₂ = R₂) :
    star (R₁ + I • R₂) = R₁ - I • R₂ := by
  rw [star_add, star_smul, h₁, h₂, Complex.star_def, Complex.conj_I, neg_smul, sub_eq_add_neg]

/-- Sum of squares of a canonical pair: `R₁² + R₂² = c + (R₁ + i R₂)⋆ (R₁ + i R₂)` when
`[R₁, R₂] = i c`. -/
theorem sum_sq_eq_const_add_star_mul_self (R₁ R₂ : A) (h₁ : star R₁ = R₁) (h₂ : star R₂ = R₂)
    (c : ℝ) (hc : R₁ * R₂ - R₂ * R₁ = (I * (c : ℂ)) • (1 : A)) :
    R₁ * R₁ + R₂ * R₂ = ((c : ℂ)) • (1 : A) + star (R₁ + I • R₂) * (R₁ + I • R₂) := by
  rw [star_add_I_smul R₁ R₂ h₁ h₂, sub_I_mul_add_I, hc, smul_smul, ← mul_assoc, I_mul_I]
  simp only [neg_one_mul, neg_smul]
  abel

end StarAlgebra

section CStar

variable {A : Type*} [CStarAlgebra A] [PartialOrder A] [StarOrderedRing A]

/-- Zero-point bound for one canonical pair in a C⋆-algebra: `R₁² + R₂² ≥ c` if
`[R₁, R₂] = i c`. -/
theorem zeroPoint_pair (R₁ R₂ : A) (h₁ : star R₁ = R₁) (h₂ : star R₂ = R₂) (c : ℝ)
    (hc : R₁ * R₂ - R₂ * R₁ = (I * (c : ℂ)) • (1 : A)) :
    ((c : ℂ)) • (1 : A) ≤ R₁ * R₁ + R₂ * R₂ := by
  rw [sum_sq_eq_const_add_star_mul_self R₁ R₂ h₁ h₂ c hc]
  exact le_add_of_nonneg_right (star_mul_self_nonneg _)

/-- Zero-point bound for finitely many canonical pairs: the sum of the squares of all pairs is
bounded below by the sum of the constants `cⱼ = ħ μⱼ`. -/
theorem zeroPoint_sum {ι : Type*} (s : Finset ι) (R₁ R₂ : ι → A) (c : ι → ℝ)
    (h₁ : ∀ j, star (R₁ j) = R₁ j) (h₂ : ∀ j, star (R₂ j) = R₂ j)
    (hc : ∀ j, R₁ j * R₂ j - R₂ j * R₁ j = (I * (c j : ℂ)) • (1 : A)) :
    ((∑ j ∈ s, c j : ℝ) : ℂ) • (1 : A) ≤ ∑ j ∈ s, (R₁ j * R₁ j + R₂ j * R₂ j) := by
  rw [Complex.ofReal_sum, Finset.sum_smul]
  exact Finset.sum_le_sum fun j _ => zeroPoint_pair (R₁ j) (R₂ j) (h₁ j) (h₂ j) (c j) (hc j)

/-- A nonnegative real multiple of the unit is positive. -/
theorem real_smul_one_nonneg {r : ℝ} (hr : 0 ≤ r) : (0 : A) ≤ ((r : ℂ)) • (1 : A) := by
  have h : ((r : ℂ)) • (1 : A) =
      star (((Real.sqrt r : ℝ) : ℂ) • (1 : A)) * (((Real.sqrt r : ℝ) : ℂ) • (1 : A)) := by
    rw [star_smul, star_one, Complex.star_def, Complex.conj_ofReal, smul_mul_smul, one_mul,
      ← Complex.ofReal_mul, Real.mul_self_sqrt hr]
  rw [h]
  exact star_mul_self_nonneg _

/-- If `n` pairs each have constant at least `c₀`, the sum of squares is at least `n c₀`
(the linear growth of Theorem 6.9). -/
theorem zeroPoint_card {ι : Type*} (s : Finset ι) (R₁ R₂ : ι → A) (c : ι → ℝ) (c₀ : ℝ)
    (h₁ : ∀ j, star (R₁ j) = R₁ j) (h₂ : ∀ j, star (R₂ j) = R₂ j)
    (hc : ∀ j, R₁ j * R₂ j - R₂ j * R₁ j = (I * (c j : ℂ)) • (1 : A))
    (hc₀ : ∀ j, c₀ ≤ c j) :
    ((s.card * c₀ : ℝ) : ℂ) • (1 : A) ≤ ∑ j ∈ s, (R₁ j * R₁ j + R₂ j * R₂ j) := by
  refine le_trans ?_ (zeroPoint_sum s R₁ R₂ c h₁ h₂ hc)
  have hsum : (s.card : ℝ) * c₀ ≤ ∑ j ∈ s, c j := by
    have := Finset.card_nsmul_le_sum s c c₀ (fun j _ => hc₀ j)
    simpa [nsmul_eq_mul] using this
  have h0 : (0 : A) ≤ (((∑ j ∈ s, c j) - s.card * c₀ : ℝ) : ℂ) • (1 : A) := by
    have hnn : 0 ≤ (∑ j ∈ s, c j) - s.card * c₀ := sub_nonneg.mpr hsum
    exact real_smul_one_nonneg hnn
  have : ((∑ j ∈ s, c j : ℝ) : ℂ) • (1 : A) = ((s.card * c₀ : ℝ) : ℂ) • (1 : A)
      + (((∑ j ∈ s, c j) - s.card * c₀ : ℝ) : ℂ) • (1 : A) := by
    rw [← add_smul, ← Complex.ofReal_add, add_sub_cancel]
  rw [this]
  exact le_add_of_nonneg_right h0

/-- Zero-point bound for a general positive quadratic form in one canonical pair (Lemma 6.8):
writing the form as `S₁² + S₂²` with `S₁ = α R₁ + β R₂`, `S₂ = γ R₂`, one gets
`α² R₁² + αβ (R₁R₂ + R₂R₁) + (β² + γ²) R₂² ≥ αγ c₀` when `[R₁, R₂] = i c₀`. For the form with
matrix `[[a, b], [b, c]]`, `α = √a`, `β = b/√a`, `γ = √((ac - b²)/a)` and `αγ = √(ac - b²)`. -/
theorem zeroPoint_quadratic (R₁ R₂ : A) (h₁ : star R₁ = R₁) (h₂ : star R₂ = R₂) (c₀ : ℝ)
    (hc : R₁ * R₂ - R₂ * R₁ = (I * (c₀ : ℂ)) • (1 : A)) (α β γ : ℝ) :
    ((α * γ * c₀ : ℝ) : ℂ) • (1 : A) ≤
      ((α ^ 2 : ℝ) : ℂ) • (R₁ * R₁) + ((α * β : ℝ) : ℂ) • (R₁ * R₂ + R₂ * R₁)
        + ((β ^ 2 + γ ^ 2 : ℝ) : ℂ) • (R₂ * R₂) := by
  set S₁ : A := ((α : ℝ) : ℂ) • R₁ + ((β : ℝ) : ℂ) • R₂ with hS₁
  set S₂ : A := ((γ : ℝ) : ℂ) • R₂ with hS₂
  have k₁ : star S₁ = S₁ := by
    rw [hS₁, star_add, star_smul, star_smul, h₁, h₂, Complex.star_def, Complex.conj_ofReal,
      Complex.conj_ofReal]
  have k₂ : star S₂ = S₂ := by
    rw [hS₂, star_smul, h₂, Complex.star_def, Complex.conj_ofReal]
  have kc : S₁ * S₂ - S₂ * S₁ = (I * ((α * γ * c₀ : ℝ) : ℂ)) • (1 : A) := by
    have e : S₁ * S₂ - S₂ * S₁ = (((α : ℝ) : ℂ) * ((γ : ℝ) : ℂ)) • (R₁ * R₂ - R₂ * R₁) := by
      simp only [hS₁, hS₂, add_mul, mul_add, smul_mul_assoc, mul_smul_comm, smul_smul, smul_sub]
      module
    rw [e, hc, smul_smul]
    congr 1
    push_cast
    ring
  have key := zeroPoint_pair S₁ S₂ k₁ k₂ (α * γ * c₀) kc
  have e2 : S₁ * S₁ + S₂ * S₂ = ((α ^ 2 : ℝ) : ℂ) • (R₁ * R₁) + ((α * β : ℝ) : ℂ) • (R₁ * R₂ + R₂ * R₁)
      + ((β ^ 2 + γ ^ 2 : ℝ) : ℂ) • (R₂ * R₂) := by
    simp only [hS₁, hS₂, add_mul, mul_add, smul_mul_assoc, mul_smul_comm, smul_smul, smul_add]
    push_cast
    module
  rw [← e2]
  exact key

end CStar

end QuantGrav
