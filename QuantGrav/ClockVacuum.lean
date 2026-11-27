import Mathlib

/-!
# The clock vacuum and angular degeneracy (Section 9 of the paper)

The clock form `𝔠` of Section 8, on polarized radiation before the cut, is represented by
`σ(X, Y) = 𝔠(X, A Y)` with a compact, injective, skew-adjoint operator `A = 1 ⊗ A₁` (Lemma 9.1).
On an eigenspace `E_j` of `|A₁|` with eigenvalue `s_j = 1/ν_j` one has `A₁² = -s_j²`, the clock
complex structure is `J₁ = -s_j⁻¹ A₁` and the clock flow is `cos(2ν_j t) + sin(2ν_j t) J₁`.
This file formalizes the algebraic steps:

* `polar_on_eigenspace`: `J₁² = -1` and `A₁ J₁ = s_j` on `E_j` (Lemma 9.1, Definition 9.2);
* `rotation_mul`: the clock flow is a one parameter group (Definition 9.2);
* `normalOrdered_gap`: normal ordered oscillator energies `∑ 2 ν_k n_k` with `ν_k ≥ c > 0` are at
  least `2c` unless `n = 0` (Theorem 9.3(2));
* `coherent_number_sum`: the series behind `⟨Ω_X, dΓ(h) Ω_X⟩ = ⟨z, h z⟩` for coherent vectors
  (Theorem 9.3(4));
* `not_summable_copies`, `exists_copies_gt`: infinitely many copies of a nonzero Hilbert--Schmidt
  norm have infinite sum (the angular step of Theorem 9.4);
* `complexStructure_eq_of_commute`: two commuting complex structures that are positive for the same
  bilinear form coincide (the last step of Theorem 9.4);
* `le_card_antidiagonalTuple`: `m + 1` quanta can be distributed over `n` oscillators in at least
  `n` ways, so the level `m + 1` of `n` angular copies has multiplicity at least `n`
  (Theorem 9.5).
-/

namespace QuantGrav

open Finset

/-- On an eigenspace of `|A₁|` with eigenvalue `s ≠ 0`, where `A₁² = -s²`, the operator
`J₁ = -s⁻¹ A₁` is a complex structure and `A₁ J₁ = s` (Lemma 9.1, Definition 9.2). -/
theorem polar_on_eigenspace {R : Type*} [Ring R] [Algebra ℝ R] (A : R) {s : ℝ} (hs : s ≠ 0)
    (hA : A * A = -(s ^ 2) • (1 : R)) :
    ((-s⁻¹) • A) * ((-s⁻¹) • A) = -1 ∧ A * ((-s⁻¹) • A) = s • (1 : R) := by
  constructor
  · rw [smul_mul_smul_comm, hA, smul_smul]
    have : (-s⁻¹ * -s⁻¹) * -(s ^ 2) = -1 := by field_simp
    rw [this, neg_smul, one_smul]
  · rw [mul_smul_comm, hA, smul_smul]
    have : -s⁻¹ * -(s ^ 2) = s := by field_simp
    rw [this]

/-- The clock flow `cos(2νt) + sin(2νt) J` on an eigenspace is a one parameter group: rotations
by angles `a` and `b` compose to the rotation by `a + b` (Definition 9.2). -/
theorem rotation_mul {R : Type*} [Ring R] [Algebra ℝ R] (J : R) (hJ : J * J = -1) (a b : ℝ) :
    (Real.cos a • (1 : R) + Real.sin a • J) * (Real.cos b • (1 : R) + Real.sin b • J)
      = Real.cos (a + b) • (1 : R) + Real.sin (a + b) • J := by
  simp only [add_mul, mul_add, smul_mul_smul_comm, one_mul, mul_one, hJ, Real.cos_add,
    Real.sin_add]
  rw [smul_neg, sub_smul, add_smul]
  abel_nf

/-- Normal ordered oscillator energies `∑ 2 ν_k n_k` with `ν_k ≥ c > 0` vanish only for `n = 0` and
are otherwise at least `2c`: the clock vacuum is the unique ground state and the gap is `2ħν_*`
(Theorem 9.3(2)). -/
theorem normalOrdered_gap {N : ℕ} (ν : Fin N → ℝ) {c : ℝ} (hc : 0 < c) (hν : ∀ k, c ≤ ν k)
    (n : Fin N → ℕ) (hn : n ≠ 0) : 2 * c ≤ ∑ k, 2 * ν k * n k := by
  obtain ⟨k₀, hk₀⟩ : ∃ k, n k ≠ 0 := by
    by_contra h
    push Not at h
    exact hn (funext h)
  have h1 : (1 : ℝ) ≤ n k₀ := by exact_mod_cast Nat.one_le_iff_ne_zero.mpr hk₀
  have hterm : 2 * c ≤ 2 * ν k₀ * n k₀ := by nlinarith [hν k₀]
  have hnonneg : ∀ k ∈ (univ : Finset (Fin N)), 0 ≤ 2 * ν k * n k := fun k _ =>
    mul_nonneg (mul_nonneg (by norm_num) (le_trans hc.le (hν k))) (Nat.cast_nonneg _)
  exact hterm.trans (single_le_sum hnonneg (mem_univ k₀))

theorem normalOrdered_zero {N : ℕ} (ν : Fin N → ℝ) : ∑ k, 2 * ν k * ((0 : Fin N → ℕ) k) = 0 := by
  simp

/-- The coherent vector `e^{-r/2} ∑ z^{⊗n}/√n!` with `r = ‖z‖²` and `q = ⟨z, h z⟩` gives
`⟨dΓ(h)⟩ = ∑_{n ≥ 1} e^{-r} n q r^{n-1}/n! = q` (Theorem 9.3(4)); here the sum is written over
`m = n - 1`. -/
theorem coherent_number_sum (r q : ℝ) :
    HasSum (fun m : ℕ => Real.exp (-r) * ((m + 1 : ℝ) * q * r ^ m / (m + 1).factorial)) q := by
  have hexp : HasSum (fun m : ℕ => r ^ m / (m.factorial : ℝ)) (Real.exp r) := by
    have := NormedSpace.expSeries_div_hasSum_exp (𝔸 := ℝ) r
    rw [← Real.exp_eq_exp_ℝ] at this
    exact this
  have h2 := hexp.mul_left (Real.exp (-r) * q)
  have hq : Real.exp (-r) * q * Real.exp r = q := by
    rw [mul_comm (Real.exp (-r)) q, mul_assoc, ← Real.exp_add, neg_add_cancel, Real.exp_zero,
      mul_one]
  rw [hq] at h2
  have hf : (fun m : ℕ => Real.exp (-r) * ((m + 1 : ℝ) * q * r ^ m / (m + 1).factorial))
      = fun m : ℕ => Real.exp (-r) * q * (r ^ m / (m.factorial : ℝ)) := by
    funext m
    rw [Nat.factorial_succ]
    push_cast
    have hm : (m.factorial : ℝ) ≠ 0 := by exact_mod_cast Nat.factorial_ne_zero m
    have hm1 : (m : ℝ) + 1 ≠ 0 := by positivity
    field_simp
  rw [hf]
  exact h2

/-- Infinitely many copies of a nonzero Hilbert--Schmidt norm have infinite sum (Theorem 9.4: an
angularly local Bogoliubov map has Hilbert--Schmidt antilinear part only if that part vanishes). -/
theorem not_summable_copies {b : ℝ} (hb : 0 < b) : ¬ Summable (fun _ : ℕ => b) := by
  intro h
  have := tendsto_nhds_unique h.tendsto_atTop_zero tendsto_const_nhds
  linarith

theorem exists_copies_gt {b : ℝ} (hb : 0 < b) (M : ℝ) : ∃ n : ℕ, M < ∑ _k ∈ range n, b := by
  obtain ⟨n, hn⟩ := exists_nat_gt (M / b)
  refine ⟨n, ?_⟩
  rw [sum_const, card_range, nsmul_eq_mul]
  rwa [div_lt_iff₀ hb] at hn

/-- Two commuting complex structures that are both positive for the same bilinear form coincide
(the last step of Theorem 9.4). -/
theorem complexStructure_eq_of_commute {V : Type*} [AddCommGroup V] [Module ℝ V]
    (ω : V →ₗ[ℝ] V →ₗ[ℝ] ℝ) (J J' : V →ₗ[ℝ] V)
    (hJ : ∀ x, J (J x) = -x) (hJ' : ∀ x, J' (J' x) = -x)
    (hcomm : ∀ x, J (J' x) = J' (J x))
    (hpos : ∀ x, x ≠ 0 → 0 < ω x (J x)) (hpos' : ∀ x, x ≠ 0 → 0 < ω x (J' x)) :
    J = J' := by
  ext x
  by_contra h
  have hy0 : J' x - J x ≠ 0 := sub_ne_zero.mpr (Ne.symm h)
  have key : J' (J' x - J x) = -(J (J' x - J x)) := by
    rw [map_sub, map_sub, hJ', hJ, hcomm]
    abel
  have h1 := hpos _ hy0
  have h2 := hpos' _ hy0
  rw [key, LinearMap.map_neg] at h2
  linarith

/-- `m + 1` quanta can be distributed over `n` oscillators in at least `n` ways (put all of them
into one oscillator). In Theorem 9.5 this is the multiplicity of the level `m + 1` of `n` angular
copies of an eigenmode of the clock flow. -/
theorem le_card_antidiagonalTuple (n m : ℕ) :
    n ≤ (Finset.Nat.antidiagonalTuple n (m + 1)).card := by
  classical
  have h : (univ : Finset (Fin n)).card ≤ (Finset.Nat.antidiagonalTuple n (m + 1)).card := by
    refine Finset.card_le_card_of_injOn (fun i => Pi.single i (m + 1)) ?_ ?_
    · intro i _
      simp [Finset.Nat.mem_antidiagonalTuple]
    · intro i _ j _ hij
      have := congr_fun hij i
      by_contra hne
      simp [Ne.symm hne] at this
  simpa using h

end QuantGrav
