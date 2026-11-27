import Mathlib

/-!
# The graviton pair amplitude

Formal part of Theorem 7.2 of the paper. The amplitude of Chandrasekaran's equation (4.33) is
`A(s) = ∑_{k ≥ 1} e^{-2ik/s} / (2 s² k²)`. We prove absolute convergence, the bound
`‖A(s)‖ ≤ π² / (12 s²)`, the exact real part `π²/(12 s²) - π/(2 s³) + 1/(2 s⁴)` for `s ≥ 1/π`
(from the Fourier series of the Bernoulli polynomial `B₂`), and the divergence of the term by term
expansion in `t = 1/s` (harmonic series, with the lower bound `log (N+1)`).
-/

namespace QuantGrav

open Real

/-- The `k`-th term of the pair amplitude. The `k = 0` term is zero (Lean's `1/0 = 0`). -/
noncomputable def pairTerm (s : ℝ) (k : ℕ) : ℂ :=
  ((1 / (2 * s ^ 2 * (k : ℝ) ^ 2) : ℝ) : ℂ) * Complex.exp (((-(2 * k / s) : ℝ) : ℂ) * Complex.I)

/-- The pair amplitude `A(s) = Li₂(e^{-2i/s}) / (2 s²)`. -/
noncomputable def pairAmp (s : ℝ) : ℂ := ∑' k : ℕ, pairTerm s k

theorem one_div_split (s : ℝ) (k : ℕ) :
    1 / (2 * s ^ 2 * (k : ℝ) ^ 2) = 1 / (2 * s ^ 2) * (1 / (k : ℝ) ^ 2) :=
  (one_div_mul_one_div _ _).symm

theorem norm_pairTerm (s : ℝ) (k : ℕ) : ‖pairTerm s k‖ = 1 / (2 * s ^ 2 * (k : ℝ) ^ 2) := by
  unfold pairTerm
  rw [norm_mul, Complex.norm_exp_ofReal_mul_I, mul_one, Complex.norm_real, Real.norm_of_nonneg]
  positivity

/-- Absolute convergence of the pair amplitude. -/
theorem summable_norm_pairTerm (s : ℝ) : Summable fun k => ‖pairTerm s k‖ := by
  simp_rw [norm_pairTerm, one_div_split]
  exact (Real.summable_one_div_nat_pow.mpr one_lt_two).mul_left _

theorem summable_pairTerm (s : ℝ) : Summable (pairTerm s) :=
  (summable_norm_pairTerm s).of_norm

/-- The bound `‖A(s)‖ ≤ π² / (12 s²)`. -/
theorem norm_pairAmp_le (s : ℝ) : ‖pairAmp s‖ ≤ π ^ 2 / (12 * s ^ 2) := by
  have h1 : HasSum (fun k => ‖pairTerm s k‖) (1 / (2 * s ^ 2) * (π ^ 2 / 6)) := by
    simp_rw [norm_pairTerm, one_div_split]
    exact hasSum_zeta_two.mul_left _
  calc ‖pairAmp s‖ ≤ ∑' k, ‖pairTerm s k‖ := norm_tsum_le_tsum_norm (summable_norm_pairTerm s)
    _ = 1 / (2 * s ^ 2) * (π ^ 2 / 6) := h1.tsum_eq
    _ = π ^ 2 / (12 * s ^ 2) := by
      rcases eq_or_ne s 0 with rfl | hs
      · simp
      · field_simp; ring

/-- Fourier series of `B₂` evaluated at `x = 1/(π s)`. -/
theorem hasSum_cos_div_sq {s : ℝ} (hs : 1 / π ≤ s) :
    HasSum (fun k : ℕ => 1 / (k : ℝ) ^ 2 * Real.cos (2 * k / s))
      (π ^ 2 / 6 - π / s + 1 / s ^ 2) := by
  have hpi : 0 < π := Real.pi_pos
  have hspos : 0 < s := lt_of_lt_of_le (by positivity) hs
  have hps : 1 ≤ π * s := by
    have := mul_le_mul_of_nonneg_left hs hpi.le
    rwa [mul_one_div_cancel hpi.ne'] at this
  have hx : 1 / (π * s) ∈ Set.Icc (0 : ℝ) 1 :=
    ⟨by positivity, by rw [div_le_one (by positivity)]; exact hps⟩
  have h := hasSum_one_div_nat_pow_mul_cos (k := 1) one_ne_zero hx
  convert h using 1
  · funext n
    congr 2
    field_simp
  · have hb : (Polynomial.map (algebraMap ℚ ℝ) (Polynomial.bernoulli (2 * 1))).eval (1 / (π * s))
        = bernoulliFun 2 (1 / (π * s)) := rfl
    rw [hb, bernoulliFun_two]
    field_simp
    ring

theorem re_pairTerm (s : ℝ) (k : ℕ) :
    (pairTerm s k).re = 1 / (2 * s ^ 2) * (1 / (k : ℝ) ^ 2 * Real.cos (2 * k / s)) := by
  unfold pairTerm
  rw [Complex.re_ofReal_mul, Complex.exp_ofReal_mul_I_re, Real.cos_neg, one_div_split]
  ring

/-- Exact real part of the pair amplitude for `s ≥ 1/π` (Theorem 7.2(2)). -/
theorem re_pairAmp {s : ℝ} (hs : 1 / π ≤ s) :
    (pairAmp s).re = π ^ 2 / (12 * s ^ 2) - π / (2 * s ^ 3) + 1 / (2 * s ^ 4) := by
  have hspos : 0 < s := lt_of_lt_of_le (by positivity [Real.pi_pos]) hs
  have h1 : HasSum (fun k => (pairTerm s k).re) (pairAmp s).re :=
    ((Complex.hasSum_iff _ _).mp (summable_pairTerm s).hasSum).1
  have h2 : HasSum (fun k => (pairTerm s k).re)
      (1 / (2 * s ^ 2) * (π ^ 2 / 6 - π / s + 1 / s ^ 2)) := by
    simp_rw [re_pairTerm]
    exact (hasSum_cos_div_sq hs).mul_left _
  rw [h1.unique h2]
  field_simp
  ring

/-- The coefficient of `t³` in the term by term expansion is `-i ∑ 1/k`; its partial sums. -/
theorem tcubed_partial (N : ℕ) :
    ∑ k ∈ Finset.Icc 1 N, (1 / 2 : ℂ) * (-2 * Complex.I * k) / (k : ℂ) ^ 2
      = -Complex.I * ∑ k ∈ Finset.Icc 1 N, (1 : ℂ) / k := by
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun k hk => ?_
  have hk0 : (k : ℂ) ≠ 0 := by
    have : 1 ≤ k := (Finset.mem_Icc.mp hk).1
    exact_mod_cast (show k ≠ 0 by omega)
  field_simp

/-- The series `∑ 1/k` diverges. -/
theorem not_summable_tcubed : ¬ Summable fun k : ℕ => (1 : ℝ) / k :=
  Real.not_summable_one_div_natCast

/-- Logarithmic growth of the partial sums: `log (N+1) ≤ ∑_{k=1}^{N} 1/k`. -/
theorem log_le_partial (N : ℕ) : Real.log (N + 1) ≤ ∑ k ∈ Finset.Icc 1 N, (1 : ℝ) / k := by
  have h := log_add_one_le_harmonic N
  rw [harmonic_eq_sum_Icc] at h
  push_cast at h
  simpa [one_div] using h

/-- A Gaussian pair amplitude with summable `σ_k⁴` converges absolutely (Theorem 7.3(1)). -/
theorem summable_gaussian_pair (a : ℕ → ℝ) (ha : Summable a) (θ : ℝ) :
    Summable fun k : ℕ => ((a k : ℝ) : ℂ) * Complex.exp (((-(k * θ)) : ℝ) * Complex.I) := by
  refine Summable.of_norm ?_
  simp_rw [norm_mul, Complex.norm_exp_ofReal_mul_I, mul_one, Complex.norm_real]
  exact ha.norm

/-- Jordan's inequality on the partial sums of Theorem 7.3(3): for `M θ ≤ π/2` and `a_k ≥ 0`,
`∑_{k ≤ M} a_k sin(kθ)/θ ≥ (2/π) ∑_{k ≤ M} k a_k`. -/
theorem jordan_partial (a : ℕ → ℝ) (ha : ∀ k, 0 ≤ a k) {θ : ℝ} (hθ : 0 < θ) (M : ℕ)
    (hM : (M : ℝ) * θ ≤ π / 2) :
    2 / π * ∑ k ∈ Finset.range (M + 1), (k : ℝ) * a k ≤
      ∑ k ∈ Finset.range (M + 1), a k * Real.sin (k * θ) / θ := by
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum fun k hk => ?_
  have hkM : (k : ℝ) ≤ M := by
    have := Finset.mem_range.mp hk
    exact_mod_cast Nat.lt_succ_iff.mp this
  have h0 : 0 ≤ (k : ℝ) * θ := by positivity
  have h1 : (k : ℝ) * θ ≤ π / 2 := le_trans (mul_le_mul_of_nonneg_right hkM hθ.le) hM
  have hj := Real.mul_le_sin h0 h1
  rw [le_div_iff₀ hθ]
  have := mul_le_mul_of_nonneg_left hj (ha k)
  nlinarith [ha k]

end QuantGrav
