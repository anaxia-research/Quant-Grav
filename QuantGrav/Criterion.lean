import Mathlib
import QuantGrav.PairAmplitude

/-!
# Non-differentiability of a Gaussian pair amplitude (Theorem 7.3(3))

If `a_k ≥ 0`, `a_k ≤ C / k²` and `∑ k a_k = ∞`, then `∑ a_k sin(kθ) / θ → ∞` as `θ → 0⁺`, so
`Im A_a(θ) / θ → -∞` and the amplitude `A_a(θ) = 2 ∑ a_k e^{-ikθ}` is not differentiable at `0`.
For `a_k = σ_k⁴` with `σ_k² = 1/(2sk)` this is the logarithmic behaviour of the graviton pair
amplitude of Chandrasekaran's equation (4.34).
-/

namespace QuantGrav

open Real Filter Topology Finset

/-- Tail bound `∑' i, 1/(i + K)² ≤ 2/K` for `K ≥ 1`. -/
theorem tsum_inv_sq_shift_le (K : ℕ) (hK : 1 ≤ K) :
    ∑' i : ℕ, 1 / ((i : ℝ) + K) ^ 2 ≤ (2 : ℝ) / K := by
  refine Real.tsum_le_of_sum_range_le (fun n => by positivity) fun n => ?_
  have h1 : ∑ i ∈ range n, 1 / ((i : ℝ) + K) ^ 2 = ∑ j ∈ Ico K (K + n), ((j : ℝ) ^ 2)⁻¹ := by
    rw [Finset.sum_Ico_eq_sum_range, Nat.add_sub_cancel_left]
    refine Finset.sum_congr rfl fun i _ => ?_
    push_cast
    rw [one_div, add_comm]
  rw [h1]
  have hsub : Ico K (K + n) ⊆ Ioo (K - 1) (K + n) := by
    intro j hj
    simp only [Finset.mem_Ico, Finset.mem_Ioo] at hj ⊢
    omega
  calc ∑ j ∈ Ico K (K + n), ((j : ℝ) ^ 2)⁻¹ ≤ ∑ j ∈ Ioo (K - 1) (K + n), ((j : ℝ) ^ 2)⁻¹ :=
        Finset.sum_le_sum_of_subset_of_nonneg hsub fun j _ _ => by positivity
    _ ≤ 2 / ((K - 1 : ℕ) + 1 : ℝ) := sum_Ioo_inv_sq_le (K - 1) (K + n)
    _ = 2 / K := by
        congr 1
        rw [Nat.cast_sub hK]
        ring

/-- Lower bound on the difference quotient at every `θ > 0`, with `M = ⌊π/(2θ)⌋`. -/
theorem quotient_lower_bound (a : ℕ → ℝ) (ha : ∀ k, 0 ≤ a k) (C : ℝ)
    (hC : ∀ k, a k ≤ C / (k : ℝ) ^ 2) (hsa : Summable a) {θ : ℝ} (hθ : 0 < θ) :
    2 / π * ∑ k ∈ range (⌊π / (2 * θ)⌋₊ + 1), (k : ℝ) * a k - 4 * C / π ≤
      ∑' k, a k * Real.sin (k * θ) / θ := by
  set M := ⌊π / (2 * θ)⌋₊ with hMdef
  have hpi := Real.pi_pos
  have hx0 : 0 ≤ π / (2 * θ) := by positivity
  have hM : (M : ℝ) * θ ≤ π / 2 := by
    have := Nat.floor_le hx0
    rw [← hMdef] at this
    calc (M : ℝ) * θ ≤ π / (2 * θ) * θ := mul_le_mul_of_nonneg_right this hθ.le
      _ = π / 2 := by field_simp
  have hM1 : π / (2 * θ) < (M : ℝ) + 1 := by
    have := Nat.lt_floor_add_one (π / (2 * θ))
    rwa [← hMdef] at this
  have hC0 : 0 ≤ C := by
    have h := hC 1
    simp only [Nat.cast_one, one_pow, div_one] at h
    linarith [ha 1]
  have hg : Summable fun k => a k * Real.sin (k * θ) / θ := by
    refine Summable.of_norm_bounded (hsa.div_const θ) fun k => ?_
    rw [Real.norm_eq_abs, abs_div, abs_mul, abs_of_nonneg (ha k), abs_of_pos hθ]
    have := Real.abs_sin_le_one (k * θ)
    have := ha k
    gcongr
    nlinarith
  rw [← hg.sum_add_tsum_nat_add (M + 1)]
  have head := jordan_partial a ha hθ M hM
  have tail : -(4 * C / π) ≤ ∑' i, a (i + (M + 1)) * Real.sin ((i + (M + 1) : ℕ) * θ) / θ := by
    have hs1 : Summable fun i : ℕ => 1 / ((i : ℝ) + (M + 1 : ℕ)) ^ 2 := by
      have := (summable_nat_add_iff (M + 1)).mpr (Real.summable_one_div_nat_pow.mpr one_lt_two)
      simpa using this
    have hlow : ∀ i : ℕ, -(C / θ) * (1 / ((i : ℝ) + (M + 1 : ℕ)) ^ 2) ≤
        a (i + (M + 1)) * Real.sin ((i + (M + 1) : ℕ) * θ) / θ := by
      intro i
      have hai := ha (i + (M + 1))
      have hCi := hC (i + (M + 1))
      have hs := Real.neg_one_le_sin (((i + (M + 1) : ℕ) : ℝ) * θ)
      have e : (((i + (M + 1) : ℕ) : ℝ)) ^ 2 = ((i : ℝ) + (M + 1 : ℕ)) ^ 2 := by push_cast; ring
      rw [e] at hCi
      have hpos : 0 < ((i : ℝ) + (M + 1 : ℕ)) ^ 2 := by positivity
      rw [le_div_iff₀ hθ]
      have h1 : -a (i + (M + 1)) ≤ a (i + (M + 1)) * Real.sin ((i + (M + 1) : ℕ) * θ) := by
        nlinarith
      have h2 : a (i + (M + 1)) ≤ C * (1 / ((i : ℝ) + (M + 1 : ℕ)) ^ 2) := by
        rw [mul_one_div]; exact hCi
      have h3 : -(C / θ) * (1 / ((i : ℝ) + (M + 1 : ℕ)) ^ 2) * θ
          = -(C * (1 / ((i : ℝ) + (M + 1 : ℕ)) ^ 2)) := by field_simp
      rw [h3]
      linarith
    have hsum := Summable.tsum_le_tsum hlow (hs1.mul_left _) ((summable_nat_add_iff (M + 1)).mpr hg)
    rw [tsum_mul_left] at hsum
    have hb := tsum_inv_sq_shift_le (M + 1) (by omega)
    have hb' : -(C / θ) * (2 / ((M + 1 : ℕ) : ℝ)) ≤ -(C / θ) * ∑' i : ℕ, 1 / ((i : ℝ) + (M + 1 : ℕ)) ^ 2 := by
      have : 0 ≤ C / θ := div_nonneg hC0 hθ.le
      nlinarith
    have hfin : -(4 * C / π) ≤ -(C / θ) * (2 / ((M + 1 : ℕ) : ℝ)) := by
      have hMpos : (0 : ℝ) < ((M + 1 : ℕ) : ℝ) := by positivity
      have key : 2 / ((M + 1 : ℕ) : ℝ) ≤ 4 * θ / π := by
        rw [div_le_div_iff₀ hMpos hpi]
        push_cast
        have := hM1
        rw [div_lt_iff₀ (by positivity)] at this
        nlinarith
      have : 0 ≤ C / θ := div_nonneg hC0 hθ.le
      have h4 : C / θ * (4 * θ / π) = 4 * C / π := by field_simp
      nlinarith
    linarith
  linarith

/-- Theorem 7.3(3): the difference quotient diverges as `θ → 0⁺`. -/
theorem quotient_tendsto_atTop (a : ℕ → ℝ) (ha : ∀ k, 0 ≤ a k) (C : ℝ)
    (hC : ∀ k, a k ≤ C / (k : ℝ) ^ 2) (hdiv : ¬ Summable fun k : ℕ => (k : ℝ) * a k) :
    Tendsto (fun θ => ∑' k, a k * Real.sin (k * θ) / θ) (𝓝[>] 0) atTop := by
  have hpi := Real.pi_pos
  have hsa : Summable a := by
    refine Summable.of_nonneg_of_le ha (fun k => ?_)
      ((Real.summable_one_div_nat_pow.mpr one_lt_two).mul_left C)
    rw [mul_one_div]; exact hC k
  have hS : Tendsto (fun n : ℕ => ∑ k ∈ range n, (k : ℝ) * a k) atTop atTop :=
    (not_summable_iff_tendsto_nat_atTop_of_nonneg fun k => mul_nonneg (Nat.cast_nonneg k) (ha k)).mp hdiv
  have hfl : Tendsto (fun θ : ℝ => ⌊π / (2 * θ)⌋₊ + 1) (𝓝[>] 0) atTop := by
    have h1 : Tendsto (fun θ : ℝ => π / 2 * θ⁻¹) (𝓝[>] 0) atTop :=
      Tendsto.const_mul_atTop (by positivity) tendsto_inv_nhdsGT_zero
    have h2 : Tendsto (fun θ : ℝ => π / (2 * θ)) (𝓝[>] 0) atTop := by
      refine h1.congr fun θ => ?_
      ring
    exact (tendsto_add_atTop_nat 1).comp (tendsto_nat_floor_atTop.comp h2)
  have hlow : Tendsto (fun θ : ℝ => 2 / π * ∑ k ∈ range (⌊π / (2 * θ)⌋₊ + 1), (k : ℝ) * a k
      - 4 * C / π) (𝓝[>] 0) atTop :=
    tendsto_atTop_add_const_right _ _ (Tendsto.const_mul_atTop (by positivity) (hS.comp hfl))
  refine tendsto_atTop_mono' _ ?_ hlow
  filter_upwards [self_mem_nhdsWithin] with θ hθ
  exact quotient_lower_bound a ha C hC hsa hθ

end QuantGrav
