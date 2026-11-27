import Mathlib

/-!
# Classical clock inequalities (discrete form of Lemma 3.1)

Shear can only delay the gravitational clock, and the angular average of the clock is bounded
below by `(1 - ε) √(A / 4π)`. We state the discrete versions: generators `i` with solid-angle
weights `w i > 0` and corner radii `ρ i > 0`, radial cells with widths `Δ m ≥ 0`.
-/

namespace QuantGrav

open Real

/-- Shear delays the clock: `∑ Δ ≤ ∑ Δ e^{Ξ}` when `Ξ ≥ 0`. -/
theorem shear_delay {ι : Type*} (s : Finset ι) (Δ Ξ : ι → ℝ) (hΔ : ∀ m, 0 ≤ Δ m)
    (hΞ : ∀ m, 0 ≤ Ξ m) : ∑ m ∈ s, Δ m ≤ ∑ m ∈ s, Δ m * Real.exp (Ξ m) := by
  refine Finset.sum_le_sum fun m _ => ?_
  have := Real.one_le_exp (hΞ m)
  nlinarith [hΔ m]

/-- Weighted Cauchy-Schwarz: `(∑ w ρ)² ≤ (∑ w) (∑ w ρ²)`. -/
theorem weighted_cs {ι : Type*} (s : Finset ι) (w r : ι → ℝ) (hw : ∀ i, 0 ≤ w i) :
    (∑ i ∈ s, w i * r i) ^ 2 ≤ (∑ i ∈ s, w i) * ∑ i ∈ s, w i * r i ^ 2 := by
  have h := Finset.sum_mul_sq_le_sq_mul_sq s (fun i => Real.sqrt (w i))
    (fun i => Real.sqrt (w i) * r i)
  have e1 : ∀ i, Real.sqrt (w i) * (Real.sqrt (w i) * r i) = w i * r i := fun i => by
    rw [← mul_assoc, Real.mul_self_sqrt (hw i)]
  have e2 : ∀ i, Real.sqrt (w i) ^ 2 = w i := fun i => Real.sq_sqrt (hw i)
  have e3 : ∀ i, (Real.sqrt (w i) * r i) ^ 2 = w i * r i ^ 2 := fun i => by
    rw [mul_pow, e2]
  simp only [e1, e2, e3] at h
  exact h

/-- The averaged area density dominates the root mean square radius:
`√(∑ w ρ² / ∑ w) ≤ ∑ w ρ² / ∑ w ρ`. -/
theorem sqrt_area_le {ι : Type*} (s : Finset ι) (hs : s.Nonempty) (w ρ : ι → ℝ)
    (hw : ∀ i, 0 < w i) (hρ : ∀ i, 0 < ρ i) :
    Real.sqrt ((∑ i ∈ s, w i * ρ i ^ 2) / ∑ i ∈ s, w i) ≤
      (∑ i ∈ s, w i * ρ i ^ 2) / ∑ i ∈ s, w i * ρ i := by
  have hW : 0 < ∑ i ∈ s, w i := Finset.sum_pos (fun i _ => hw i) hs
  have ha : 0 < ∑ i ∈ s, w i * ρ i := Finset.sum_pos (fun i _ => mul_pos (hw i) (hρ i)) hs
  have hA : 0 < ∑ i ∈ s, w i * ρ i ^ 2 :=
    Finset.sum_pos (fun i _ => mul_pos (hw i) (pow_pos (hρ i) 2)) hs
  have hcs := weighted_cs s w ρ (fun i => (hw i).le)
  rw [show (∑ i ∈ s, w i * ρ i ^ 2) / ∑ i ∈ s, w i * ρ i
      = Real.sqrt (((∑ i ∈ s, w i * ρ i ^ 2) / ∑ i ∈ s, w i * ρ i) ^ 2) from
      (Real.sqrt_sq (by positivity)).symm]
  apply Real.sqrt_le_sqrt
  rw [div_pow, div_le_div_iff₀ hW (by positivity)]
  nlinarith

/-- Discrete form of `ū* ≥ (1 - ε) √(A / 4π)`: if every generator reading satisfies
`u i ≥ c ρ i` with `c ≥ 0`, the `ρ`-weighted average reading is at least `c √(∑ w ρ² / ∑ w)`. -/
theorem clock_lower_bound {ι : Type*} (s : Finset ι) (hs : s.Nonempty) (w ρ u : ι → ℝ)
    (hw : ∀ i, 0 < w i) (hρ : ∀ i, 0 < ρ i) (c : ℝ) (hc : 0 ≤ c) (hu : ∀ i, c * ρ i ≤ u i) :
    c * Real.sqrt ((∑ i ∈ s, w i * ρ i ^ 2) / ∑ i ∈ s, w i) ≤
      (∑ i ∈ s, w i * ρ i * u i) / ∑ i ∈ s, w i * ρ i := by
  have ha : 0 < ∑ i ∈ s, w i * ρ i := Finset.sum_pos (fun i _ => mul_pos (hw i) (hρ i)) hs
  have hnum : c * ∑ i ∈ s, w i * ρ i ^ 2 ≤ ∑ i ∈ s, w i * ρ i * u i := by
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun i _ => ?_
    have := mul_le_mul_of_nonneg_left (hu i) (mul_pos (hw i) (hρ i)).le
    nlinarith
  calc c * Real.sqrt ((∑ i ∈ s, w i * ρ i ^ 2) / ∑ i ∈ s, w i)
      ≤ c * ((∑ i ∈ s, w i * ρ i ^ 2) / ∑ i ∈ s, w i * ρ i) :=
        mul_le_mul_of_nonneg_left (sqrt_area_le s hs w ρ hw hρ) hc
    _ = (c * ∑ i ∈ s, w i * ρ i ^ 2) / ∑ i ∈ s, w i * ρ i := by ring
    _ ≤ (∑ i ∈ s, w i * ρ i * u i) / ∑ i ∈ s, w i * ρ i :=
        div_le_div_of_nonneg_right hnum ha.le

end QuantGrav
