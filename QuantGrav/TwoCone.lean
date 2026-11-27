import Mathlib

/-!
# The affine vacuum and the evolution between the cones (Section 9.9 of the paper)

Proposition 9.30 shows that the affine vacuum (positive frequency in the affine parameter of the
generators) and the state of Theorem A are not normal in the representation in which the clock
vacua converge, and Theorem 9.31 shows that for the massless scalar field on the flat diamond the
evolution from the cone of `p` to the cone of `q` carries the affine vacuum of one cone onto that of
the other. This file formalizes the elementary steps:

* `null_line_condition`, `huygens_null_radius`: the null line `(r - 1, r ω)` meets the sphere
  `|y - r ω| = |1 - r|` exactly when `1 - |y|² = 2 r (1 - ω·y)`, and then
  `(1 - |y|)/2 ≤ r ≤ (1 + |y|)/2` (support of the cone data, Theorem 9.31(1));
* `null_phase_nonneg_p`, `null_phase_nonneg_q`, `null_phase_p`, `null_phase_q`: the phase of a
  plane wave on the null lines through `p` and `q` and the sign of its frequency (Theorem 9.31(3));
* `cone_flux_density`: `r²(Φ₁Φ₂' - Φ₂Φ₁') = Y₁Y₂' - Y₂Y₁'` for `Y = rΦ` (Theorem 9.31(2));
* `mul_sign_eq_abs`: `s · sign s = |s|` (the Hilbert transform pairing, Theorem 9.31(3));
* `douglas_tail_integral`: `∫_{(1,∞)} (x' - x)⁻² dx' = (1 - x)⁻¹` for `x < 1`;
* `fourier_cs_bound`: `π⁻¹ √(2πa) √(2πb) = 2√(ab)` (the bound `μ_ch(η) ≤ 2‖η‖‖η'‖`);
* `hardy_window`, `neg_log_le`, `sin_sq_le_sq`: the three inequalities in the lower bound for the
  state of Theorem A in Proposition 9.30;
* `preimage_bound`: `|½(v²X - I)| ≤ M` for `|X|, |I| ≤ M`, `0 ≤ v ≤ 1`;
* `clock_variance_tendsto`: `N⁻¹ · 2√(A(B + N)) √(C/N) → 0`;
* `affine_scaling`, `theoremA_scaling`: the constants of the two lower bounds;
* `weyl_overlap_tendsto_one`: `exp(-ħμₙ/4) → 1` if and only if `μₙ → 0` (Lemma 9.29).
-/

namespace QuantGrav

open Real MeasureTheory Set Filter Topology

/-- The null line through `p` meets the sphere `|y - r ω| = |1 - r|` exactly when
`1 - |y|² = 2 r (1 - ⟪ω, y⟫)`. -/
theorem null_line_condition {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {y ω : E} (hω : ‖ω‖ = 1) (r : ℝ) :
    ‖y - r • ω‖ ^ 2 = (1 - r) ^ 2 ↔ 1 - ‖y‖ ^ 2 = 2 * r * (1 - inner ℝ ω y) := by
  have h : ‖y - r • ω‖ ^ 2 = ‖y‖ ^ 2 - 2 * r * inner ℝ ω y + r ^ 2 := by
    rw [norm_sub_sq_real, inner_smul_right, norm_smul, mul_pow, hω, real_inner_comm]
    simp [Real.norm_eq_abs, sq_abs]
    ring
  rw [h]
  constructor <;> intro h' <;> nlinarith [h']

/-- Support of the cone data: if `0 ≤ ρ < 1`, `|c| ≤ ρ` and `1 - ρ² = 2 r (1 - c)`, then
`(1 - ρ)/2 ≤ r ≤ (1 + ρ)/2`. -/
theorem huygens_null_radius {ρ c r : ℝ} (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) (hc : |c| ≤ ρ)
    (h : 1 - ρ ^ 2 = 2 * r * (1 - c)) : (1 - ρ) / 2 ≤ r ∧ r ≤ (1 + ρ) / 2 := by
  have hc1 : c ≤ ρ := le_trans (le_abs_self c) hc
  have hc2 : -ρ ≤ c := by have := neg_abs_le c; linarith
  have hpos : 0 < 1 - c := by linarith
  have hr : 0 ≤ r := by
    by_contra hneg
    have hneg' : r < 0 := lt_of_not_ge hneg
    nlinarith
  constructor
  · nlinarith
  · nlinarith

/-- The frequency of a plane wave on the null line through `p` is nonnegative. -/
theorem null_phase_nonneg_p {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {k ω : E} (hω : ‖ω‖ = 1) : 0 ≤ ‖k‖ - inner ℝ k ω := by
  have := real_inner_le_norm k ω
  rw [hω, mul_one] at this
  linarith

/-- The frequency of a plane wave on the null line through `q` is nonnegative. -/
theorem null_phase_nonneg_q {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {k ω : E} (hω : ‖ω‖ = 1) : 0 ≤ ‖k‖ + inner ℝ k ω := by
  have := real_inner_le_norm k (-ω)
  rw [norm_neg, hω, mul_one, inner_neg_right] at this
  linarith

/-- Phase of `exp(-i(|k| t - k·x))` at the point `(r - 1, r ω)` of the null line through `p`. -/
theorem null_phase_p (a b r : ℝ) : a * (r - 1) - r * b = -a + r * (a - b) := by ring

/-- Phase of `exp(-i(|k| t - k·x))` at the point `(1 - r, r ω)` of the null line through `q`. -/
theorem null_phase_q (a b r : ℝ) : a * (1 - r) - r * b = a - r * (a + b) := by ring

/-- The flux density through the cone in terms of `Y = r Φ`, with `Y' = Φ + r Φ'`. -/
theorem cone_flux_density (r Φ₁ Φ₂ dΦ₁ dΦ₂ : ℝ) :
    r ^ 2 * (Φ₁ * dΦ₂ - Φ₂ * dΦ₁) =
      (r * Φ₁) * (Φ₂ + r * dΦ₂) - (r * Φ₂) * (Φ₁ + r * dΦ₁) := by ring

/-- `s · sign s = |s|`, used in the pairing of `Y'` with the Hilbert transform of `Y`. -/
theorem mul_sign_eq_abs (s : ℝ) : s * Real.sign s = |s| := by
  rcases lt_trichotomy s 0 with hs | hs | hs
  · rw [Real.sign_of_neg hs, abs_of_neg hs]; ring
  · simp [hs]
  · rw [Real.sign_of_pos hs, abs_of_pos hs]; ring

/-- `∫_{(1,∞)} (x' - x)⁻² dx' = (1 - x)⁻¹` for `x < 1`: the lower bound
`D(Y) ≥ 2 ∫ Y(x)² (1 - x)⁻¹ dx` for functions vanishing on `(1, ∞)`. -/
theorem douglas_tail_integral {x : ℝ} (hx : x < 1) :
    ∫ y in Ioi (1 : ℝ), ((y - x) ^ 2)⁻¹ = (1 - x)⁻¹ := by
  have hderiv : ∀ y ∈ Ici (1 : ℝ), HasDerivAt (fun y => -(y - x)⁻¹) (((y - x) ^ 2)⁻¹) y := by
    intro y hy
    have hy' : y - x ≠ 0 := by simp only [mem_Ici] at hy; linarith
    have h1 : HasDerivAt (fun y => y - x) 1 y := (hasDerivAt_id y).sub_const x
    have h2 : HasDerivAt (fun y => -(y - x)⁻¹) (-(-1 / (y - x) ^ 2)) y := (h1.inv hy').neg
    convert h2 using 1
    ring
  have hcont : ContinuousWithinAt (fun y => -(y - x)⁻¹) (Ici 1) 1 :=
    (hderiv 1 (Set.mem_Ici.mpr le_rfl)).continuousAt.continuousWithinAt
  have hlim : Tendsto (fun y => -(y - x)⁻¹) atTop (𝓝 0) := by
    have : Tendsto (fun y => y - x) atTop atTop := tendsto_atTop_add_const_right _ _ tendsto_id
    simpa using (tendsto_inv_atTop_zero.comp this).neg
  have hnonneg : ∀ y ∈ Ioi (1 : ℝ), 0 ≤ ((y - x) ^ 2)⁻¹ := fun y _ => inv_nonneg.mpr (sq_nonneg _)
  have hint : IntegrableOn (fun y => ((y - x) ^ 2)⁻¹) (Ioi 1) :=
    integrableOn_Ioi_deriv_of_nonneg hcont (fun y hy => hderiv y (Ioi_subset_Ici_self hy)) hnonneg hlim
  rw [integral_Ioi_of_hasDerivAt_of_tendsto hcont (fun y hy => hderiv y (Ioi_subset_Ici_self hy)) hint hlim]
  have : (1 : ℝ) - x ≠ 0 := by linarith
  field_simp
  ring

/-- `π⁻¹ √(2πa) √(2πb) = 2 √(ab)`: the Cauchy--Schwarz bound `μ_ch(η) ≤ 2‖η‖ ‖η'‖`. -/
theorem fourier_cs_bound {a b : ℝ} (ha : 0 ≤ a) :
    π⁻¹ * (Real.sqrt (2 * π * a) * Real.sqrt (2 * π * b)) = 2 * Real.sqrt (a * b) := by
  have h2π : 0 ≤ 2 * π := by positivity
  rw [← Real.sqrt_mul (mul_nonneg h2π ha)]
  have : 2 * π * a * (2 * π * b) = (2 * π) ^ 2 * (a * b) := by ring
  rw [this, Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq h2π]
  field_simp

/-- `∫_ς^{ς + L/2} h⁻² dh = ς⁻¹ - (ς + L/2)⁻¹ ≥ (2ς)⁻¹` for `0 < ς ≤ L/2`. -/
theorem hardy_window {ς L : ℝ} (hς : 0 < ς) (hL : ς ≤ L / 2) :
    (2 * ς)⁻¹ ≤ ς⁻¹ - (ς + L / 2)⁻¹ := by
  have h1 : 0 < ς + L / 2 := by linarith
  rw [inv_eq_one_div, inv_eq_one_div, inv_eq_one_div, div_sub_div _ _ hς.ne' h1.ne',
    div_le_div_iff₀ (by positivity) (by positivity)]
  nlinarith

/-- `-log v ≤ (1 - v)/v` for `0 < v`. -/
theorem neg_log_le {v : ℝ} (hv : 0 < v) : -Real.log v ≤ (1 - v) / v := by
  have h := Real.log_le_sub_one_of_pos (inv_pos.mpr hv)
  rw [Real.log_inv] at h
  have : v⁻¹ - 1 = (1 - v) / v := by field_simp
  linarith

/-- `sin² x ≤ x²`. -/
theorem sin_sq_le_sq (x : ℝ) : Real.sin x ^ 2 ≤ x ^ 2 := by
  have h := Real.abs_sin_le_abs (x := x)
  have := sq_le_sq' (by linarith [abs_nonneg (Real.sin x), neg_abs_le (Real.sin x)]) h
  simpa [sq_abs] using this

/-- `|½(v² X - I)| ≤ M` when `|X| ≤ M`, `|I| ≤ M` and `0 ≤ v ≤ 1`. -/
theorem preimage_bound {v X I M : ℝ} (hv0 : 0 ≤ v) (hv1 : v ≤ 1) (hX : |X| ≤ M) (hI : |I| ≤ M) :
    |(1 / 2) * (v ^ 2 * X - I)| ≤ M := by
  have hv2 : v ^ 2 ≤ 1 := by nlinarith
  have hvX : |v ^ 2 * X| ≤ M := by
    rw [abs_mul, abs_of_nonneg (sq_nonneg v)]
    nlinarith [abs_nonneg X]
  rw [abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 1 / 2)]
  have := abs_sub (v ^ 2 * X) I
  linarith

/-- `N⁻¹ · 2√(A(B + N)) √(C/N) → 0` as `N → ∞`: the clock vacuum variance of the profiles `X_N`. -/
theorem clock_variance_tendsto {A B C : ℝ} (hA : 0 ≤ A) (hB : 0 ≤ B) (hC : 0 ≤ C) :
    Tendsto (fun N : ℕ => (N : ℝ)⁻¹ * (2 * Real.sqrt (A * (B + N)) * Real.sqrt (C / N)))
      atTop (𝓝 0) := by
  have hbound : ∀ N : ℕ, 1 ≤ N →
      0 ≤ (N : ℝ)⁻¹ * (2 * Real.sqrt (A * (B + N)) * Real.sqrt (C / N)) ∧
      (N : ℝ)⁻¹ * (2 * Real.sqrt (A * (B + N)) * Real.sqrt (C / N)) ≤
        (N : ℝ)⁻¹ * (2 * Real.sqrt (A * C * (B + 1))) := by
    intro N hN
    have hN' : (1 : ℝ) ≤ N := by exact_mod_cast hN
    have hNpos : (0 : ℝ) < N := by linarith
    refine ⟨by positivity, ?_⟩
    apply mul_le_mul_of_nonneg_left _ (inv_nonneg.mpr hNpos.le)
    rw [mul_assoc]
    apply mul_le_mul_of_nonneg_left _ (by norm_num : (0 : ℝ) ≤ 2)
    rw [← Real.sqrt_mul (mul_nonneg hA (by linarith))]
    apply Real.sqrt_le_sqrt
    have : A * (B + N) * (C / N) = A * C * (B / N + 1) := by field_simp
    rw [this]
    apply mul_le_mul_of_nonneg_left _ (mul_nonneg hA hC)
    have : B / N ≤ B := div_le_self hB hN'
    linarith
  have hlim : Tendsto (fun N : ℕ => (N : ℝ)⁻¹ * (2 * Real.sqrt (A * C * (B + 1)))) atTop (𝓝 0) := by
    have := (tendsto_inv_atTop_zero.comp tendsto_natCast_atTop_atTop).mul_const
      (2 * Real.sqrt (A * C * (B + 1)))
    simpa using this
  apply tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hlim
  · filter_upwards [eventually_ge_atTop 1] with N hN using (hbound N hN).1
  · filter_upwards [eventually_ge_atTop 1] with N hN using (hbound N hN).2

/-- The lower bound for the affine vacuum: `(2πN)⁻¹ (2εN a) = εa/π`. -/
theorem affine_scaling {ε a N : ℝ} (hN : N ≠ 0) :
    (2 * π * N)⁻¹ * (2 * ε * N * a) = ε * a / π := by
  have : π ≠ 0 := Real.pi_ne_zero
  field_simp

/-- The lower bound for the state of Theorem A: `N⁻¹ (εN a/(4π)) = εa/(4π)`. -/
theorem theoremA_scaling {ε a N : ℝ} (hN : N ≠ 0) :
    N⁻¹ * (ε * N * a / (4 * π)) = ε * a / (4 * π) := by
  field_simp

/-- `exp(-ħμₙ/4) → 1` if and only if `μₙ → 0` (Lemma 9.29). -/
theorem weyl_overlap_tendsto_one {μ : ℕ → ℝ} {ħ : ℝ} (hħ : 0 < ħ) :
    Tendsto (fun n => Real.exp (-ħ * μ n / 4)) atTop (𝓝 1) ↔ Tendsto μ atTop (𝓝 0) := by
  constructor
  · intro h
    have hlog : Tendsto (fun n => Real.log (Real.exp (-ħ * μ n / 4))) atTop (𝓝 (Real.log 1)) :=
      (Real.continuousAt_log one_ne_zero).tendsto.comp h
    simp only [Real.log_exp, Real.log_one] at hlog
    have := hlog.const_mul (-4 / ħ)
    simp only [mul_zero] at this
    refine this.congr (fun n => ?_)
    field_simp
  · intro h
    have : Tendsto (fun n => -ħ * μ n / 4) atTop (𝓝 0) := by
      have := (h.const_mul (-ħ)).div_const 4
      simpa using this
    have h2 := (Real.continuous_exp.tendsto 0).comp this
    rw [Real.exp_zero] at h2
    exact h2

end QuantGrav
