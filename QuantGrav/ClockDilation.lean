import Mathlib

/-!
# The clock flow extends to the Killing time evolution (Section 9.8 of the paper)

Theorem 9.24 shows that the profile of the effective waves at all clock times is a unitary map `Ω`
from their energy space onto `L²(ℝ)` that turns the Killing time evolution into translations, so
that this evolution is the minimal unitary extension of the clock flow on all radiation, and
Corollary 9.25 expresses the symplectic form and the vacuum of Corollary 9.22 through the Killing
time evolution. This file formalizes the elementary steps:

* `loss_integral_eq`: if `c(t₁) - c(t₂) = ½ ∫_{t₁}^{t₂} g`, `c = E` before some time and `c → 0`,
  then `∫ g = 2E` (the profile is an isometry);
* `coisometry_idempotent`, `coisometry_range`: for `N N^* = 1`, `N^* N` is an idempotent and
  `N^* N N^* = N^*`;
* `abs_inner_le_of_symm_fixed`, `weak_limit_bound`: `|⟪x, h⟫| ≤ ‖x‖ ‖P h‖` when `P x = x` for a
  symmetric `P`, and the bound `|⟪fₙ - g, h⟫| ≤ (C + 1)‖g‖ ‖P h‖`;
* `norm_sub_le_succ_mul`: `‖f - g‖ ≤ (C + 1)‖g‖` when `‖f‖ ≤ C‖g‖`;
* `tendsto_setIntegral_Iic_neg`: `∫_{(-∞, -n]} f → 0` for integrable `f`;
* `half_speed_hasDerivAt`: the generator of `g ↦ g(· + s/2)` is `½ d/dx`;
* `symplectic_scaling`, `energy_scaling`, `covariance_kernel`: the constants in Corollary 9.25;
* `preimage_derivative`, `integral_inv_sq_cap`, `preimage_mass`, `preimage_ibp`,
  `preimage_vector_field`: the explicit preimage of compactly supported radiation (Proposition 9.26(1));
* `resolvent_gap_bound`, `tendsto_gap_error`: the estimates in the convergence of the clock vacua on all
  compactly supported radiation (Proposition 9.26(5)).
-/

namespace QuantGrav

open Real MeasureTheory Set Filter Topology

/-- If `c(a) - c(b) = ½ ∫_a^b g` for `a ≤ b`, `c(t) = E` for `t ≤ T₀`, `c(t) → 0` as `t → ∞`, and `g`
is integrable, then `∫ g = 2E`. -/
theorem loss_integral_eq {c g : ℝ → ℝ} {E T₀ : ℝ} (hg : Integrable g)
    (hloss : ∀ a b, a ≤ b → c a - c b = (1 / 2) * ∫ x in a..b, g x)
    (hconst : ∀ t, t ≤ T₀ → c t = E) (hlim : Tendsto c atTop (𝓝 0)) :
    ∫ x, g x = 2 * E := by
  have hint : Tendsto (fun n : ℕ => ∫ x in (-(n : ℝ))..(n : ℝ), g x) atTop (𝓝 (∫ x, g x)) :=
    intervalIntegral_tendsto_integral hg
      (tendsto_neg_atTop_atBot.comp tendsto_natCast_atTop_atTop) tendsto_natCast_atTop_atTop
  have hcn : Tendsto (fun n : ℕ => c (n : ℝ)) atTop (𝓝 0) := hlim.comp tendsto_natCast_atTop_atTop
  have hval : ∀ᶠ n : ℕ in atTop, ∫ x in (-(n : ℝ))..(n : ℝ), g x = 2 * (E - c (n : ℝ)) := by
    obtain ⟨N, hN⟩ := exists_nat_ge (|T₀|)
    refine eventually_atTop.2 ⟨N, fun n hn => ?_⟩
    have hn' : (|T₀| : ℝ) ≤ n := le_trans hN (by exact_mod_cast hn)
    have h1 : -(n : ℝ) ≤ T₀ := by
      have := neg_abs_le T₀
      linarith
    have h2 : -(n : ℝ) ≤ (n : ℝ) := by
      have := abs_nonneg T₀
      linarith
    have h := hloss (-(n : ℝ)) n h2
    rw [hconst _ h1] at h
    linarith
  have hlim2 : Tendsto (fun n : ℕ => ∫ x in (-(n : ℝ))..(n : ℝ), g x) atTop (𝓝 (2 * (E - 0))) := by
    have : Tendsto (fun n : ℕ => 2 * (E - c (n : ℝ))) atTop (𝓝 (2 * (E - 0))) :=
      (tendsto_const_nhds.sub hcn).const_mul 2
    exact this.congr' (hval.mono fun n hn => hn.symm)
  have := tendsto_nhds_unique hint hlim2
  rw [this]
  ring

/-- For a coisometry, `N N^* = 1`, the operator `N^* N` is idempotent. -/
theorem coisometry_idempotent {R : Type*} [Monoid R] [StarMul R] {a : R} (h : a * star a = 1) :
    IsIdempotentElem (star a * a) := by
  unfold IsIdempotentElem
  calc star a * a * (star a * a) = star a * (a * star a) * a := by simp only [mul_assoc]
    _ = star a * a := by rw [h, mul_one]

/-- For a coisometry, `N^* N N^* = N^*`: `N^*` maps onto the range of the projection `N^* N`. -/
theorem coisometry_range {R : Type*} [Monoid R] [StarMul R] {a : R} (h : a * star a = 1) :
    star a * a * star a = star a := by
  rw [mul_assoc, h, mul_one]

/-- If `P` is symmetric and `P x = x`, then `|⟪x, h⟫| ≤ ‖x‖ ‖P h‖`. -/
theorem abs_inner_le_of_symm_fixed {F : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F]
    {P : F → F} (hP : ∀ u w, inner ℝ (P u) w = inner ℝ u (P w)) {x : F} (hx : P x = x) (h : F) :
    |inner ℝ x h| ≤ ‖x‖ * ‖P h‖ := by
  have : inner ℝ x h = inner ℝ x (P h) := by
    conv_lhs => rw [← hx]
    exact hP x h
  rw [this]
  exact abs_real_inner_le_norm x (P h)

/-- `‖f - g‖ ≤ (C + 1)‖g‖` whenever `‖f‖ ≤ C ‖g‖`. -/
theorem norm_sub_le_succ_mul {F : Type*} [NormedAddCommGroup F] {f g : F} {C : ℝ}
    (hf : ‖f‖ ≤ C * ‖g‖) : ‖f - g‖ ≤ (C + 1) * ‖g‖ := by
  have := norm_sub_le f g
  linarith

/-- The weak convergence step of Theorem 9.24(2): if `fₙ - g` is fixed by the symmetric projection
`P` onto the functions supported in `(-∞, -n)` and `‖fₙ‖ ≤ C‖g‖`, then
`|⟪fₙ - g, h⟫| ≤ (C + 1)‖g‖ ‖P h‖`. -/
theorem weak_limit_bound {F : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F]
    {P : F → F} (hP : ∀ u w, inner ℝ (P u) w = inner ℝ u (P w)) {f g : F} {C : ℝ}
    (hf : ‖f‖ ≤ C * ‖g‖) (hfix : P (f - g) = f - g) (h : F) :
    |inner ℝ (f - g) h| ≤ (C + 1) * ‖g‖ * ‖P h‖ := by
  have h1 := abs_inner_le_of_symm_fixed hP hfix h
  have h2 := norm_sub_le_succ_mul hf
  have h3 : 0 ≤ ‖P h‖ := norm_nonneg _
  calc |inner ℝ (f - g) h| ≤ ‖f - g‖ * ‖P h‖ := h1
    _ ≤ (C + 1) * ‖g‖ * ‖P h‖ := mul_le_mul_of_nonneg_right h2 h3

/-- For an integrable function on `ℝ`, `∫_{(-∞, -n]} f → 0` as `n → ∞`. -/
theorem tendsto_setIntegral_Iic_neg {f : ℝ → ℝ} (hf : Integrable f) :
    Tendsto (fun n : ℕ => ∫ x in Iic (-(n : ℝ)), f x) atTop (𝓝 0) := by
  have hanti : Antitone (fun n : ℕ => Iic (-(n : ℝ))) := by
    intro m n hmn
    apply Iic_subset_Iic.2
    have : (m : ℝ) ≤ n := by exact_mod_cast hmn
    linarith
  have hempty : (⋂ n : ℕ, Iic (-(n : ℝ))) = ∅ := by
    ext x
    simp only [mem_iInter, mem_Iic, mem_empty_iff_false, iff_false, not_forall, not_le]
    obtain ⟨n, hn⟩ := exists_nat_gt (-x)
    exact ⟨n, by linarith⟩
  have h := tendsto_setIntegral_of_antitone (μ := volume) (fun n => measurableSet_Iic) hanti
    ⟨0, hf.integrableOn⟩
  rw [hempty, Measure.restrict_empty, integral_zero_measure] at h
  exact h

/-- The generator of `g ↦ g(· + s/2)` is `½ d/dx`. -/
theorem half_speed_hasDerivAt {g : ℝ → ℝ} {g' : ℝ} {x s : ℝ} (hg : HasDerivAt g g' (x + s / 2)) :
    HasDerivAt (fun r => g (x + r / 2)) ((1 / 2) * g') s := by
  have hin : HasDerivAt (fun r : ℝ => x + r / 2) (1 / 2) s := by
    simpa using ((hasDerivAt_id s).div_const 2).const_add x
  have h := hg.comp s hin
  rw [mul_comm]
  exact h

/-- `½ ⟨√2 a, 2√2 b⟩ = 2 ⟨a, b⟩`: the constant in `σ_ch = ½ ⟨ξ_{η₁}, 𝒢⁻¹ ξ_{η₂}⟩`. -/
theorem symplectic_scaling : (1 / 2 : ℝ) * (Real.sqrt 2 * (2 * Real.sqrt 2)) = 2 := by
  have h : Real.sqrt 2 * Real.sqrt 2 = 2 := Real.mul_self_sqrt (by norm_num)
  nlinarith [h]

/-- `½ ‖√2 η'‖² = ‖η'‖²`: the Killing energy of `ξ_η`. -/
theorem energy_scaling : (1 / 2 : ℝ) * Real.sqrt 2 ^ 2 = 1 := by
  rw [Real.sq_sqrt (by norm_num)]
  norm_num

/-- `4 · (2π)⁻¹ k²/|k| = (2/π)|k|`: the Fourier kernel of `⟨ξ_{η₁}, |𝒢|⁻¹ ξ_{η₂}⟩ = 2 μ_ch(η₁, η₂)`. -/
theorem covariance_kernel {k : ℝ} (hk : k ≠ 0) :
    4 * ((1 / (2 * π)) * (k ^ 2 / |k|)) = (2 / π) * |k| := by
  have hk' : |k| ≠ 0 := abs_ne_zero.2 hk
  have hsq : k ^ 2 = |k| * |k| := by rw [← sq_abs]; ring
  rw [hsq]
  field_simp
  ring

/-- `G' = v⁻¹ (v(1-v)F')'` for `G = (1-v)F' + ∫ (1-s)/s F'` (Proposition 9.26(1)), with `F₁ = F'`,
`F₂ = F''`. -/
theorem preimage_derivative {v : ℝ} (hv : v ≠ 0) (F₁ F₂ : ℝ) :
    -F₁ + (1 - v) * F₂ + (1 - v) / v * F₁ = ((1 - 2 * v) * F₁ + v * (1 - v) * F₂) / v := by
  field_simp
  ring

/-- `∫_ε^1 v⁻² dv = ε⁻¹ - 1`. -/
theorem integral_inv_sq_cap {ε : ℝ} (hε : 0 < ε) (hε1 : ε ≤ 1) :
    ∫ x in ε..1, (x ^ 2)⁻¹ = 1 / ε - 1 := by
  have hderiv : ∀ x ∈ Set.uIcc ε 1, HasDerivAt (fun y : ℝ => -y⁻¹) ((x ^ 2)⁻¹) x := by
    intro x hx
    have hx0 : x ≠ 0 := by
      rw [Set.uIcc_of_le hε1] at hx
      exact ne_of_gt (lt_of_lt_of_le hε hx.1)
    have h1 : HasDerivAt (fun y : ℝ => -y⁻¹) (-(-(x ^ 2)⁻¹)) x := (hasDerivAt_inv hx0).neg
    rw [neg_neg] at h1
    exact h1
  have hint : IntervalIntegrable (fun x : ℝ => (x ^ 2)⁻¹) MeasureTheory.volume ε 1 := by
    apply ContinuousOn.intervalIntegrable
    apply ContinuousOn.inv₀ (continuousOn_pow 2)
    intro x hx
    rw [Set.uIcc_of_le hε1] at hx
    exact pow_ne_zero 2 (ne_of_gt (lt_of_lt_of_le hε hx.1))
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hderiv hint]
  simp
  ring

/-- The mass of the preimage: `ε m + ε m (ε⁻¹ - 1) = m`. -/
theorem preimage_mass {ε : ℝ} (hε : ε ≠ 0) (m : ℝ) : ε * m + ε * m * (1 / ε - 1) = m := by
  field_simp
  ring

/-- Integration by parts: `∫_ε^1 B/v² = -B(1) + B(ε)/ε + ∫_ε^1 B'/v`. -/
theorem preimage_ibp {B B' : ℝ → ℝ} {ε : ℝ} (hε : 0 < ε) (hε1 : ε ≤ 1)
    (hB : ∀ x ∈ Set.uIcc ε 1, HasDerivAt B (B' x) x) (hB' : ContinuousOn B' (Set.uIcc ε 1)) :
    ∫ x in ε..1, B x * (x ^ 2)⁻¹ = -B 1 + B ε / ε + ∫ x in ε..1, B' x * x⁻¹ := by
  have hpos : ∀ x ∈ Set.uIcc ε 1, x ≠ 0 := by
    intro x hx
    rw [Set.uIcc_of_le hε1] at hx
    exact ne_of_gt (lt_of_lt_of_le hε hx.1)
  have hv : ∀ x ∈ Set.uIcc ε 1, HasDerivAt (fun y : ℝ => -y⁻¹) ((x ^ 2)⁻¹) x := by
    intro x hx
    have h1 : HasDerivAt (fun y : ℝ => -y⁻¹) (-(-(x ^ 2)⁻¹)) x := (hasDerivAt_inv (hpos x hx)).neg
    rw [neg_neg] at h1
    exact h1
  have hcont1 : ContinuousOn (fun x : ℝ => (x ^ 2)⁻¹) (Set.uIcc ε 1) :=
    ContinuousOn.inv₀ (continuousOn_pow 2) (fun x hx => pow_ne_zero 2 (hpos x hx))
  have h := intervalIntegral.integral_mul_deriv_eq_deriv_mul hB hv
    (hB'.intervalIntegrable) (hcont1.intervalIntegrable)
  have h2 : ∫ x in ε..1, B' x * -x⁻¹ = -∫ x in ε..1, B' x * x⁻¹ := by
    rw [← intervalIntegral.integral_neg]
    congr 1
    ext x
    ring
  rw [h, h2]
  simp
  field_simp

/-- The Hamiltonian vector field at the preimage is the given profile: `(2/v)((m + vX/2) - m) = X`. -/
theorem preimage_vector_field {v : ℝ} (hv : v ≠ 0) (m X : ℝ) : 2 / v * ((m + v * X / 2) - m) = X := by
  field_simp
  ring

/-- For a skew-adjoint operator with spectral gap `g`: `|s + iμ|⁻¹ ≤ g⁻¹` when `g ≤ |μ|`
(Proposition 9.26(5)). -/
theorem resolvent_gap_bound {s μ g : ℝ} (hg : 0 < g) (hμ : g ≤ |μ|) :
    1 / Real.sqrt (s ^ 2 + μ ^ 2) ≤ 1 / g := by
  have h1 : g ^ 2 ≤ s ^ 2 + μ ^ 2 := by
    have : g ^ 2 ≤ μ ^ 2 := by
      rw [← sq_abs μ]
      exact pow_le_pow_left₀ hg.le hμ 2
    nlinarith [sq_nonneg s]
  have h2 : g ≤ Real.sqrt (s ^ 2 + μ ^ 2) := Real.le_sqrt_of_sq_le h1
  exact one_div_le_one_div_of_le hg h2

/-- The error term of Proposition 9.26(5): with `T = 2L + c`, `T · L^{-3/2} → 0` as `L → ∞`. -/
theorem tendsto_gap_error (c : ℝ) :
    Tendsto (fun L : ℝ => (2 * L + c) / (L * Real.sqrt L)) atTop (𝓝 0) := by
  have hsq : Tendsto (fun L : ℝ => Real.sqrt L) atTop atTop := by
    exact Real.tendsto_sqrt_atTop
  have h1 : Tendsto (fun L : ℝ => 2 / Real.sqrt L) atTop (𝓝 0) := by
    have := (tendsto_inv_atTop_zero.comp hsq).const_mul 2
    simpa [div_eq_mul_inv] using this
  have h2 : Tendsto (fun L : ℝ => c / (L * Real.sqrt L)) atTop (𝓝 0) := by
    have hL : Tendsto (fun L : ℝ => L * Real.sqrt L) atTop atTop :=
      Tendsto.atTop_mul_atTop₀ tendsto_id hsq
    have := (tendsto_inv_atTop_zero.comp hL).const_mul c
    simpa [div_eq_mul_inv] using this
  have h3 : ∀ᶠ L : ℝ in atTop, (2 * L + c) / (L * Real.sqrt L) = 2 / Real.sqrt L + c / (L * Real.sqrt L) := by
    filter_upwards [eventually_gt_atTop (0 : ℝ)] with L hL
    have hs : 0 < Real.sqrt L := Real.sqrt_pos.2 hL
    field_simp
  have := h1.add h2
  rw [add_zero] at this
  exact this.congr' (h3.mono fun L hL => hL.symm)

end QuantGrav
