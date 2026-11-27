import Mathlib

/-!
# The clock flow on all radiation is a shift (Section 9.7 of the paper)

Lemma 9.20, Theorem 9.21 and Corollary 9.22 show that the isometric semigroup `𝒮_t` of the clock
flow on all radiation has no unitary part, that the profile of the effective waves that cross the
horizon turns it into the right shift of `L²(0, ∞)`, and that the limit of the clock vacua is the
half line restriction of a chiral vacuum. This file formalizes the elementary steps:

* `energy_cross`, `eigen_energy_deriv`, `eigen_energy_lower`: the energy `E = |φ|² + |u|²` of an
  eigenfunction of the generator satisfies `E' = -4ϑ Re(φ̄u) ≥ -2ϑE`;
* `weighted_energy_monotone`, `exp_two_log_inv`: `E e^{2Θ}` is monotone and `e^{2 log(1/ε)} = ε⁻²`;
* `oscillator_energy_deriv`, `oscillator_energy_bound`: the energy of `-p'' + 𝒬p = ω²p`;
* `local_energy_split`: `(𝒟Y + ϑY)² ≤ 2(𝒟Y)² + 2ϑ²Y²`;
* `antitone_le_average`, `tendsto_zero_of_antitone_average`: a nonincreasing nonnegative function
  whose Cesàro means tend to `0` tends to `0`;
* `isometry_cancel_left`, `isometry_adjoint_shift`: `𝒮_r^* 𝒮_t` for an isometric semigroup;
* `finite_isometry_surjective`: an isometry of a finite dimensional space is onto;
* `resolvent_kernel_integral`: `∫_0^∞ k²/(s² + k²) ds = π|k|/2`;
* `theta_exp_bound`, `potential_exp_bound`: `ϑ ≤ 2(1-ε)ε⁻² e^{-2ρ}`, `|𝒬| ≤ 4(1-ε)ε⁻⁴ e^{-2ρ}`;
* `coherent_clock_constant`: the constant in the coherent state value of the clock.
-/

namespace QuantGrav

open Real MeasureTheory Set Filter Topology

/-- `2 |Re(φ̄ u)| ≤ |φ|² + |u|²`. -/
theorem energy_cross (φ u : ℂ) :
    2 * |((starRingEnd ℂ) φ * u).re| ≤ ‖φ‖ ^ 2 + ‖u‖ ^ 2 := by
  have h1 : |((starRingEnd ℂ) φ * u).re| ≤ ‖(starRingEnd ℂ) φ * u‖ := Complex.abs_re_le_norm _
  have h2 : ‖(starRingEnd ℂ) φ * u‖ = ‖φ‖ * ‖u‖ := by
    rw [norm_mul, Complex.norm_conj]
  have h3 : 2 * (‖φ‖ * ‖u‖) ≤ ‖φ‖ ^ 2 + ‖u‖ ^ 2 := by
    nlinarith [sq_nonneg (‖φ‖ - ‖u‖)]
  linarith

/-- For `φ' = -iωφ - ϑu` and `u' = -ϑφ`: `2Re(φ̄φ') + 2Re(ū u') = -4ϑ Re(φ̄u)`. -/
theorem eigen_energy_deriv (φ u : ℂ) (ω θ : ℝ) :
    2 * ((starRingEnd ℂ) φ * (-(Complex.I * ω) * φ - θ * u)).re
      + 2 * ((starRingEnd ℂ) u * (-(θ * φ))).re
      = -4 * θ * ((starRingEnd ℂ) φ * u).re := by
  simp only [Complex.mul_re, Complex.mul_im, Complex.conj_re, Complex.conj_im, Complex.sub_re,
    Complex.sub_im, Complex.neg_re, Complex.neg_im, Complex.I_re, Complex.I_im, Complex.ofReal_re,
    Complex.ofReal_im]
  ring

/-- `E' = -4ϑ Re(φ̄u) ≥ -2ϑ(|φ|² + |u|²)` for `ϑ ≥ 0`. -/
theorem eigen_energy_lower (φ u : ℂ) {θ : ℝ} (hθ : 0 ≤ θ) :
    -2 * θ * (‖φ‖ ^ 2 + ‖u‖ ^ 2) ≤ -4 * θ * ((starRingEnd ℂ) φ * u).re := by
  have h := energy_cross φ u
  have h' : ((starRingEnd ℂ) φ * u).re ≤ |((starRingEnd ℂ) φ * u).re| := le_abs_self _
  nlinarith

/-- If `E' ≥ -2ϑE` and `Θ' = ϑ`, then `E e^{2Θ}` is monotone. -/
theorem weighted_energy_monotone {E E' Θ θ : ℝ → ℝ}
    (hE : ∀ x, HasDerivAt E (E' x) x) (hΘ : ∀ x, HasDerivAt Θ (θ x) x)
    (h : ∀ x, -2 * θ x * E x ≤ E' x) :
    Monotone (fun x => E x * Real.exp (2 * Θ x)) := by
  have hd : ∀ x, HasDerivAt (fun x => E x * Real.exp (2 * Θ x))
      (E' x * Real.exp (2 * Θ x) + E x * (Real.exp (2 * Θ x) * (2 * θ x))) x := by
    intro x
    have h2 : HasDerivAt (fun x => 2 * Θ x) (2 * θ x) x := (hΘ x).const_mul 2
    exact (hE x).mul (h2.exp)
  apply monotone_of_deriv_nonneg
  · intro x
    exact (hd x).differentiableAt
  · intro x
    rw [(hd x).deriv]
    have hx := h x
    have hexp := Real.exp_pos (2 * Θ x)
    nlinarith

/-- `e^{2 log(1/ε)} = ε⁻²`. -/
theorem exp_two_log_inv {ε : ℝ} (hε : 0 < ε) : Real.exp (2 * Real.log (1 / ε)) = 1 / ε ^ 2 := by
  have h : 2 * Real.log (1 / ε) = Real.log ((1 / ε) ^ 2) := by
    rw [Real.log_pow]; push_cast; ring
  rw [h, Real.exp_log (by positivity)]
  field_simp

/-- For `p'' = (𝒬 - ω²)p`: `d/dρ (p'² + ω²p²) = 2𝒬pp'`. -/
theorem oscillator_energy_deriv (p p₁ q ω : ℝ) :
    2 * p₁ * ((q - ω ^ 2) * p) + 2 * ω ^ 2 * p * p₁ = 2 * q * p * p₁ := by
  ring

/-- `|2𝒬pp'| ≤ |𝒬| (p'² + ω²p²)/|ω|`. -/
theorem oscillator_energy_bound (p p₁ q ω : ℝ) (hω : ω ≠ 0) :
    |2 * q * p * p₁| ≤ |q| * (p₁ ^ 2 + ω ^ 2 * p ^ 2) / |ω| := by
  have hw : 0 < |ω| := abs_pos.mpr hω
  rw [le_div_iff₀ hw]
  have key : 2 * |ω| * |p| * |p₁| ≤ p₁ ^ 2 + ω ^ 2 * p ^ 2 := by
    have h1 : (|ω| * |p| - |p₁|) ^ 2 ≥ 0 := sq_nonneg _
    have h2 : |ω| ^ 2 = ω ^ 2 := sq_abs ω
    have h3 : |p| ^ 2 = p ^ 2 := sq_abs p
    have h4 : |p₁| ^ 2 = p₁ ^ 2 := sq_abs p₁
    nlinarith
  have hq : 0 ≤ |q| := abs_nonneg q
  calc |2 * q * p * p₁| * |ω| = |q| * (2 * |ω| * |p| * |p₁|) := by
        rw [abs_mul, abs_mul, abs_mul]; rw [abs_of_pos (by norm_num : (0 : ℝ) < 2)]; ring
    _ ≤ |q| * (p₁ ^ 2 + ω ^ 2 * p ^ 2) := mul_le_mul_of_nonneg_left key hq

/-- `(𝒟Y + ϑY)² ≤ 2(𝒟Y)² + 2ϑ²Y²`. -/
theorem local_energy_split (d t y : ℝ) : (d + t * y) ^ 2 ≤ 2 * d ^ 2 + 2 * t ^ 2 * y ^ 2 := by
  nlinarith [sq_nonneg (d - t * y)]

/-- A nonincreasing function lies below its averages: `f(T) ≤ T⁻¹ ∫_0^T f`. -/
theorem antitone_le_average {f : ℝ → ℝ} (hf : AntitoneOn f (Ici 0)) {T : ℝ} (hT : 0 < T) :
    f T ≤ (1 / T) * ∫ x in (0 : ℝ)..T, f x := by
  have hint : IntervalIntegrable f volume 0 T := by
    have : AntitoneOn f (uIcc 0 T) := by
      rw [uIcc_of_le hT.le]
      exact hf.mono (fun x hx => hx.1)
    exact this.intervalIntegrable
  have hmono : ∫ x in (0 : ℝ)..T, f T ≤ ∫ x in (0 : ℝ)..T, f x := by
    apply intervalIntegral.integral_mono_on hT.le intervalIntegrable_const hint
    intro x hx
    exact hf hx.1 (show (0 : ℝ) ≤ T from hT.le) hx.2
  rw [intervalIntegral.integral_const, smul_eq_mul, sub_zero] at hmono
  rw [div_mul_eq_mul_div, one_mul, le_div_iff₀ hT]
  linarith

/-- A nonincreasing nonnegative function whose Cesàro means tend to `0` tends to `0`. -/
theorem tendsto_zero_of_antitone_average {f : ℝ → ℝ} (hf : AntitoneOn f (Ici 0))
    (h0 : ∀ x, 0 ≤ f x)
    (havg : Tendsto (fun T => (1 / T) * ∫ x in (0 : ℝ)..T, f x) atTop (𝓝 0)) :
    Tendsto f atTop (𝓝 0) := by
  apply tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds havg
  · exact Eventually.of_forall h0
  · filter_upwards [eventually_gt_atTop (0 : ℝ)] with T hT
    exact antitone_le_average hf hT

/-- For an isometry `a` (`a^* a = 1`): `a^* (a b) = b`, i.e. `𝒮_r^* 𝒮_{r+c} = 𝒮_c`. -/
theorem isometry_cancel_left {R : Type*} [Monoid R] [StarMul R] {a : R} (h : star a * a = 1)
    (b : R) : star a * (a * b) = b := by
  rw [← mul_assoc, h, one_mul]

/-- For an isometry `a`: `(a b)^* a = b^*`, i.e. `𝒮_{t+c}^* 𝒮_t = 𝒮_c^*`. -/
theorem isometry_adjoint_shift {R : Type*} [Monoid R] [StarMul R] {a : R} (h : star a * a = 1)
    (b : R) : star (a * b) * a = star b := by
  rw [star_mul, mul_assoc, h, mul_one]

/-- An isometric linear map of a finite dimensional real inner product space is onto. -/
theorem finite_isometry_surjective {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    [FiniteDimensional ℝ E] (f : E →ₗ[ℝ] E) (hf : ∀ x, ‖f x‖ = ‖x‖) :
    Function.Surjective f := by
  have hinj : Function.Injective f := by
    intro x y hxy
    have h1 : ‖f (x - y)‖ = 0 := by rw [map_sub, hxy, sub_self, norm_zero]
    rw [hf] at h1
    exact sub_eq_zero.mp (norm_eq_zero.mp h1)
  exact LinearMap.injective_iff_surjective.mp hinj

/-- `∫_0^∞ k²/(s² + k²) ds = π|k|/2` for `k ≠ 0`. -/
theorem resolvent_kernel_integral {k : ℝ} (hk : k ≠ 0) :
    ∫ s in Ioi (0 : ℝ), k ^ 2 / (s ^ 2 + k ^ 2) = π * |k| / 2 := by
  have ha : 0 < |k| := abs_pos.mpr hk
  have hk2 : k ^ 2 = |k| ^ 2 := (sq_abs k).symm
  set g : ℝ → ℝ := fun s => |k| * Real.arctan (s / |k|) with hg
  have hderiv : ∀ x ∈ Ici (0 : ℝ), HasDerivAt g (k ^ 2 / (x ^ 2 + k ^ 2)) x := by
    intro x _
    have h1 : HasDerivAt (fun s => s / |k|) (1 / |k|) x := by
      simpa using (hasDerivAt_id x).div_const |k|
    have h2 := (h1.arctan).const_mul |k|
    have heq : k ^ 2 / (x ^ 2 + k ^ 2) = |k| * (1 / (1 + (x / |k|) ^ 2) * (1 / |k|)) := by
      rw [hk2]
      field_simp
      ring
    rw [heq]
    exact h2
  have hpos : ∀ x ∈ Ioi (0 : ℝ), 0 ≤ k ^ 2 / (x ^ 2 + k ^ 2) := by
    intro x _
    positivity
  have hlim : Tendsto g atTop (𝓝 (|k| * (π / 2))) := by
    have h1 : Tendsto (fun s : ℝ => s / |k|) atTop atTop :=
      Tendsto.atTop_div_const ha tendsto_id
    have h2 := (tendsto_nhds_of_tendsto_nhdsWithin tendsto_arctan_atTop).comp h1
    exact h2.const_mul |k|
  rw [integral_Ioi_of_hasDerivAt_of_nonneg' hderiv hpos hlim]
  simp [hg]
  ring

/-- `ϑ = 2(1-v)/v² ≤ 2(1-ε)ε⁻² e^{-2ρ}` when `ε ≤ v < 1` and `1 - v ≤ (1-ε) e^{-2ρ}`. -/
theorem theta_exp_bound {ε v x : ℝ} (hε : 0 < ε) (hεv : ε ≤ v) (hv1 : v < 1)
    (h : 1 - v ≤ (1 - ε) * Real.exp (-2 * x)) :
    2 * (1 - v) / v ^ 2 ≤ 2 * (1 - ε) / ε ^ 2 * Real.exp (-2 * x) := by
  have hv : 0 < v := lt_of_lt_of_le hε hεv
  have hsq : ε ^ 2 ≤ v ^ 2 := pow_le_pow_left₀ hε.le hεv 2
  calc 2 * (1 - v) / v ^ 2 ≤ 2 * (1 - v) / ε ^ 2 := by
        apply div_le_div_of_nonneg_left (by linarith) (by positivity) hsq
    _ ≤ 2 * ((1 - ε) * Real.exp (-2 * x)) / ε ^ 2 := by
        apply div_le_div_of_nonneg_right _ (by positivity); linarith
    _ = 2 * (1 - ε) / ε ^ 2 * Real.exp (-2 * x) := by ring

/-- `|𝒬| = 4(1-v)/v⁴ ≤ 4(1-ε)ε⁻⁴ e^{-2ρ}` under the same hypotheses. -/
theorem potential_exp_bound {ε v x : ℝ} (hε : 0 < ε) (hεv : ε ≤ v) (hv1 : v < 1)
    (h : 1 - v ≤ (1 - ε) * Real.exp (-2 * x)) :
    4 * (1 - v) / v ^ 4 ≤ 4 * (1 - ε) / ε ^ 4 * Real.exp (-2 * x) := by
  have hv : 0 < v := lt_of_lt_of_le hε hεv
  have h4 : ε ^ 4 ≤ v ^ 4 := pow_le_pow_left₀ hε.le hεv 4
  calc 4 * (1 - v) / v ^ 4 ≤ 4 * (1 - v) / ε ^ 4 := by
        apply div_le_div_of_nonneg_left (by linarith) (by positivity) h4
    _ ≤ 4 * ((1 - ε) * Real.exp (-2 * x)) / ε ^ 4 := by
        apply div_le_div_of_nonneg_right _ (by positivity); linarith
    _ = 4 * (1 - ε) / ε ^ 4 * Real.exp (-2 * x) := by ring

/-- The constant in the coherent state value of the clock (Corollary 9.22(2)): with
`I = ∫_0^∞ k²|η̂|² dk` and `∫_ℝ k²|η̂|² dk = 2I = 2π‖η'‖²`, one has `ħ (2ħ)⁻¹ (2/π) I = ‖η'‖²`. -/
theorem coherent_clock_constant {ħ : ℝ} (hħ : ħ ≠ 0) (I J : ℝ) (hIJ : 2 * I = 2 * π * J) :
    ħ * (1 / (2 * ħ)) * (2 / π) * I = J := by
  have hπ : π ≠ 0 := Real.pi_ne_zero
  have hI : I = π * J := by linarith
  rw [hI]
  field_simp

end QuantGrav
