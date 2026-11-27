import Mathlib

/-!
# The clock near the corner (Section 9.4 of the paper)

In the variable `τ = -log(1 - v)` on an interval `(a, b)` of length `T`, the clock form and the
radiative form on one generator are compared with the forms `∫ (∂_τ f)²` and `∫ ∂_τ f h` of a chiral
field, whose symplectic eigenvalues on functions vanishing at both ends are `2πn/T`. This gives
`2πk/(T + 2πk γ_ε(T)) ≤ ν'_k ≤ 2πk/(T - 2 log T - 2πk)` and `T ν'_k → 2πk` (Theorem 9.7). Beyond
the cut, the Hamiltonian vector field of the clock form takes the value `2 m(F)/v` near the corner,
with `m(F) = ∫ F/v²` (Proposition 9.9). This file formalizes the elementary steps:

* `fourier_pairing_le`: `|∑_{n ≠ 0} aₙ bₙ / n| ≤ ‖a‖ ‖b‖`, the discrete core of the sharp inequality
  `|∫ F' H| ≤ (T/2π) ‖F'‖ ‖H'‖`;
* `volterra_exp`: `∫₀^τ e^{2πins/T} ds = (T/(2πin)) (e^{2πinτ/T} - 1)`, which diagonalizes the
  Volterra operator on functions of mean zero;
* `centered_sq_integral`: `∫₀^T (x - T/2)² dx = T³/12`;
* `W_sq_integral`: `∫₀^{1-ε} x/(1-x)² dx = 1/ε - 1 + log ε`, the constant `W_ε²`;
* `exp_moment_integral`, `exp_moment_le`: `∫_a^b e^{-τ}(τ - a) dτ = e^{-a} - e^{-b}(b - a + 1) ≤ e^{-a}`;
* `exp_tau_one`, `rho_lt_one`: the choice `τ₁ = a + 2 log T` and the bound of the perturbation by `1`;
* `model_ratio_sum`: on the test space, `σ₀(f, h) ≥ (T₁/(2πk)) 𝔠₀(f)`;
* `separation`: `T/(2πk) - T/(2π(k+1)) = T/(2πk(k+1))`;
* `tendsto_mul_div_add`, `tendsto_corner`: the squeeze that gives `T ν'_k → 2πk`;
* `corner_shift_ibp`: `∫_ε^1 ((1-s)/s) F' ds = ∫_ε^1 F/s² ds` for `F` vanishing at both ends;
* `sigma_add_swap`: `∫ (φ' χ + χ' φ) = φ(1) χ(1) - φ(ε) χ(ε)`, the corner term that makes the
  radiative form fail to be antisymmetric on data with corner values.
-/

namespace QuantGrav

open Finset Real Filter Topology intervalIntegral

/-- The discrete core of the sharp Wirtinger inequality: for Fourier coefficients indexed by
nonzero integers, `|∑ aₙ bₙ / n| ≤ (∑ aₙ²)^{1/2} (∑ bₙ²)^{1/2}` (proof of Theorem 9.7). -/
theorem fourier_pairing_le (s : Finset ℤ) (a b : ℤ → ℝ) (hs : ∀ n ∈ s, n ≠ 0) :
    |∑ n ∈ s, a n * b n / n| ≤
      Real.sqrt (∑ n ∈ s, a n ^ 2) * Real.sqrt (∑ n ∈ s, b n ^ 2) := by
  calc |∑ n ∈ s, a n * b n / n| ≤ ∑ n ∈ s, |a n * b n / n| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ n ∈ s, |a n| * |b n| := by
        apply Finset.sum_le_sum
        intro n hn
        have h1 : (1 : ℝ) ≤ |(n : ℝ)| := by
          have : (1 : ℤ) ≤ |n| := Int.one_le_abs (hs n hn)
          exact_mod_cast this
        rw [abs_div, abs_mul]
        exact div_le_self (mul_nonneg (abs_nonneg _) (abs_nonneg _)) h1
    _ ≤ Real.sqrt (∑ n ∈ s, |a n| ^ 2) * Real.sqrt (∑ n ∈ s, |b n| ^ 2) :=
        Real.sum_mul_le_sqrt_mul_sqrt s _ _
    _ = Real.sqrt (∑ n ∈ s, a n ^ 2) * Real.sqrt (∑ n ∈ s, b n ^ 2) := by
        simp only [sq_abs]

/-- The Volterra operator on an exponential of nonzero frequency:
`∫₀^τ e^{2πins/T} ds = (T/(2πin)) (e^{2πinτ/T} - 1)` (proof of Theorem 9.7). -/
theorem volterra_exp {T : ℝ} (hT : T ≠ 0) {n : ℤ} (hn : n ≠ 0) (τ : ℝ) :
    ∫ s in (0 : ℝ)..τ, Complex.exp (2 * π * Complex.I * n / T * s) =
      T / (2 * π * Complex.I * n) * (Complex.exp (2 * π * Complex.I * n / T * τ) - 1) := by
  have hc : (2 * π * Complex.I * n / T : ℂ) ≠ 0 := by
    have hpi : (π : ℂ) ≠ 0 := by exact_mod_cast Real.pi_ne_zero
    have hn' : (n : ℂ) ≠ 0 := by exact_mod_cast hn
    have hT' : (T : ℂ) ≠ 0 := by exact_mod_cast hT
    simp [hpi, hn', hT', Complex.I_ne_zero]
  rw [integral_exp_mul_complex hc]
  have hpi : (π : ℂ) ≠ 0 := by exact_mod_cast Real.pi_ne_zero
  have hn' : (n : ℂ) ≠ 0 := by exact_mod_cast hn
  have hT' : (T : ℂ) ≠ 0 := by exact_mod_cast hT
  simp only [Complex.ofReal_zero, mul_zero, Complex.exp_zero]
  field_simp

/-- `∫₀^T (x - T/2)² dx = T³/12`, the variance used for the mean components (proof of
Theorem 9.7). -/
theorem centered_sq_integral (T : ℝ) : ∫ x in (0 : ℝ)..T, (x - T / 2) ^ 2 = T ^ 3 / 12 := by
  rw [intervalIntegral.integral_comp_sub_right (fun x => x ^ 2) (T / 2), integral_pow]
  ring

/-- The constant `W_ε² = ∫_{-log(1-ε)}^∞ (e^τ - 1)^{-2} dτ`, after the substitution
`x = e^{-τ}`: `∫₀^{1-ε} x/(1-x)² dx = 1/ε - 1 + log ε` (Section 9.4). -/
theorem W_sq_integral {ε : ℝ} (h0 : 0 < ε) (h1 : ε < 1) :
    ∫ x in (0 : ℝ)..(1 - ε), x / (1 - x) ^ 2 = 1 / ε - 1 + Real.log ε := by
  have hle : (0 : ℝ) ≤ 1 - ε := by linarith
  have hpos : ∀ x ∈ Set.uIcc (0 : ℝ) (1 - ε), 0 < 1 - x := by
    intro x hx
    rw [Set.uIcc_of_le hle] at hx
    linarith [hx.2]
  have hderiv : ∀ x ∈ Set.uIcc (0 : ℝ) (1 - ε),
      HasDerivAt (fun x => (1 - x)⁻¹ + Real.log (1 - x)) (x / (1 - x) ^ 2) x := by
    intro x hx
    have hx' := hpos x hx
    have hne : (1 - x) ≠ 0 := ne_of_gt hx'
    have hsub : HasDerivAt (fun x : ℝ => 1 - x) (-1) x := by
      simpa using (hasDerivAt_id x).const_sub 1
    exact ((hsub.inv hne).add (hsub.log hne)).congr_deriv (by field_simp; ring)
  have hcont : ContinuousOn (fun x : ℝ => x / (1 - x) ^ 2) (Set.uIcc 0 (1 - ε)) := by
    apply ContinuousOn.div continuousOn_id
    · exact (continuousOn_const.sub continuousOn_id).pow 2
    · intro x hx; exact pow_ne_zero 2 (ne_of_gt (hpos x hx))
  rw [integral_eq_sub_of_hasDerivAt hderiv (hcont.intervalIntegrable)]
  have : (1 : ℝ) - (1 - ε) = ε := by ring
  simp only [this, sub_zero, Real.log_one, inv_one, add_zero]
  rw [one_div]
  ring

/-- `∫_a^b e^{-τ}(τ - a) dτ = e^{-a} - e^{-b}(b - a + 1)` (proof of Theorem 9.7). -/
theorem exp_moment_integral (a b : ℝ) :
    ∫ τ in a..b, Real.exp (-τ) * (τ - a) = Real.exp (-a) - Real.exp (-b) * (b - a + 1) := by
  have hderiv : ∀ x ∈ Set.uIcc a b,
      HasDerivAt (fun x => -(Real.exp (-x) * (x - a + 1))) (Real.exp (-x) * (x - a)) x := by
    intro x _
    have he : HasDerivAt (fun x => Real.exp (-x)) (-Real.exp (-x)) x := by
      simpa using (hasDerivAt_neg x).exp
    have hl : HasDerivAt (fun x => x - a + 1) 1 x := by
      simpa using ((hasDerivAt_id x).sub_const a).add_const 1
    exact (he.mul hl).neg.congr_deriv (by ring)
  rw [integral_eq_sub_of_hasDerivAt hderiv
    ((Continuous.intervalIntegrable (by fun_prop) a b))]
  ring

/-- The tail bound `∫_a^b e^{-τ}(τ - a) dτ ≤ e^{-a}` for `a ≤ b` (proof of Theorem 9.7). -/
theorem exp_moment_le {a b : ℝ} (hab : a ≤ b) :
    ∫ τ in a..b, Real.exp (-τ) * (τ - a) ≤ Real.exp (-a) := by
  rw [exp_moment_integral]
  have : 0 ≤ Real.exp (-b) * (b - a + 1) :=
    mul_nonneg (Real.exp_pos _).le (by linarith)
  linarith

/-- With `a = -log(1-ε)` and `τ₁ = a + 2 log T`, `e^{-τ₁} = (1-ε)/T²` (proof of Theorem 9.7). -/
theorem exp_tau_one {ε T : ℝ} (hε : ε < 1) (hT : 0 < T) :
    Real.exp (-(-Real.log (1 - ε) + 2 * Real.log T)) = (1 - ε) / T ^ 2 := by
  have h1 : 0 < 1 - ε := by linarith
  rw [show -(-Real.log (1 - ε) + 2 * Real.log T) = Real.log (1 - ε) - 2 * Real.log T by ring,
    Real.exp_sub, Real.exp_log h1, show 2 * Real.log T = Real.log (T ^ 2) by
      rw [Real.log_pow]; norm_num, Real.exp_log (by positivity)]

/-- The perturbation of the model forms on the test space is at most `1`:
`(1-ε) T⁻² (2T₁/π + T₁²/π²) < 1` for `0 ≤ ε`, `1 ≤ T` and `0 ≤ T₁ ≤ T` (proof of Theorem 9.7). -/
theorem rho_lt_one {ε T T₁ : ℝ} (hε : 0 ≤ ε) (hT : 1 ≤ T) (h0 : 0 ≤ T₁) (h1 : T₁ ≤ T) :
    (1 - ε) / T ^ 2 * (2 * T₁ / π + T₁ ^ 2 / π ^ 2) < 1 := by
  have hpi : 3 < π := Real.pi_gt_three
  have hTpos : 0 < T := by linarith
  have hA : 2 * T₁ / π ≤ 2 * T / 3 := by
    rw [div_le_div_iff₀ (by linarith) (by norm_num)]; nlinarith
  have hB : T₁ ^ 2 / π ^ 2 ≤ T ^ 2 / 9 := by
    rw [div_le_div_iff₀ (by positivity) (by norm_num)]
    have h2 : T₁ ^ 2 ≤ T ^ 2 := by nlinarith
    have hpi2 : (9 : ℝ) ≤ π ^ 2 := by nlinarith
    calc T₁ ^ 2 * 9 ≤ T ^ 2 * 9 := by nlinarith
      _ ≤ T ^ 2 * π ^ 2 := mul_le_mul_of_nonneg_left hpi2 (by positivity)
  have hsum : 2 * T₁ / π + T₁ ^ 2 / π ^ 2 ≤ 2 * T / 3 + T ^ 2 / 9 := by linarith
  have hfac : (1 - ε) / T ^ 2 ≤ 1 / T ^ 2 := by
    apply div_le_div_of_nonneg_right (by linarith) (by positivity)
  have hnn : 0 ≤ 2 * T₁ / π + T₁ ^ 2 / π ^ 2 := by positivity
  calc (1 - ε) / T ^ 2 * (2 * T₁ / π + T₁ ^ 2 / π ^ 2)
      ≤ 1 / T ^ 2 * (2 * T / 3 + T ^ 2 / 9) := by
        apply mul_le_mul hfac hsum hnn (by positivity)
    _ = 2 / (3 * T) + 1 / 9 := by field_simp
    _ < 1 := by
        have : 2 / (3 * T) ≤ 2 / 3 := by
          rw [div_le_div_iff₀ (by positivity) (by norm_num)]; nlinarith
        linarith

/-- On the test space spanned by the model eigenfunctions with `1 ≤ n ≤ k`, where
`σ₀(f, h) = ∑ πn qₙ` and `𝔠₀(f) = ∑ (2π²n²/T₁) qₙ` with `qₙ = aₙ² + bₙ² ≥ 0`, one has
`σ₀(f, h) ≥ (T₁/(2πk)) 𝔠₀(f)` (proof of Theorem 9.7). -/
theorem model_ratio_sum {T₁ : ℝ} (hT : 0 < T₁) (k : ℕ) (hk : 0 < k) (q : ℕ → ℝ)
    (hq : ∀ n, 0 ≤ q n) :
    T₁ / (2 * π * k) * ∑ n ∈ Icc 1 k, (2 * π ^ 2 * n ^ 2 / T₁) * q n ≤
      ∑ n ∈ Icc 1 k, π * n * q n := by
  rw [Finset.mul_sum]
  apply Finset.sum_le_sum
  intro n hn
  rw [Finset.mem_Icc] at hn
  have hk' : (0 : ℝ) < k := by exact_mod_cast hk
  have hn1 : (1 : ℝ) ≤ n := by exact_mod_cast hn.1
  have hnk : (n : ℝ) ≤ k := by exact_mod_cast hn.2
  have hpi : 0 < π := Real.pi_pos
  have key : T₁ / (2 * π * k) * (2 * π ^ 2 * n ^ 2 / T₁) = π * n * (n / k) := by
    field_simp
  rw [← mul_assoc, key]
  have hfrac : (n : ℝ) / k ≤ 1 := by rw [div_le_one hk']; exact hnk
  have hpn : 0 ≤ π * n := by positivity
  calc π * n * (n / k) * q n ≤ π * n * 1 * q n := by
        apply mul_le_mul_of_nonneg_right _ (hq n)
        exact mul_le_mul_of_nonneg_left hfrac hpn
    _ = π * n * q n := by ring

/-- The separation of consecutive model levels:
`T/(2πk) - T/(2π(k+1)) = T/(2πk(k+1))` (proof of Theorem 9.7). -/
theorem separation (T : ℝ) {k : ℝ} (hk : 0 < k) :
    T / (2 * π * k) - T / (2 * π * (k + 1)) = T / (2 * π * k * (k + 1)) := by
  have hpi : 0 < π := Real.pi_pos
  field_simp
  ring

/-- If `g(T)/T → 0`, then `T · c/(T + g(T)) → c` as `T → ∞`. -/
theorem tendsto_mul_div_add (c : ℝ) {g : ℝ → ℝ} (hg : Tendsto (fun T => g T / T) atTop (𝓝 0)) :
    Tendsto (fun T => T * (c / (T + g T))) atTop (𝓝 c) := by
  have h1 : Tendsto (fun T => c / (1 + g T / T)) atTop (𝓝 c) := by
    have := (tendsto_const_nhds (x := (1 : ℝ))).add hg
    simp only [add_zero] at this
    have h := (tendsto_const_nhds (x := c)).div this one_ne_zero
    rw [div_one] at h
    exact h
  apply h1.congr'
  filter_upwards [eventually_gt_atTop 0] with T hT
  field_simp

/-- The squeeze of Theorem 9.7: if `2πk/(T + 2πk γ(T)) ≤ ν(T) ≤ 2πk/(T - 2 log T - 2πk)` for large
`T` and `γ(T)/T → 0`, then `T ν(T) → 2πk`. -/
theorem tendsto_corner (k : ℝ) {γ ν : ℝ → ℝ} (hγ : Tendsto (fun T => γ T / T) atTop (𝓝 0))
    (hlow : ∀ᶠ T in atTop, 2 * π * k / (T + 2 * π * k * γ T) ≤ ν T)
    (hup : ∀ᶠ T in atTop, ν T ≤ 2 * π * k / (T - 2 * Real.log T - 2 * π * k)) :
    Tendsto (fun T => T * ν T) atTop (𝓝 (2 * π * k)) := by
  have hlog : Tendsto (fun T => Real.log T / T) atTop (𝓝 0) := by
    simpa using Real.tendsto_pow_log_div_mul_add_atTop 1 0 1 one_ne_zero
  have hA : Tendsto (fun T => T * (2 * π * k / (T + 2 * π * k * γ T))) atTop (𝓝 (2 * π * k)) := by
    apply tendsto_mul_div_add
    have := hγ.const_mul (2 * π * k)
    simp only [mul_zero] at this
    refine this.congr' (Eventually.of_forall fun T => ?_)
    ring
  have hB : Tendsto (fun T => T * (2 * π * k / (T + (-(2 * Real.log T) - 2 * π * k))))
      atTop (𝓝 (2 * π * k)) := by
    apply tendsto_mul_div_add
    have h2 : Tendsto (fun T : ℝ => (2 * π * k) / T) atTop (𝓝 0) :=
      tendsto_const_nhds.div_atTop tendsto_id
    have := (hlog.const_mul (-2)).sub h2
    simp only [mul_zero, sub_zero] at this
    refine this.congr' ?_
    filter_upwards [eventually_gt_atTop 0] with T hT
    field_simp
  apply tendsto_of_tendsto_of_tendsto_of_le_of_le' hA hB
  · filter_upwards [hlow, eventually_gt_atTop 0] with T h hT
    exact mul_le_mul_of_nonneg_left h hT.le
  · filter_upwards [hup, eventually_gt_atTop 0] with T h hT
    have : T - 2 * Real.log T - 2 * π * k = T + (-(2 * Real.log T) - 2 * π * k) := by ring
    rw [this] at h
    exact mul_le_mul_of_nonneg_left h hT.le

/-- Integration by parts behind `m(F)`: if `F` vanishes at `ε > 0` and at `1`, then
`∫_ε^1 ((1-s)/s) F'(s) ds = ∫_ε^1 F(s)/s² ds` (Proposition 9.9). -/
theorem corner_shift_ibp {ε : ℝ} (hε : 0 < ε) (hε1 : ε ≤ 1) {F F' : ℝ → ℝ}
    (hF : ∀ x ∈ Set.uIcc ε 1, HasDerivAt F (F' x) x) (hF' : IntervalIntegrable F' MeasureTheory.volume ε 1)
    (hFε : F ε = 0) (hF1 : F 1 = 0) :
    ∫ x in ε..1, (1 - x) / x * F' x = ∫ x in ε..1, F x / x ^ 2 := by
  have hpos : ∀ x ∈ Set.uIcc ε 1, 0 < x := by
    intro x hx
    rw [Set.uIcc_of_le hε1] at hx
    linarith [hx.1]
  have hu : ∀ x ∈ Set.uIcc ε 1, HasDerivAt (fun x => (1 - x) / x) (-1 / x ^ 2) x := by
    intro x hx
    have hx0 : x ≠ 0 := ne_of_gt (hpos x hx)
    have h1 : HasDerivAt (fun x : ℝ => 1 - x) (-1) x := by
      simpa using (hasDerivAt_id x).const_sub 1
    exact (h1.div (hasDerivAt_id x) hx0).congr_deriv (by simp only [id]; field_simp; ring)
  have hu' : IntervalIntegrable (fun x => -1 / x ^ 2) MeasureTheory.volume ε 1 := by
    apply ContinuousOn.intervalIntegrable
    apply ContinuousOn.div continuousOn_const (continuousOn_id.pow 2)
    intro x hx; exact pow_ne_zero 2 (ne_of_gt (hpos x hx))
  rw [integral_mul_deriv_eq_deriv_mul hu hF hu' hF', hF1, hFε]
  simp only [mul_zero, sub_zero, zero_sub]
  rw [← intervalIntegral.integral_neg]
  congr 1
  ext x
  ring

/-- The radiative form `σ₁(f, g) = ∫ (vf)'(vg) dv` is antisymmetric only up to a corner term:
with `φ = vf`, `χ = vg`, `∫_ε^1 (φ' χ + χ' φ) = φ(1) χ(1) - φ(ε) χ(ε)` (Proposition 9.9 and
Remark 9.10). -/
theorem sigma_add_swap {ε : ℝ} {φ φ' χ χ' : ℝ → ℝ}
    (hφ : ∀ x ∈ Set.uIcc ε 1, HasDerivAt φ (φ' x) x) (hχ : ∀ x ∈ Set.uIcc ε 1, HasDerivAt χ (χ' x) x)
    (hφ' : IntervalIntegrable φ' MeasureTheory.volume ε 1)
    (hχ' : IntervalIntegrable χ' MeasureTheory.volume ε 1) :
    ∫ x in ε..1, (φ' x * χ x + χ' x * φ x) = φ 1 * χ 1 - φ ε * χ ε := by
  rw [← integral_deriv_mul_eq_sub hφ hχ hφ' hχ']
  congr 1
  ext x
  ring

end QuantGrav
