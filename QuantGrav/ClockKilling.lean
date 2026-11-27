import Mathlib

/-!
# The clock as a Killing energy (Section 9.6 of the paper)

On one generator the clock coordinate `ρ` satisfies `∂_ρ v = 𝔣(v) = 2(1 - v)/v`. With
`ϑ = ∂_ρ v / v = 2(1 - v)/v²` and `𝒬 = ∂_ρ² v / v = -4(1 - v)/v⁴`, the clock form becomes the flux of
the Killing energy of the waves `∂_s² 𝒴 = ∂_ρ² 𝒴 - 𝒬 𝒴` through a null ray of the static metric
`-𝔣 ds² + 𝔣⁻¹ dv² + v² dΩ²`, whose Killing horizon `v = 1` (the corner) has surface gravity `1`
(Lemma 9.17, Theorem 9.18). This file formalizes the elementary steps:

* `clockTime_hasDerivAt`, `killing_potential`: `d𝔣/dv = -2/v²` and `𝒬 = 𝔣' 𝔣 / v = -4(1 - v)/v⁴`;
* `theta_hasDerivAt`, `killing_riccati`: `∂_ρ ϑ + ϑ² = 𝒬`;
* `zeta_theta`: `ϑ = √2 𝒰ζ`;
* `log_hasDerivAt_theta`: `ϑ = ∂_ρ log v`;
* `clock_density_rho`: `(1 - v) v (∂_v X)² dv = (1/2) v² (∂_ρ X)² dρ`;
* `effective_wave_identity`: `v⁻¹ ∂_ρ(v² ∂_ρ X) = ∂_ρ² Y - 𝒬 Y` for `Y = vX`;
* `susy_square`: `(∂_ρ Y)² + 𝒬 Y² = (𝒟Y)² + ∂_ρ(ϑ Y²)` with `𝒟Y = ∂_ρ Y - ϑ Y`;
* `null_ray_flux`, `flux_amplitudes`: the Killing flux through a null ray and `j = (r₋² - r₊²)/4`;
* `horizon_surface_gravity`: `𝔣(1) = 0`, `𝔣'(1) = -2`, surface gravity `1`;
* `corner_approach_bound`: `1 - v ≤ (1 - ε) e^{-2ρ}`;
* `loss_bracket`, `amplitude_bracket`: the normalizations in the loss formula.
-/

namespace QuantGrav

open Real

/-- `d/dv (2(1 - v)/v) = -2/v²`. -/
theorem clockTime_hasDerivAt {v : ℝ} (hv : v ≠ 0) :
    HasDerivAt (fun x : ℝ => 2 * (1 - x) / x) (-2 / v ^ 2) v := by
  have h1 : HasDerivAt (fun x : ℝ => 2 * (1 - x)) (-2) v := by
    simpa using ((hasDerivAt_id v).const_sub 1).const_mul 2
  have h2 := h1.div (hasDerivAt_id v) hv
  have key : (-2 / v ^ 2) = (-2 * id v - 2 * (1 - v) * 1) / id v ^ 2 := by
    simp only [id]
    field_simp
    ring
  rw [key]
  exact h2

/-- The potential: `𝒬 = (d𝔣/dv) 𝔣 / v = -4(1 - v)/v⁴`. -/
theorem killing_potential {v : ℝ} (hv : v ≠ 0) :
    (-2 / v ^ 2) * (2 * (1 - v) / v) / v = -4 * (1 - v) / v ^ 4 := by
  field_simp
  ring

/-- `d/dv (2(1 - v)/v²) = -4/v³ + 2/v²`. -/
theorem theta_hasDerivAt {v : ℝ} (hv : v ≠ 0) :
    HasDerivAt (fun x : ℝ => 2 * (1 - x) / x ^ 2) (-4 / v ^ 3 + 2 / v ^ 2) v := by
  have h1 : HasDerivAt (fun x : ℝ => 2 * (1 - x)) (-2) v := by
    simpa using ((hasDerivAt_id v).const_sub 1).const_mul 2
  have h2 : HasDerivAt (fun x : ℝ => x ^ 2) (2 * v) v := by
    simpa using hasDerivAt_pow 2 v
  have h3 := h1.div h2 (pow_ne_zero 2 hv)
  have key : (-4 / v ^ 3 + 2 / v ^ 2) = (-2 * v ^ 2 - 2 * (1 - v) * (2 * v)) / (v ^ 2) ^ 2 := by
    field_simp
    ring
  rw [key]
  exact h3

/-- The Riccati identity `∂_ρ ϑ + ϑ² = 𝒬`, with `∂_ρ = 𝔣 ∂_v`. -/
theorem killing_riccati {v : ℝ} (hv : v ≠ 0) :
    (-4 / v ^ 3 + 2 / v ^ 2) * (2 * (1 - v) / v) + (2 * (1 - v) / v ^ 2) ^ 2
      = -4 * (1 - v) / v ^ 4 := by
  field_simp
  ring

/-- `√2 · 𝒰ζ = ϑ`: with `ζ = v^{-1/2}(1 - v)/v` and `𝒰ζ = (2/v)^{1/2} ζ`. -/
theorem zeta_theta {v : ℝ} (hv : 0 < v) :
    Real.sqrt 2 * (Real.sqrt (2 / v) * ((1 - v) / v / Real.sqrt v)) = 2 * (1 - v) / v ^ 2 := by
  have hs : Real.sqrt (2 / v) = Real.sqrt 2 / Real.sqrt v := Real.sqrt_div' 2 hv.le
  have hsv : Real.sqrt v ≠ 0 := (Real.sqrt_pos.mpr hv).ne'
  have h2 : Real.sqrt 2 * Real.sqrt 2 = 2 := Real.mul_self_sqrt (by norm_num)
  have hv2 : Real.sqrt v * Real.sqrt v = v := Real.mul_self_sqrt hv.le
  rw [hs]
  have e1 : Real.sqrt 2 * (Real.sqrt 2 / Real.sqrt v * ((1 - v) / v / Real.sqrt v))
      = (Real.sqrt 2 * Real.sqrt 2) * (1 - v) / (v * (Real.sqrt v * Real.sqrt v)) := by
    field_simp
  rw [e1, h2, hv2]
  field_simp

/-- `ϑ = ∂_ρ log v`, so `∫_0^∞ ϑ dρ = log(1/ε)`. -/
theorem log_hasDerivAt_theta {u : ℝ → ℝ} {u' r : ℝ} (hu : HasDerivAt u u' r) (hpos : 0 < u r) :
    HasDerivAt (fun x => Real.log (u x)) (u' / u r) r :=
  hu.log hpos.ne'

/-- The clock density in clock time: `(1/2) v² 𝔣 x² = (1 - v) v x²`. -/
theorem clock_density_rho {v : ℝ} (hv : v ≠ 0) (x : ℝ) :
    (1 / 2) * v ^ 2 * (2 * (1 - v) / v) * x ^ 2 = (1 - v) * v * x ^ 2 := by
  field_simp

/-- `v⁻¹ ∂_ρ(v² ∂_ρ X) = ∂_ρ² Y - (∂_ρ² v / v) Y` for `Y = vX`, written with
`v₁ = ∂_ρ v`, `v₂ = ∂_ρ² v`, `x₁ = ∂_ρ X`, `x₂ = ∂_ρ² X`. -/
theorem effective_wave_identity {v : ℝ} (hv : v ≠ 0) (v₁ v₂ x x₁ x₂ : ℝ) :
    (2 * v * v₁ * x₁ + v ^ 2 * x₂) / v = (v₂ * x + 2 * v₁ * x₁ + v * x₂) - (v₂ / v) * (v * x) := by
  field_simp
  ring

/-- `(∂_ρ Y)² + (∂_ρ ϑ + ϑ²) Y² = (∂_ρ Y - ϑ Y)² + ∂_ρ(ϑ Y²)`, pointwise, with
`∂_ρ(ϑ Y²) = ϑ₁ Y² + 2 ϑ Y ∂_ρ Y`. -/
theorem susy_square (p t t₁ y : ℝ) :
    (p - t * y) ^ 2 + (t₁ * y ^ 2 + 2 * t * y * p) = p ^ 2 + (t₁ + t ^ 2) * y ^ 2 := by
  ring

/-- On the null ray `s = s₀ + ρ`, `e - j = (1/2)((∂_s𝒴 + ∂_ρ𝒴)² + 𝒬 𝒴²)`. -/
theorem null_ray_flux (a b q y : ℝ) :
    (1 / 2) * (a ^ 2 + b ^ 2 + q * y ^ 2) + a * b = (1 / 2) * ((a + b) ^ 2 + q * y ^ 2) := by
  ring

/-- The flux `j = -∂_s𝒴 ∂_ρ𝒴` in terms of the null amplitudes `r_± = ∂_s𝒴 ± ∂_ρ𝒴`. -/
theorem flux_amplitudes (a b : ℝ) : -(a * b) = ((a - b) ^ 2 - (a + b) ^ 2) / 4 := by
  ring

/-- The horizon at the corner: `𝔣(1) = 0`, `𝔣'(1) = -2`, surface gravity `|𝔣'(1)|/2 = 1`. -/
theorem horizon_surface_gravity :
    HasDerivAt (fun x : ℝ => 2 * (1 - x) / x) (-2) 1 ∧ (2 * (1 - 1) / 1 : ℝ) = 0 ∧
      |(-2 : ℝ)| / 2 = 1 := by
  refine ⟨?_, by norm_num, by norm_num⟩
  simpa using clockTime_hasDerivAt (v := 1) one_ne_zero

/-- `2ρ = log((1 - ε)/(1 - v)) - (v - ε)` gives `1 - v ≤ (1 - ε) e^{-2ρ}`. -/
theorem corner_approach_bound {ε v : ℝ} (_hε : 0 < ε) (hεv : ε ≤ v) (hv : v < 1) :
    1 - v ≤ (1 - ε) * Real.exp (-(Real.log ((1 - ε) / (1 - v)) - (v - ε))) := by
  have h1 : 0 < 1 - v := by linarith
  have h2 : 0 < 1 - ε := by linarith
  have hexp : Real.exp (-(Real.log ((1 - ε) / (1 - v)) - (v - ε)))
      = (1 - v) / (1 - ε) * Real.exp (v - ε) := by
    rw [show -(Real.log ((1 - ε) / (1 - v)) - (v - ε))
        = Real.log ((1 - v) / (1 - ε)) + (v - ε) by
      rw [Real.log_div h2.ne' h1.ne', Real.log_div h1.ne' h2.ne']; ring]
    rw [Real.exp_add, Real.exp_log (div_pos h1 h2)]
  rw [hexp]
  have h3 : 1 ≤ Real.exp (v - ε) := Real.one_le_exp (by linarith)
  have : (1 - ε) * ((1 - v) / (1 - ε) * Real.exp (v - ε)) = (1 - v) * Real.exp (v - ε) := by
    field_simp
  rw [this]
  nlinarith

/-- `ε^{-1/2} ψ(a) = 2^{-1/2} φ(0)` when `ψ(a) = (ε/2)^{1/2} φ(0)`. -/
theorem loss_bracket {ε : ℝ} (hε : 0 < ε) (c : ℝ) :
    (Real.sqrt ε)⁻¹ * (Real.sqrt (ε / 2) * c) = c / Real.sqrt 2 := by
  have hs : Real.sqrt (ε / 2) = Real.sqrt ε / Real.sqrt 2 := Real.sqrt_div' ε (by norm_num)
  have hse : Real.sqrt ε ≠ 0 := (Real.sqrt_pos.mpr hε).ne'
  rw [hs]
  field_simp

/-- With `φ = 2^{-1/2} χ`: `2^{-1/2}(φ(0) - ⟨ϑ, φ⟩) = (χ(0) - ⟨ϑ, χ⟩)/2`. -/
theorem amplitude_bracket (c m : ℝ) :
    (1 / Real.sqrt 2) * (c / Real.sqrt 2 - m / Real.sqrt 2) = (c - m) / 2 := by
  have h2 : Real.sqrt 2 * Real.sqrt 2 = 2 := Real.mul_self_sqrt (by norm_num)
  have hs : Real.sqrt 2 ≠ 0 := by positivity
  field_simp
  rw [show Real.sqrt 2 ^ 2 = 2 by rw [sq]; exact h2]
  ring

end QuantGrav
