import Mathlib

/-!
# Quantum dynamics of the exact clock

Finite and algebraic steps of Section 7.4 of *Quantization of Gravity in Every Dimension*
(Lemma 7.6, Theorem 7.7, Corollary 7.8; Theorem D of the introduction).

* Lemma 7.6(1): completing the square in the coherent overlaps, and the real part
  `-(ξ² + η²)/(4ħ)` at the centre.
* Lemma 7.6(2): the phase of `W(Y) W(-ζ/ħ)`.
* Lemma 7.6(3): `‖a + b‖² ≤ (1+δ)‖a‖² + (1+δ⁻¹)‖b‖²`, and room for `δ` below `1/(2ħ)`.
* Equations (7.8), (7.9): the bounds `∑ w ≤ ∑ w e^Ξ ≤ e^K ∑ w` for the clock, the
  Cauchy–Schwarz inequality for positive semidefinite symmetric forms, and the bound on the
  derivative of the clock.
* Theorem 7.7(3): the derivative of the shifted symbol, the sign of the commutator, and the
  Heisenberg identity.
* Theorem 7.7(4): the Gaussian average is a probability measure.
* Corollary 7.8: the Planck threshold `2ħκ < 1` for modes on patches, and its form as a lower
  bound on the area of each patch.
-/

namespace QuantGrav

open Real Finset

/-! ## Lemma 7.6: coherent overlaps -/

/-- Lemma 7.6(1): completing the square,
`-((x-ξ)² + x²)/(2ħ) - iηx/ħ = -(x-w)²/ħ + w²/ħ - ξ²/(2ħ)` with `w = (ξ - iη)/2`. -/
theorem overlap_complete_square (x ξ η ħ : ℝ) (hħ : ħ ≠ 0) :
    (-(((x : ℂ) - ξ) ^ 2 + (x : ℂ) ^ 2) / (2 * ħ) - Complex.I * η * x / ħ) =
      -((x : ℂ) - (ξ - Complex.I * η) / 2) ^ 2 / ħ + ((ξ - Complex.I * η) / 2) ^ 2 / ħ
        - (ξ : ℂ) ^ 2 / (2 * ħ) := by
  have h : (ħ : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr hħ
  field_simp
  ring

/-- Lemma 7.6(1): at the centre the real part of the exponent is `-(ξ² + η²)/(4ħ)`. -/
theorem overlap_centre_re (ξ η ħ : ℝ) :
    (((ξ - Complex.I * η) / 2) ^ 2 / ħ - (ξ : ℂ) ^ 2 / (2 * ħ)).re = -(ξ ^ 2 + η ^ 2) / (4 * ħ) := by
  rcases eq_or_ne ħ 0 with h | h
  · subst h; simp
  have e : ((ξ - Complex.I * η) / 2) ^ 2 / ħ - (ξ : ℂ) ^ 2 / (2 * ħ) =
      ((-(ξ ^ 2 + η ^ 2) / (4 * ħ) : ℝ) : ℂ) + Complex.I * ((-(ξ * η) / (2 * ħ) : ℝ) : ℂ) := by
    have h' : (ħ : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr h
    push_cast
    field_simp
    ring_nf
    rw [Complex.I_sq]
    ring
  rw [e]
  simp only [Complex.add_re, Complex.mul_re, Complex.I_re, Complex.I_im, Complex.ofReal_re,
    Complex.ofReal_im]
  ring

/-- Lemma 7.6(2): `W(Y) W(-ζ/ħ) = e^{-iħσ(Y,-ζ/ħ)/2} W(-(ζ-ħY)/ħ)` has the phase
`e^{iσ(Y,ζ)/2}`, since `σ(Y, -ζ/ħ) = -σ(Y,ζ)/ħ`. -/
theorem weyl_shift_phase (s ħ : ℝ) (hħ : ħ ≠ 0) :
    -Complex.I * ħ * ((-s / ħ : ℝ) : ℂ) / 2 = Complex.I * s / 2 := by
  have h : (ħ : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr hħ
  push_cast
  field_simp

/-- Lemma 7.6(3): `‖a + b‖² ≤ (1+δ)‖a‖² + (1+δ⁻¹)‖b‖²` for `δ > 0`. -/
theorem norm_add_sq_le_weighted {E : Type*} [SeminormedAddCommGroup E] (a b : E) {δ : ℝ}
    (hδ : 0 < δ) : ‖a + b‖ ^ 2 ≤ (1 + δ) * ‖a‖ ^ 2 + (1 + δ⁻¹) * ‖b‖ ^ 2 := by
  have h1 : ‖a + b‖ ^ 2 ≤ (‖a‖ + ‖b‖) ^ 2 :=
    pow_le_pow_left₀ (norm_nonneg _) (norm_add_le a b) 2
  have h2 : 2 * ‖a‖ * ‖b‖ ≤ δ * ‖a‖ ^ 2 + δ⁻¹ * ‖b‖ ^ 2 := by
    have hd : 0 < δ⁻¹ := inv_pos.mpr hδ
    have key : 0 ≤ (δ * ‖a‖ - ‖b‖) ^ 2 := sq_nonneg _
    have : δ⁻¹ * (δ * ‖a‖ - ‖b‖) ^ 2 = δ * ‖a‖ ^ 2 - 2 * ‖a‖ * ‖b‖ + δ⁻¹ * ‖b‖ ^ 2 := by
      field_simp
      ring
    nlinarith [mul_nonneg hd.le key]
  nlinarith

/-- Lemma 7.6(3): if `c < 1/(2ħ)` there is `δ > 0` with `c(1+δ) < 1/(2ħ)`. -/
theorem exists_room {c ħ : ℝ} (hc : 0 ≤ c) (h : c < 1 / (2 * ħ)) :
    ∃ δ > 0, c * (1 + δ) < 1 / (2 * ħ) := by
  rcases eq_or_lt_of_le hc with h0 | hpos
  · refine ⟨1, one_pos, ?_⟩
    rw [← h0] at h ⊢
    linarith
  refine ⟨(1 / (2 * ħ) - c) / (2 * c), div_pos (by linarith) (by linarith), ?_⟩
  have : c * (1 + (1 / (2 * ħ) - c) / (2 * c)) = c + (1 / (2 * ħ) - c) / 2 := by
    field_simp
  rw [this]
  linarith

/-! ## Theorem 7.7: bounds for the clock -/

/-- Equation (7.8): if `0 ≤ Ξᵢ ≤ K` then `∑ wᵢ ≤ ∑ wᵢ e^{Ξᵢ} ≤ e^K ∑ wᵢ`; with
`∑ wᵢ = (1-ε)A/a` this is `(1-ε)A/a ≤ ū ≤ (1-ε)(A/a) e^{κμ}`. -/
theorem clock_exp_bounds {ι : Type*} (S : Finset ι) (w Ξ : ι → ℝ) (hw : ∀ i ∈ S, 0 ≤ w i)
    {K : ℝ} (hΞ : ∀ i ∈ S, 0 ≤ Ξ i) (hK : ∀ i ∈ S, Ξ i ≤ K) :
    ∑ i ∈ S, w i ≤ ∑ i ∈ S, w i * exp (Ξ i) ∧
      ∑ i ∈ S, w i * exp (Ξ i) ≤ exp K * ∑ i ∈ S, w i := by
  constructor
  · refine Finset.sum_le_sum fun i hi => ?_
    have := Real.one_le_exp (hΞ i hi)
    nlinarith [hw i hi]
  · rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun i hi => ?_
    have := Real.exp_le_exp.mpr (hK i hi)
    nlinarith [hw i hi]

/-- Theorem 7.7(1): `e^x ≥ 1 + x`, so the clock dominates the shear free value plus the
quadratic form `𝔮_Ξ`. -/
theorem exp_ge_one_add (x : ℝ) : 1 + x ≤ exp x := by
  linarith [Real.add_one_le_exp x]

/-- The Cauchy–Schwarz inequality for a positive semidefinite symmetric bilinear form,
`B(x,y)² ≤ B(x,x) B(y,y)`, used for `Ξ_y(v; Z, Y)` in (7.9). -/
theorem psd_cauchy_schwarz {V : Type*} [AddCommGroup V] [Module ℝ V]
    (B : LinearMap.BilinForm ℝ V) (hsymm : ∀ x y, B x y = B y x) (hpos : ∀ x, 0 ≤ B x x)
    (x y : V) : B x y ^ 2 ≤ B x x * B y y := by
  have hq : ∀ t : ℝ, 0 ≤ B y y * (t * t) + 2 * B x y * t + B x x := by
    intro t
    have e : B (x + t • y) (x + t • y) = B y y * (t * t) + 2 * B x y * t + B x x := by
      simp only [map_add, map_smul, LinearMap.add_apply, LinearMap.smul_apply, smul_eq_mul]
      rw [hsymm y x]
      ring
    rw [← e]
    exact hpos _
  have := discrim_le_zero hq
  unfold discrim at this
  nlinarith

/-- Equation (7.9): if `|bᵢ| ≤ √qᵢ √rᵢ` with `qᵢ ≤ κ μ_Z` and `rᵢ ≤ κ μ_Y`, then
`|∑ wᵢ eᵢ 2bᵢ| ≤ 2κ √μ_Z √μ_Y ∑ wᵢ eᵢ`; this is `|dū_Z(Y)| ≤ 2κ μ(Y)^{1/2} μ(Z)^{1/2} ū(Z)`. -/
theorem clock_derivative_bound {ι : Type*} (S : Finset ι) (w e b q r : ι → ℝ)
    (hw : ∀ i ∈ S, 0 ≤ w i) (he : ∀ i ∈ S, 0 ≤ e i) {κ μZ μY : ℝ} (hκ : 0 ≤ κ)
    (hb : ∀ i ∈ S, |b i| ≤ √(q i) * √(r i)) (hq : ∀ i ∈ S, q i ≤ κ * μZ)
    (hr : ∀ i ∈ S, r i ≤ κ * μY) :
    |∑ i ∈ S, w i * e i * (2 * b i)| ≤ 2 * κ * √μZ * √μY * ∑ i ∈ S, w i * e i := by
  refine le_trans (Finset.abs_sum_le_sum_abs _ _) ?_
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum fun i hi => ?_
  have hwe : 0 ≤ w i * e i := mul_nonneg (hw i hi) (he i hi)
  have h1 : √(q i) ≤ √κ * √μZ := by
    rw [← Real.sqrt_mul hκ]; exact Real.sqrt_le_sqrt (hq i hi)
  have h2 : √(r i) ≤ √κ * √μY := by
    rw [← Real.sqrt_mul hκ]; exact Real.sqrt_le_sqrt (hr i hi)
  have h3 : |b i| ≤ κ * √μZ * √μY := by
    calc |b i| ≤ √(q i) * √(r i) := hb i hi
      _ ≤ (√κ * √μZ) * (√κ * √μY) :=
          mul_le_mul h1 h2 (Real.sqrt_nonneg _) (by positivity)
      _ = (√κ * √κ) * √μZ * √μY := by ring
      _ = κ * √μZ * √μY := by rw [Real.mul_self_sqrt hκ]
  rw [abs_mul, abs_of_nonneg hwe, abs_mul, abs_two]
  nlinarith

/-! ## Theorem 7.7(3): the Heisenberg identity -/

/-- Theorem 7.7(3): the shifted symbol `s ↦ g(ζ - s ħ Y)` has derivative `-ħ dg_ζ(Y)` at
`s = 0`. -/
theorem shifted_symbol_deriv {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {g : E → ℝ} {g' : E →L[ℝ] ℝ} {ζ Y : E} (ħ : ℝ) (hg : HasFDerivAt g g' ζ) :
    HasDerivAt (fun s : ℝ => g (ζ - s • (ħ • Y))) (-(ħ * g' Y)) 0 := by
  have hline : HasDerivAt (fun s : ℝ => ζ - s • (ħ • Y)) (-(ħ • Y)) 0 := by
    have := ((hasDerivAt_id (0 : ℝ)).smul_const (ħ • Y)).const_sub ζ
    simpa using this
  have hg0 : HasFDerivAt g g' (ζ - (0 : ℝ) • (ħ • Y)) := by simpa using hg
  have := hg0.comp_hasDerivAt (0 : ℝ) hline
  rw [show -(ħ * g' Y) = g' (-(ħ • Y)) by simp]
  exact this

/-- Theorem 7.7(3): with `W(sY) = e^{isφ(Y)}`, the derivative of
`⟨W(sY)χ, Ĉ W(sY)ψ⟩` is `⟨iφχ, Ĉψ⟩ + ⟨Ĉχ, iφψ⟩ = i(⟨Ĉχ, φψ⟩ - ⟨φχ, Ĉψ⟩)`. -/
theorem commutator_sign {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℂ E]
    (φχ Cψ Cχ φψ : E) :
    inner ℂ (Complex.I • φχ) Cψ + inner ℂ Cχ (Complex.I • φψ) =
      Complex.I * (inner ℂ Cχ φψ - inner ℂ φχ Cψ) := by
  rw [inner_smul_left, inner_smul_right, Complex.conj_I]
  ring

/-- Theorem 7.7(3): comparing `F'(0) = ħ 𝔱_{ℓ_Y,ū}` with `F'(0) = i X` gives the Heisenberg
identity `(i/ħ) X = 𝔱_{ℓ_Y,ū}`. -/
theorem heisenberg_of_derivative {X t : ℂ} {ħ : ℝ} (hħ : ħ ≠ 0)
    (h : Complex.I * X = (ħ : ℂ) * t) : Complex.I / ħ * X = t := by
  have hħ' : (ħ : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr hħ
  rw [div_mul_eq_mul_div, h]
  field_simp

/-- Theorem 7.7(3): `4ħκ < 1` gives `2κ < 1/(2ħ)`, the exponent needed for `𝔱_{ū²}`. -/
theorem square_exponent {ħ κ : ℝ} (hħ : 0 < ħ) (h : 4 * ħ * κ < 1) : 2 * κ < 1 / (2 * ħ) := by
  rw [lt_div_iff₀ (by positivity)]
  linarith

/-! ## Theorem 7.7(4): the classical limit -/

/-- Theorem 7.7(4): the Gaussian average is normalized, `(2π)^{-1/2} ∫ e^{-x²/2} dx = 1`. -/
theorem gaussian_average_one : (√(2 * π))⁻¹ * ∫ x : ℝ, exp (-(1 / 2) * x ^ 2) = 1 := by
  rw [integral_gaussian]
  rw [show π / (1 / 2) = 2 * π by ring]
  have : 0 < √(2 * π) := Real.sqrt_pos.mpr (by positivity)
  field_simp

/-! ## Corollary 7.8: patches above the Planck area -/

/-- Corollary 7.8: if `κ ≤ (4πGκ₁/d) M` and `M < d/(8π κ₁ ħ G)`, then `2ħκ < 1`. -/
theorem patch_threshold {ħ G κ κ₁ d M : ℝ} (hħ : 0 < ħ) (hG : 0 < G) (hκ₁ : 0 < κ₁)
    (hd : 0 < d) (hκ : κ ≤ 4 * π * G * κ₁ / d * M) (hM : M < d / (8 * π * κ₁ * (ħ * G))) :
    2 * ħ * κ < 1 := by
  have h1 : 2 * ħ * κ ≤ 2 * ħ * (4 * π * G * κ₁ / d * M) :=
    mul_le_mul_of_nonneg_left hκ (by positivity)
  have h2 : 2 * ħ * (4 * π * G * κ₁ / d * M) = 8 * π * κ₁ * (ħ * G) * M / d := by
    field_simp; ring
  have h3 : 8 * π * κ₁ * (ħ * G) * M < d := by
    rw [lt_div_iff₀ (by positivity)] at hM
    linarith
  have h4 : 8 * π * κ₁ * (ħ * G) * M / d < 1 := by
    rw [div_lt_one hd]; exact h3
  linarith

/-- Corollary 7.8: for a mode close to the normalized indicator of a patch, `M = 1/A(P)`, and
the threshold reads `A(P) > (8πκ₁/d) l_P^d`. -/
theorem patch_area_iff {Ar κ₁ d lPd : ℝ} (hA : 0 < Ar) (hκ₁ : 0 < κ₁) (hd : 0 < d)
    (hl : 0 < lPd) :
    1 / Ar < d / (8 * π * κ₁ * lPd) ↔ 8 * π * κ₁ / d * lPd < Ar := by
  rw [div_lt_div_iff₀ hA (by positivity), div_mul_eq_mul_div, div_lt_iff₀ hd]
  constructor <;> intro h <;> linarith

end QuantGrav
