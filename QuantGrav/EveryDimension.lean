import Mathlib
import QuantGrav.AreaLaw
import QuantGrav.ExactClock

/-!
# Every dimension: Cartan sector, gap, count and area law

Finite and algebraic steps of Sections 3 to 9 of *Quantization of Gravity in Every Dimension*
in a spacetime of dimension `D = d + 2`.

* Lemma 4.1, Definition 4.2: a traceless diagonal generator exponentiates to a unimodular
  matrix, and diagonal matrices commute (a maximal flat is abelian).
* Proposition 3.4, Theorem 4.4, Corollary 4.5: the radiative form
  `σ(X,Y) = ∫ v^{d/2} ∂_v(v^{d/2} X) Y dv` is antisymmetric up to the boundary term
  `v^d X Y`, and in `t = log v` it is the form of a chiral field.
* Lemma 5.2, Proposition 5.5: `f(λ) = log λ + 1/λ - 1 ≥ (1-λ)²/2`, and the gap bound
  `ν ≥ π ε^{d/2} (1-λ)/(1-ε)` in every dimension.
* Theorem 7.4, Corollary 7.9: the uniform Fibonacci count with the budget
  `B = d(ℓ a e^{-H} - A)/(4π ħ G ν)` and the logarithmic area law `log N ≤ log φ (1 + B)`.
* Corollary 8.2: the area law lies below the Bekenstein–Hawking value for large corners exactly
  when `β log φ < 1/4`.
* Lemmas 9.4, 9.5, Theorem 9.6: the round corner area `A_ℓ = Ω_d (ℓ/(1-ε))^d`, the corner
  count `∑_{A(κ) ≤ x} m(κ) ≤ e^{s x} Z(s)^n`, and the decay of the partition function, and the
  constant `β°_d ≤ e d (1-ε)/(4π² ε^{d/2})`.
-/

namespace QuantGrav

open Real Finset

/-! ## The Cartan sector -/

/-- Lemma 4.1: the exponential of a traceless diagonal generator is unimodular. -/
theorem det_exp_traceless_diagonal {d : ℕ} (x : Fin d → ℝ) (hx : ∑ i, x i = 0) :
    (Matrix.diagonal fun i => exp (x i)).det = 1 := by
  rw [Matrix.det_diagonal, ← Real.exp_sum, hx, Real.exp_zero]

/-- Lemma 4.1: diagonal matrices commute, so a maximal flat is abelian. -/
theorem diagonal_commute {d : ℕ} (x y : Fin d → ℝ) :
    Matrix.diagonal x * Matrix.diagonal y = Matrix.diagonal y * Matrix.diagonal x := by
  rw [Matrix.diagonal_mul_diagonal, Matrix.diagonal_mul_diagonal]
  congr 1
  funext i
  ring

/-- Definition 4.2: the exponential of a diagonal generator is the diagonal matrix of
exponentials, and the exponentials of two generators multiply by adding the generators. -/
theorem diagonal_exp_mul {d : ℕ} (x y : Fin d → ℝ) :
    Matrix.diagonal (fun i => exp (x i)) * Matrix.diagonal (fun i => exp (y i)) =
      Matrix.diagonal fun i => exp (x i + y i) := by
  rw [Matrix.diagonal_mul_diagonal]
  congr 1
  funext i
  rw [Real.exp_add]

/-! ## The radiative symplectic form -/

/-- Proposition 3.4: with `F = v^{d/2} X` and `G = v^{d/2} Y`, the density of
`σ(X,Y) + σ(Y,X)` is the derivative of the boundary term `F G = v^d X Y`. -/
theorem symp_density_sum {F G : ℝ → ℝ} {F' G' v : ℝ} (hF : HasDerivAt F F' v)
    (hG : HasDerivAt G G' v) :
    HasDerivAt (fun w => F w * G w) (F' * G v + F v * G') v :=
  hF.mul hG

/-- Proposition 3.4: the boundary term is `v^d X Y`. -/
theorem boundary_term {d : ℕ} {v X Y : ℝ} (hv : 0 ≤ v) :
    (v ^ ((d : ℝ) / 2) * X) * (v ^ ((d : ℝ) / 2) * Y) = v ^ d * X * Y := by
  have h : v ^ ((d : ℝ) / 2) * v ^ ((d : ℝ) / 2) = v ^ d := by
    rw [← sq, ← Real.rpow_natCast (v ^ ((d : ℝ) / 2)) 2, ← Real.rpow_mul hv]
    rw [show (d : ℝ) / 2 * ((2 : ℕ) : ℝ) = (d : ℝ) by push_cast; ring, Real.rpow_natCast]
  calc _ = (v ^ ((d : ℝ) / 2) * v ^ ((d : ℝ) / 2)) * X * Y := by ring
    _ = _ := by rw [h]

/-- Theorem 4.4: integrated over a generator, `σ(X,Y) + σ(Y,X)` is the boundary term,
`∫_a^b (F' G + F G') = F(b) G(b) - F(a) G(a)`. -/
theorem symp_antisymm_boundary {F G F' G' : ℝ → ℝ} {a b : ℝ}
    (hF : ∀ x ∈ Set.uIcc a b, HasDerivAt F (F' x) x)
    (hG : ∀ x ∈ Set.uIcc a b, HasDerivAt G (G' x) x)
    (hF' : IntervalIntegrable F' MeasureTheory.volume a b)
    (hG' : IntervalIntegrable G' MeasureTheory.volume a b) :
    ∫ x in a..b, (F' x * G x + F x * G' x) = F b * G b - F a * G a :=
  intervalIntegral.integral_deriv_mul_eq_sub hF hG hF' hG'

/-- Theorem 4.4: for profiles vanishing at both ends of the generator the form is
antisymmetric, `∫ F' G = - ∫ G' F`. -/
theorem symp_antisymm {F G F' G' : ℝ → ℝ} {a b : ℝ}
    (hF : ∀ x ∈ Set.uIcc a b, HasDerivAt F (F' x) x)
    (hG : ∀ x ∈ Set.uIcc a b, HasDerivAt G (G' x) x)
    (hF' : IntervalIntegrable F' MeasureTheory.volume a b)
    (hG' : IntervalIntegrable G' MeasureTheory.volume a b)
    (hFG : IntervalIntegrable (fun x => F' x * G x) MeasureTheory.volume a b)
    (hGF : IntervalIntegrable (fun x => G' x * F x) MeasureTheory.volume a b)
    (ha : F a = 0) (hb : F b = 0) :
    ∫ x in a..b, F' x * G x = -∫ x in a..b, G' x * F x := by
  have h := symp_antisymm_boundary hF hG hF' hG'
  rw [ha, hb] at h
  have hsplit : ∫ x in a..b, (F' x * G x + F x * G' x) =
      (∫ x in a..b, F' x * G x) + ∫ x in a..b, G' x * F x := by
    rw [← intervalIntegral.integral_add hFG hGF]
    congr 1
    funext x
    ring
  rw [hsplit] at h
  linarith

/-- Corollary 4.5: in the variable `t = log v` the profile `F(e^t)` has derivative
`e^t F'(e^t)`, so `∂_v F dv = ∂_t (F ∘ exp) dt`. -/
theorem chiral_derivative {F : ℝ → ℝ} {F' t : ℝ} (hF : HasDerivAt F F' (exp t)) :
    HasDerivAt (fun s => F (exp s)) (F' * exp t) t :=
  hF.comp t (Real.hasDerivAt_exp t)

/-- Corollary 4.5: the change of variables `v = e^t` turns `∫_a^b g(v) dv` into
`∫_{log a}^{log b} g(e^t) e^t dt`. -/
theorem chiral_change {g : ℝ → ℝ} (hg : Continuous g) {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    ∫ t in log a..log b, g (exp t) * exp t = ∫ v in a..b, g v := by
  have h := intervalIntegral.integral_comp_mul_deriv (a := log a) (b := log b)
    (f := exp) (f' := exp) (g := g) (fun x _ => Real.hasDerivAt_exp x)
    Real.continuous_exp.continuousOn hg
  simpa [Function.comp, Real.exp_log ha, Real.exp_log hb] using h

/-! ## The gap in every dimension -/

/-- Lemma 5.2: `f(λ) = log λ + 1/λ - 1 ≥ (1-λ)²/2` for `0 < λ ≤ 1`. -/
theorem f_lambda_ge {l : ℝ} (hl : 0 < l) (hl1 : l ≤ 1) :
    (1 - l) ^ 2 / 2 ≤ log l + 1 / l - 1 := by
  -- `g(x) = log x + 1/x - 1 - (1-x)²/2` is antitone on `(0, 1]` and vanishes at `1`.
  set g : ℝ → ℝ := fun x => log x + x⁻¹ - 1 - (1 - x) ^ 2 / 2 with hg
  have hderiv : ∀ x ∈ Set.Ioi (0 : ℝ), HasDerivAt g (x⁻¹ - (x ^ 2)⁻¹ + (1 - x)) x := by
    intro x hx
    have hx0 : x ≠ 0 := (Set.mem_Ioi.mp hx).ne'
    have h1 := Real.hasDerivAt_log hx0
    have h2 := hasDerivAt_inv hx0
    have h3 := (((hasDerivAt_id x).const_sub 1).pow 2).div_const 2
    have := ((h1.add h2).sub_const 1).sub h3
    exact this.congr_deriv (by simp; ring)
  have hanti : AntitoneOn g (Set.Ioc 0 1) := by
    have hconv : Convex ℝ (Set.Ioc (0 : ℝ) 1) := convex_Ioc 0 1
    refine antitoneOn_of_deriv_nonpos hconv ?_ ?_ ?_
    · intro x hx
      exact (hderiv x hx.1).continuousAt.continuousWithinAt
    · intro x hx
      rw [interior_Ioc] at hx
      exact (hderiv x hx.1).differentiableAt.differentiableWithinAt
    · intro x hx
      rw [interior_Ioc] at hx
      rw [(hderiv x hx.1).deriv]
      have hx0 : 0 < x := hx.1
      have hx1 : x < 1 := hx.2
      have : x⁻¹ - (x ^ 2)⁻¹ + (1 - x) = (1 - x) * (1 - (x ^ 2)⁻¹) := by
        field_simp
        ring
      rw [this]
      apply mul_nonpos_of_nonneg_of_nonpos (by linarith)
      have : 1 ≤ (x ^ 2)⁻¹ := by
        rw [one_le_inv₀ (by positivity)]
        nlinarith
      linarith
  have h1 : g 1 = 0 := by simp [hg]
  have := hanti ⟨hl, hl1⟩ ⟨one_pos, le_rfl⟩ hl1
  rw [h1] at this
  simp only [hg] at this
  rw [one_div]
  linarith

/-- Proposition 5.5(2),(3): from `ρ^∞ ≤ (1-ε)/(2(1-λ))` the gap bound
`ν ≥ π ε^{d/2}/(2ρ^∞)` gives `ν ≥ π ε^{d/2}(1-λ)/(1-ε)` in every dimension. -/
theorem gap_bound_dim {e ε l ρ ν : ℝ} (he : 0 ≤ e) (hε : ε < 1) (hl : l < 1) (hρ : 0 < ρ)
    (hρle : ρ ≤ (1 - ε) / (2 * (1 - l))) (hν : π * e / (2 * ρ) ≤ ν) :
    π * e * (1 - l) / (1 - ε) ≤ ν := by
  have h1 : 0 < 1 - ε := sub_pos.mpr hε
  have h2 : 0 < 1 - l := sub_pos.mpr hl
  refine le_trans ?_ hν
  rw [div_le_div_iff₀ h1 (by positivity)]
  have : 2 * ρ * (1 - l) ≤ 1 - ε := by
    rw [le_div_iff₀ (by positivity)] at hρle
    linarith
  have hpe : 0 ≤ π * e := by positivity
  nlinarith

/-- Lemma 5.2 at `λ = 1/2`: `e^{f(1/2)} = e/2`. -/
theorem exp_f_half : exp (log (1 / 2) + 1 / (1 / 2) - 1) = exp 1 / 2 := by
  rw [show log (1 / 2) + 1 / (1 / 2) - 1 = log (1 / 2) + 1 by ring, Real.exp_add,
    Real.exp_log (by norm_num)]
  ring

/-- Section 9 (the constant `β°_d`): at `λ = 1/2`, with `ν ≥ π ε^{d/2}/(2(1-ε))`,
`(d/4π) e^{f(1/2)}/ν ≤ e d (1-ε)/(4π² ε^{d/2})`. -/
theorem beta_circ_le {d e ε ν : ℝ} (hd : 0 ≤ d) (he : 0 < e) (hε : ε < 1)
    (hν : π * e * (1 / 2) / (1 - ε) ≤ ν) :
    d / (4 * π) * (exp 1 / 2) / ν ≤ exp 1 * d * (1 - ε) / (4 * π ^ 2 * e) := by
  have h1 : 0 < 1 - ε := sub_pos.mpr hε
  have hν0 : 0 < ν := lt_of_lt_of_le (by positivity) hν
  have hrhs : d / (4 * π) * (exp 1 / 2) / (π * e * (1 / 2) / (1 - ε)) =
      exp 1 * d * (1 - ε) / (4 * π ^ 2 * e) := by
    field_simp
  rw [← hrhs]
  apply div_le_div_of_nonneg_left (by positivity) (by positivity) hν

/-! ## The count and the area law in dimension `d` -/

/-- Theorem 7.4(1), Theorem C: states of the quantized minorant
`e^H a⁻¹ (A + (4πG/d) ∑ ħ νₖ (2nₖ+1))` below the clock bound `ℓ` number at most
`fib (⌊B⌋ + 2) - 1` with `B = d(ℓ a e^{-H} - A)/(4π ħ G ν_p)`, whatever the number of modes. -/
theorem count_dim {N : ℕ} (hN : 1 ≤ N) (ν : Fin N → ℝ) {νp ħ G d a A H ℓ : ℝ} (hνp : 0 < νp)
    (hħ : 0 < ħ) (hG : 0 < G) (hd : 0 < d) (ha : 0 < a) (hν : ∀ k, νp ≤ ν k) :
    {n : Fin N → ℕ | exp H / a * (A + 4 * π * G / d * ∑ k, ħ * ν k * (2 * (n k : ℝ) + 1)) ≤ ℓ}.ncard
      ≤ Nat.fib (⌊d * (ℓ * a * exp (-H) - A) / (4 * π * ħ * G * νp)⌋₊ + 2) - 1 := by
  set Λ := d * (ℓ * a * exp (-H) - A) / (4 * π * G) with hΛ
  have hset : {n : Fin N → ℕ |
      exp H / a * (A + 4 * π * G / d * ∑ k, ħ * ν k * (2 * (n k : ℝ) + 1)) ≤ ℓ} =
      {n : Fin N → ℕ | ∑ k, ħ * ν k * (2 * (n k : ℝ) + 1) ≤ Λ} := by
    ext n
    simp only [Set.mem_ofPred_eq]
    set S := ∑ k, ħ * ν k * (2 * (n k : ℝ) + 1)
    have heH : 0 < exp H / a := by positivity
    have hc_eq : ℓ / (exp H / a) = ℓ * a * exp (-H) := by
      rw [Real.exp_neg]; field_simp
    have hK : 4 * π * G / d * S = S * (4 * π * G) / d := by ring
    have h4 : 0 < 4 * π * G := by positivity
    constructor
    · intro h
      have h1 : A + 4 * π * G / d * S ≤ ℓ * a * exp (-H) := by
        rw [← hc_eq, le_div_iff₀' heH]; exact h
      rw [hK] at h1
      rw [hΛ, le_div_iff₀ h4]
      have h2 : S * (4 * π * G) / d ≤ ℓ * a * exp (-H) - A := by linarith
      rw [div_le_iff₀ hd] at h2
      linarith
    · intro h
      rw [hΛ, le_div_iff₀ h4] at h
      have h1 : A + 4 * π * G / d * S ≤ ℓ * a * exp (-H) := by
        rw [hK]
        have h3 : S * (4 * π * G) / d ≤ ℓ * a * exp (-H) - A := by
          rw [div_le_iff₀ hd]; linarith
        linarith
      rw [← hc_eq, le_div_iff₀' heH] at h1
      exact h1
  rw [hset]
  have hB : Λ / (ħ * νp) = d * (ℓ * a * exp (-H) - A) / (4 * π * ħ * G * νp) := by
    rw [hΛ]; field_simp
  calc _ ≤ Nat.fib (⌊Λ / (ħ * νp)⌋₊ + 2) - 1 := count_all_radiation hN ν hνp hħ hν
    _ = _ := by rw [hB]

/-- Corollary 7.9: a count `N ≥ 1` with `N ≤ fib (⌊B⌋ + 2) - 1` satisfies
`log N ≤ log φ (1 + B)`. -/
theorem log_count_le {N : ℕ} {B : ℝ} (hB : 0 ≤ B) (hN : N ≤ Nat.fib (⌊B⌋₊ + 2) - 1) :
    log N ≤ log goldenRatio * (1 + B) := by
  rcases Nat.eq_zero_or_pos N with h0 | hpos
  · subst h0
    simp only [Nat.cast_zero, Real.log_zero]
    exact mul_nonneg (Real.log_nonneg one_lt_goldenRatio.le) (by linarith)
  have hNfib : (N : ℝ) ≤ (Nat.fib (⌊B⌋₊ + 1 + 1) : ℝ) := by
    have : N ≤ Nat.fib (⌊B⌋₊ + 2) := le_trans hN (Nat.sub_le _ _)
    exact_mod_cast this
  have hfib := fib_succ_le_goldenRatio_pow (⌊B⌋₊ + 1)
  have hφ : 1 ≤ goldenRatio := one_lt_goldenRatio.le
  have hpow : goldenRatio ^ (⌊B⌋₊ + 1) ≤ goldenRatio ^ (1 + B) := by
    rw [← Real.rpow_natCast]
    apply Real.rpow_le_rpow_of_exponent_le hφ
    push_cast
    linarith [Nat.floor_le hB]
  have hle : (N : ℝ) ≤ goldenRatio ^ (1 + B) := le_trans hNfib (le_trans hfib hpow)
  have hNpos : (0 : ℝ) < N := by exact_mod_cast hpos
  calc log N ≤ log (goldenRatio ^ (1 + B)) := Real.log_le_log hNpos hle
    _ = _ := by rw [Real.log_rpow goldenRatio_pos]; ring

/-- Corollary 7.9, Theorem C: with `B ≤ β A / l_P^d`, `log N ≤ log φ (1 + β A / l_P^d)`. -/
theorem area_law {N : ℕ} {B β A lPd : ℝ} (hB : 0 ≤ B) (hN : N ≤ Nat.fib (⌊B⌋₊ + 2) - 1)
    (hBle : B ≤ β * A / lPd) :
    log N ≤ log goldenRatio * (1 + β * A / lPd) := by
  refine le_trans (log_count_le hB hN) ?_
  apply mul_le_mul_of_nonneg_left (by linarith) (Real.log_nonneg one_lt_goldenRatio.le)

/-! ## Four dimensions -/

/-- Corollary 8.2: the area law `log φ (1 + β A)` (in Planck units) lies below the
Bekenstein–Hawking value `A/4` for all large corners exactly when `β log φ < 1/4`. -/
theorem below_bekenstein_hawking_iff (β : ℝ) :
    (∃ A₀ : ℝ, ∀ A ≥ A₀, log goldenRatio * (1 + β * A) < A / 4) ↔
      β * log goldenRatio < 1 / 4 := by
  have hl : 0 < log goldenRatio := Real.log_pos one_lt_goldenRatio
  constructor
  · rintro ⟨A₀, hA⟩
    by_contra hcon
    replace hcon := not_lt.mp hcon
    have h := hA (max A₀ 0) (le_max_left _ _)
    have h0 : 0 ≤ max A₀ 0 := le_max_right _ _
    have : max A₀ 0 / 4 ≤ β * log goldenRatio * max A₀ 0 := by
      have := mul_le_mul_of_nonneg_right hcon h0
      linarith
    nlinarith
  · intro h
    refine ⟨log goldenRatio / (1 / 4 - β * log goldenRatio) + 1, fun A hA => ?_⟩
    have hc : 0 < 1 / 4 - β * log goldenRatio := by linarith
    have hA' : log goldenRatio < (1 / 4 - β * log goldenRatio) * A := by
      have h1 : log goldenRatio / (1 / 4 - β * log goldenRatio) < A := by linarith
      rwa [div_lt_iff₀ hc, mul_comm] at h1
    nlinarith

/-! ## The corner -/

/-- Lemma 9.4: a round corner of radius `ϱ` has `A = Ω ϱ^d`, `a = Ω ϱ^{d-1}` and shear free
clock `(1-ε) A / a = (1-ε) ϱ`, so the clock `ℓ` fixes `A = Ω (ℓ/(1-ε))^d`. -/
theorem round_corner_clock {Ω ϱ ε : ℝ} {d : ℕ} (hΩ : 0 < Ω) (hϱ : 0 < ϱ) (hd : 1 ≤ d) :
    (1 - ε) * (Ω * ϱ ^ d) / (Ω * ϱ ^ (d - 1)) = (1 - ε) * ϱ := by
  obtain ⟨k, rfl⟩ : ∃ k, d = k + 1 := ⟨d - 1, by omega⟩
  simp only [Nat.add_sub_cancel]
  field_simp
  ring

/-- Lemma 9.4: the round corner area at clock `ℓ = (1-ε) ϱ`. -/
theorem round_corner_area {Ω ϱ ε : ℝ} {d : ℕ} (hε : ε < 1) :
    Ω * ((1 - ε) * ϱ / (1 - ε)) ^ d = Ω * ϱ ^ d := by
  have h : (1 - ε) ≠ 0 := (sub_pos.mpr hε).ne'
  rw [mul_div_cancel_left₀ ϱ h]

/-- Lemma 9.5: the indicator of `{A(κ) ≤ x}` is at most `e^{s(x - A(κ))}`, so
`∑_{A(κ) ≤ x} m(κ) ≤ e^{s x} ∑ m(κ) e^{-s A(κ)}`. -/
theorem corner_markov {ι : Type*} (S : Finset ι) (m Ar : ι → ℝ) (hm : ∀ i ∈ S, 0 ≤ m i)
    {s x : ℝ} (hs : 0 ≤ s) :
    ∑ i ∈ S with Ar i ≤ x, m i ≤ exp (s * x) * ∑ i ∈ S, m i * exp (-(s * Ar i)) := by
  rw [Finset.mul_sum, Finset.sum_filter]
  refine Finset.sum_le_sum fun i hi => ?_
  split_ifs with h
  · have : 1 ≤ exp (s * x) * exp (-(s * Ar i)) := by
      rw [← Real.exp_add]
      apply Real.one_le_exp
      nlinarith
    nlinarith [hm i hi]
  · have := hm i hi
    positivity

/-- Lemma 9.5: over `n` cells the weights multiply, `∑_κ ∏_j m(κ_j) e^{-s κ_j} = Z(s)^n`. -/
theorem corner_partition_pow {σ : Type*} [Fintype σ] [DecidableEq σ] (n : ℕ) (w : σ → ℝ) :
    ∑ κ : Fin n → σ, ∏ j, w (κ j) = (∑ x, w x) ^ n := by
  rw [show (∑ x, w x) ^ n = ∏ _j : Fin n, ∑ x, w x by simp, Finset.prod_univ_sum]
  simp [Fintype.piFinset_univ]

/-- Lemma 9.5: with areas at least `a₀`, `Z(s) ≤ e^{-(s-s₁) a₀} Z(s₁)` for `s ≥ s₁`, so the
partition function tends to zero and `Z(s₀) ≤ 1` for some `s₀`. -/
theorem partition_decay {ι : Type*} (S : Finset ι) (m σ : ι → ℝ) (hm : ∀ i ∈ S, 0 ≤ m i)
    {a₀ s s₁ : ℝ} (hσ : ∀ i ∈ S, a₀ ≤ σ i) (hs : s₁ ≤ s) :
    ∑ i ∈ S, m i * exp (-(s * σ i)) ≤ exp (-((s - s₁) * a₀)) * ∑ i ∈ S, m i * exp (-(s₁ * σ i)) := by
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum fun i hi => ?_
  have h1 : exp (-(s * σ i)) ≤ exp (-((s - s₁) * a₀)) * exp (-(s₁ * σ i)) := by
    rw [← Real.exp_add]
    apply Real.exp_le_exp.mpr
    have := hσ i hi
    nlinarith
  have := hm i hi
  nlinarith

end QuantGrav
