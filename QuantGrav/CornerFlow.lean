import Mathlib

/-!
# The clock flow on all radiation (Section 9.5 of the paper)

On one generator, in the variable `τ = -log(1 - v)` on `(a, ∞)`, `a = -log(1 - ε)`, the clock
vector field becomes `𝓛 = 𝓛₀ - 𝓜` with the transport `𝓛₀ ψ = (2/v) ψ' - ψ/(v(e^τ - 1))` and the
Volterra operator `𝓜 ψ = 2ζ ∫_a^τ ζψ`, `ζ = v^{-1/2} (e^τ - 1)^{-1}`. The paper proves that the
generator has index `-1` at the cap, so that the clock flow on all radiation is not a group, also with
the corner conformal metric as a variable, and that the clock flows before the cut converge to a
semigroup of isometries (Lemma 9.11, Theorems 9.12 and 9.14, Proposition 9.13). This file formalizes
the elementary steps:

* `exp_sub_one_pos`: `e^τ - 1 > 0` for `τ > 0`;
* `zeta_sq_hasDerivAt`, `zeta_sq_identity`, `zeta_sq_integral`, `zeta_tail_tendsto`,
  `zeta_norm_value`: `v^{-1}(e^τ - 1)^{-2} = e^τ (e^τ - 1)^{-3}` has the primitive
  `-(1/2)(e^τ - 1)^{-2}`, and `‖ζ‖² = (1 - ε)²/(2ε²)`;
* `inv_v_hasDerivAt`: `∂_τ (1/v) = -1/(v (e^τ - 1))`;
* `volterra_square`: `∫_a^b 2 f(x) ∫_a^x f = (∫_a^b f)²`, that is `⟨𝓜ψ, ψ⟩ = ⟨ζ, ψ⟩²`;
* `transport_energy`: `∫ ((ψ²)' u + ψ² u') = ψ² u |_a^b`, the boundary identity behind
  `⟨𝓛₀ψ, ψ⟩ = -ψ(a)²/ε`;
* `skew_boundary`: `-x²/ε - m² + 2 (x/√ε) m = -(x/√ε - m)²`, which vanishes on the domain of `𝓛_∞`;
* `cut_boundary`, `cut_conservation`: the boundary condition at the cut and the conservation of the
  clock form before the cut;
* `resolvent_orthogonality`: `∫_0^R e^{-λs} (λφ - φ') = φ(0) - e^{-λR} φ(R)`, the range of
  `λ - d/dρ` on functions vanishing at the cap;
* `corner_boundary_ibp`, `darboux_corner_coeff`: the boundary term `X(1)²/2` dropped in Theorem 4.3
  and the resulting term `K x(1)²/8` in the corner momentum;
* `zero_mode_pointwise`: the radiative form of `c/v` against `Y` is `-(c/2)(vY)'`;
* `clock_self_pairing`: `𝔠(F, 𝓑F) = -m(F)²`;
* `hamiltonian_corner_condition`: the Hamiltonian vector field on radiation crossing the cap exists
  exactly when `(1 - ε) X'(ε) = m(X)`.
-/

namespace QuantGrav

open Real Filter Topology intervalIntegral

/-- `e^τ - 1 > 0` for `τ > 0`, so that `ζ` and `(e^τ - 1)^{-1}` are defined on `(a, ∞)`. -/
theorem exp_sub_one_pos {τ : ℝ} (hτ : 0 < τ) : 0 < Real.exp τ - 1 := by
  have := Real.add_one_lt_exp (ne_of_gt hτ)
  linarith

/-- `∂_τ (-(1/2)(e^τ - 1)^{-2}) = e^τ (e^τ - 1)^{-3}` for `τ > 0` (proof of Lemma 9.11(2)). -/
theorem zeta_sq_hasDerivAt {τ : ℝ} (hτ : 0 < τ) :
    HasDerivAt (fun t => -(1 / 2) * ((Real.exp t - 1) * (Real.exp t - 1))⁻¹)
      (Real.exp τ / (Real.exp τ - 1) ^ 3) τ := by
  have hpos := exp_sub_one_pos hτ
  have hne' : Real.exp τ - 1 ≠ 0 := ne_of_gt hpos
  have h1 : HasDerivAt (fun t => Real.exp t - 1) (Real.exp τ) τ := by
    simpa using (Real.hasDerivAt_exp τ).sub_const 1
  have hne : (Real.exp τ - 1) * (Real.exp τ - 1) ≠ 0 := mul_ne_zero hne' hne'
  exact (((h1.mul h1).inv hne).const_mul (-(1 / 2) : ℝ)).congr_deriv
    (by simp only [Pi.mul_apply]; field_simp; ring)

/-- With `v = 1 - e^{-τ}`, `v^{-1} (e^τ - 1)^{-2} = e^τ (e^τ - 1)^{-3}` (Lemma 9.11(2)). -/
theorem zeta_sq_identity {τ : ℝ} (hτ : 0 < τ) :
    1 / (1 - Real.exp (-τ)) * (1 / (Real.exp τ - 1)) ^ 2 =
      Real.exp τ / (Real.exp τ - 1) ^ 3 := by
  have hpos := exp_sub_one_pos hτ
  have he : 0 < Real.exp τ := Real.exp_pos τ
  have hv : 1 - Real.exp (-τ) = (Real.exp τ - 1) / Real.exp τ := by
    rw [Real.exp_neg]; field_simp
  rw [hv]
  have hne : Real.exp τ - 1 ≠ 0 := ne_of_gt hpos
  field_simp

/-- `∫_a^b e^τ (e^τ - 1)^{-3} dτ = (1/2)(e^a - 1)^{-2} - (1/2)(e^b - 1)^{-2}` for `0 < a ≤ b`
(Lemma 9.11(2)). -/
theorem zeta_sq_integral {a b : ℝ} (ha : 0 < a) (hab : a ≤ b) :
    ∫ τ in a..b, Real.exp τ / (Real.exp τ - 1) ^ 3 =
      1 / 2 * ((Real.exp a - 1) * (Real.exp a - 1))⁻¹ -
        1 / 2 * ((Real.exp b - 1) * (Real.exp b - 1))⁻¹ := by
  have hpos : ∀ x ∈ Set.uIcc a b, 0 < x := by
    intro x hx
    rw [Set.uIcc_of_le hab] at hx
    linarith [hx.1]
  have hint : IntervalIntegrable (fun τ => Real.exp τ / (Real.exp τ - 1) ^ 3)
      MeasureTheory.volume a b := by
    apply ContinuousOn.intervalIntegrable
    apply ContinuousOn.div (Real.continuous_exp.continuousOn)
      ((Real.continuous_exp.sub continuous_const).pow 3).continuousOn
    intro x hx
    exact pow_ne_zero 3 (ne_of_gt (exp_sub_one_pos (hpos x hx)))
  rw [integral_eq_sub_of_hasDerivAt (fun x hx => zeta_sq_hasDerivAt (hpos x hx)) hint]
  ring

/-- The tail `(1/2)(e^b - 1)^{-2}` tends to `0` as `b → ∞` (Lemma 9.11(2)). -/
theorem zeta_tail_tendsto :
    Tendsto (fun b : ℝ => 1 / 2 * ((Real.exp b - 1) * (Real.exp b - 1))⁻¹) atTop (𝓝 0) := by
  have h1 : Tendsto (fun b : ℝ => Real.exp b - 1) atTop atTop := by
    simpa [sub_eq_add_neg] using
      tendsto_atTop_add_const_right atTop (-1 : ℝ) Real.tendsto_exp_atTop
  have h2 := (h1.atTop_mul_atTop₀ h1).inv_tendsto_atTop
  have h3 := h2.const_mul (1 / 2 : ℝ)
  simpa using h3

/-- With `a = -log(1 - ε)`, `(1/2)(e^a - 1)^{-2} = (1 - ε)²/(2ε²)`, the value of `‖ζ‖²`
(Lemma 9.11(2)). -/
theorem zeta_norm_value {ε : ℝ} (hε : 0 < ε) (hε1 : ε < 1) :
    1 / 2 * ((Real.exp (-Real.log (1 - ε)) - 1) * (Real.exp (-Real.log (1 - ε)) - 1))⁻¹ =
      (1 - ε) ^ 2 / (2 * ε ^ 2) := by
  have h1 : 0 < 1 - ε := by linarith
  have hexp : Real.exp (-Real.log (1 - ε)) - 1 = ε / (1 - ε) := by
    rw [Real.exp_neg, Real.exp_log h1]
    field_simp
    ring
  rw [hexp]
  have hne : 1 - ε ≠ 0 := ne_of_gt h1
  have hne' : ε ≠ 0 := ne_of_gt hε
  field_simp

/-- `∂_τ (1/v) = -1/(v (e^τ - 1))` with `v = 1 - e^{-τ}`, `τ > 0` (Lemma 9.11). -/
theorem inv_v_hasDerivAt {τ : ℝ} (hτ : 0 < τ) :
    HasDerivAt (fun t => (1 - Real.exp (-t))⁻¹)
      (-(1 - Real.exp (-τ))⁻¹ * (Real.exp τ - 1)⁻¹) τ := by
  have hpos := exp_sub_one_pos hτ
  have he : 0 < Real.exp τ := Real.exp_pos τ
  have hv : 1 - Real.exp (-τ) = (Real.exp τ - 1) / Real.exp τ := by
    rw [Real.exp_neg]; field_simp
  have hvpos : 0 < 1 - Real.exp (-τ) := by rw [hv]; positivity
  have hd : HasDerivAt (fun t => 1 - Real.exp (-t)) (-(Real.exp (-τ) * (-1))) τ :=
    ((hasDerivAt_neg τ).exp).const_sub 1
  have hne : Real.exp τ - 1 ≠ 0 := ne_of_gt hpos
  refine (hd.inv (ne_of_gt hvpos)).congr_deriv ?_
  rw [hv, Real.exp_neg]
  field_simp

/-- `∫_a^b 2 f(x) (∫_a^x f) dx = (∫_a^b f)²` for continuous `f`: the identity
`⟨𝓜ψ, ψ⟩ = ⟨ζ, ψ⟩²` (Lemma 9.11(2)). -/
theorem volterra_square {f : ℝ → ℝ} (hf : Continuous f) (a b : ℝ) :
    ∫ x in a..b, 2 * f x * (∫ s in a..x, f s) = (∫ x in a..b, f x) ^ 2 := by
  have hD : ∀ x, HasDerivAt (fun u => ∫ s in a..u, f s) (f x) x :=
    fun x => (hf.integral_hasStrictDerivAt a x).hasDerivAt
  have hcont : Continuous (fun u => ∫ s in a..u, f s) :=
    continuous_iff_continuousAt.2 fun x => (hD x).continuousAt
  have hF : ∀ x ∈ Set.uIcc a b, HasDerivAt (fun u => (∫ s in a..u, f s) * (∫ s in a..u, f s))
      (2 * f x * (∫ s in a..x, f s)) x := by
    intro x _
    exact ((hD x).mul (hD x)).congr_deriv (by ring)
  have hint : IntervalIntegrable (fun x => 2 * f x * (∫ s in a..x, f s))
      MeasureTheory.volume a b :=
    ((continuous_const.mul hf).mul hcont).intervalIntegrable a b
  rw [integral_eq_sub_of_hasDerivAt hF hint]
  simp
  ring

/-- The product rule integrated: `∫_a^b ((ψ²)' u + ψ² u') = ψ(b)² u(b) - ψ(a)² u(a)`; with
`u = 1/v` this is `⟨𝓛₀ψ, ψ⟩ = [ψ²/v]` (Lemma 9.11(3)). -/
theorem transport_energy {a b : ℝ} {ψ ψ' u u' : ℝ → ℝ}
    (hψ : ∀ x ∈ Set.uIcc a b, HasDerivAt ψ (ψ' x) x)
    (hu : ∀ x ∈ Set.uIcc a b, HasDerivAt u (u' x) x)
    (hint : IntervalIntegrable (fun x => 2 * ψ x * ψ' x * u x + ψ x ^ 2 * u' x)
      MeasureTheory.volume a b) :
    ∫ x in a..b, (2 * ψ x * ψ' x * u x + ψ x ^ 2 * u' x) = ψ b ^ 2 * u b - ψ a ^ 2 * u a := by
  have hF : ∀ x ∈ Set.uIcc a b, HasDerivAt (fun x => ψ x * ψ x * u x)
      (2 * ψ x * ψ' x * u x + ψ x ^ 2 * u' x) x := by
    intro x hx
    exact (((hψ x hx).mul (hψ x hx)).mul (hu x hx)).congr_deriv
      (by simp only [Pi.mul_apply]; ring)
  rw [integral_eq_sub_of_hasDerivAt hF hint]
  ring

/-- `-x²/ε - m² + 2 (x/√ε) m = -(x/√ε - m)²`: the quadratic form of `𝓛_∞`, which vanishes when
`x = √ε m` (Theorem 9.14(1)). -/
theorem skew_boundary {ε : ℝ} (hε : 0 < ε) (x m : ℝ) :
    -x ^ 2 / ε - m ^ 2 + 2 * (x / Real.sqrt ε) * m = -(x / Real.sqrt ε - m) ^ 2 := by
  have hs : Real.sqrt ε ^ 2 = ε := Real.sq_sqrt hε.le
  have hx : x ^ 2 / ε = (x / Real.sqrt ε) ^ 2 := by rw [div_pow, hs]
  rw [neg_div, hx]
  ring

/-- The boundary condition at the cut: `(2/v₀)(y/√v₀ + M - x/√ε) = 0` if and only if
`y/√v₀ = x/√ε - M` (Theorem 9.12(3)). -/
theorem cut_boundary {v₀ : ℝ} (hv : v₀ ≠ 0) (x y M ε : ℝ) :
    2 / v₀ * (y / Real.sqrt v₀ + M - x / Real.sqrt ε) = 0 ↔
      y / Real.sqrt v₀ = x / Real.sqrt ε - M := by
  have h2 : (2 : ℝ) / v₀ ≠ 0 := div_ne_zero two_ne_zero hv
  constructor
  · intro h
    have := (mul_eq_zero.1 h).resolve_left h2
    linarith
  · intro h
    rw [h]
    ring

/-- Conservation of the clock form before the cut: under the boundary condition
`y/√v₀ = x/√ε - m`, the boundary terms `y²/v₀ - x²/ε - m² + 2 (x/√ε) m` cancel
(Theorem 9.12(3)). -/
theorem cut_conservation {ε v₀ : ℝ} (hε : 0 < ε) (hv : 0 < v₀) (x y m : ℝ)
    (h : y / Real.sqrt v₀ = x / Real.sqrt ε - m) :
    y ^ 2 / v₀ - x ^ 2 / ε - m ^ 2 + 2 * (x / Real.sqrt ε) * m = 0 := by
  have hs : Real.sqrt ε ^ 2 = ε := Real.sq_sqrt hε.le
  have hs' : Real.sqrt v₀ ^ 2 = v₀ := Real.sq_sqrt hv.le
  have hx : x ^ 2 / ε = (x / Real.sqrt ε) ^ 2 := by rw [div_pow, hs]
  have hy : y ^ 2 / v₀ = (y / Real.sqrt v₀) ^ 2 := by rw [div_pow, hs']
  rw [hx, hy, h]
  ring

/-- `∫_0^R e^{-λs} (λφ(s) - φ'(s)) ds = φ(0) - e^{-λR} φ(R)`: for `φ` vanishing at `0` and at
infinity the range of `λ - d/dρ` is orthogonal to `e^{-λρ}` (Theorem 9.12(1)). -/
theorem resolvent_orthogonality {R lam : ℝ} {φ φ' : ℝ → ℝ}
    (hφ : ∀ x ∈ Set.uIcc 0 R, HasDerivAt φ (φ' x) x)
    (hint : IntervalIntegrable (fun s => Real.exp (-(lam * s)) * (lam * φ s - φ' s))
      MeasureTheory.volume 0 R) :
    ∫ s in (0 : ℝ)..R, Real.exp (-(lam * s)) * (lam * φ s - φ' s) =
      φ 0 - Real.exp (-(lam * R)) * φ R := by
  have hF : ∀ x ∈ Set.uIcc 0 R, HasDerivAt (fun s => -(Real.exp (-(lam * s)) * φ s))
      (Real.exp (-(lam * x)) * (lam * φ x - φ' x)) x := by
    intro x hx
    have he : HasDerivAt (fun s => Real.exp (-(lam * s))) (Real.exp (-(lam * x)) * (-(lam * 1))) x :=
      ((hasDerivAt_id' x).const_mul lam).neg.exp
    exact (he.mul (hφ x hx)).neg.congr_deriv (by ring)
  rw [integral_eq_sub_of_hasDerivAt hF hint]
  simp
  ring

/-- `∫_ε^1 v² X X' = X(1)²/2 - ε² X(ε)²/2 - ∫_ε^1 v X²`: the boundary term that the proof of
Theorem 4.3 drops when `X` has compact support, and that the corner conformal metric brings back
(Proposition 9.13(1)). -/
theorem corner_boundary_ibp {ε : ℝ} {X X' : ℝ → ℝ}
    (hX : ∀ x ∈ Set.uIcc ε 1, HasDerivAt X (X' x) x)
    (h1 : IntervalIntegrable (fun v => v ^ 2 * X v * X' v) MeasureTheory.volume ε 1)
    (h2 : IntervalIntegrable (fun v => v * X v ^ 2) MeasureTheory.volume ε 1) :
    ∫ v in ε..1, v ^ 2 * X v * X' v =
      X 1 ^ 2 / 2 - ε ^ 2 * X ε ^ 2 / 2 - ∫ v in ε..1, v * X v ^ 2 := by
  have hF : ∀ x ∈ Set.uIcc ε 1, HasDerivAt (fun v => v * v * (X v * X v) / 2)
      (x * X x ^ 2 + x ^ 2 * X x * X' x) x := by
    intro x hx
    exact ((((hasDerivAt_id' x).mul (hasDerivAt_id' x)).mul
      ((hX x hx).mul (hX x hx))).div_const 2).congr_deriv
      (by simp only [Pi.mul_apply]; ring)
  have hsum := integral_eq_sub_of_hasDerivAt hF (h2.add h1)
  rw [integral_add h2 h1] at hsum
  linarith

/-- The coefficient of `δκ` with a corner value: `-(1/4)(X(1)²/2 - W) = W/4 - X(1)²/8`, so the corner
momentum acquires the term `K x(1)²/8` (Proposition 9.13(1)). -/
theorem darboux_corner_coeff (W X₁ : ℝ) :
    -(1 / 4) * (X₁ ^ 2 / 2 - W) = W / 4 - X₁ ^ 2 / 8 := by
  ring

/-- `(1/2) v² ((c/v)' Y - (c/v) Y') = -(c/2)(vY)'`: the constant chiral mode `c/v` pairs with the
radiation only through the boundary values of `vY` (Proposition 9.13(2)). -/
theorem zero_mode_pointwise {v : ℝ} (hv : v ≠ 0) (c Y Y' : ℝ) :
    1 / 2 * v ^ 2 * ((-c / v ^ 2) * Y - (c / v) * Y') = -(c / 2) * (Y + v * Y') := by
  field_simp
  ring

/-- `𝔠(F, 𝓑F) = -m(F)²`: if `σ(Z, Y) = -2 𝔠(F, Y) - m Y(1)` for `Z = 𝓑F`, `σ` is antisymmetric
and `Z(1) = 2m`, then `𝔠(F, Z) = -m²` (Proposition 9.13(2)). -/
theorem clock_self_pairing (s c m z₁ : ℝ) (h : s = -2 * c - m * z₁) (hs : s = 0)
    (hz : z₁ = 2 * m) : c = -m ^ 2 := by
  rw [hs, hz] at h
  linear_combination (1 / 2 : ℝ) * h

/-- With `Z(1) = 2m - 2(1 - ε) X'(ε)`, the Hamiltonian vector field on radiation crossing the cap
exists, that is `Z(1) = 0`, exactly when `(1 - ε) X'(ε) = m` (Proposition 9.13(3)). -/
theorem hamiltonian_corner_condition (Z₁ m d ε : ℝ) (h : Z₁ = 2 * m - 2 * ((1 - ε) * d)) :
    Z₁ = 0 ↔ (1 - ε) * d = m := by
  constructor
  · intro H
    linarith
  · intro H
    rw [h, H]
    ring

end QuantGrav
