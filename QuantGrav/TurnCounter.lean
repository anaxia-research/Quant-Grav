import Mathlib

/-!
# The turn counter at the corner (Section 10.9)

Formal versions of the finite and one-variable steps behind the turn counter:

* the free form with a soft end: `½ ∫ m²(A'B - B'A) = ∫ m (mA)' B - ½ m(1)² A(1) B(1)` for `A`
  vanishing at the cap, with `m = v^{d/2}` (Lemma 10.23(1));
* a soft tail: above the support of a density the primitive is constant, so the field
  `𝓘a` has corner charge `∫ s^{-d/2} a` (Definition 10.22);
* the soft modes see the corner charge: `∫ χ' c = -c` for a cut-off going from `1` to `0`
  (Lemma 10.23(3));
* the pull back of a constant form by `id + t² ψ` (Theorem 10.24(3));
* Euler's identity `df_X X = m f(X)` for homogeneous maps and `ad_X^{n+1} X = 0`, the two facts
  behind the Euler primitive of Theorem 10.26;
* the invariance of the trace used for the density `b₂` (Theorem 10.26);
* the case `d = 2`: `[X̂, ∂X̂] = 2R²Φ' J`, `[X̂, [X̂, ∂X̂]] = 4R³Φ' E_⊥`, and the soft bracket
  `-(κ²/2)∫R²Φ'` of the turn counter (Corollary 10.25);
* the coefficients `1/12`, `1/360`, `1/20160` of `(sinh(z/2)/(z/2))²` and the constants
  `1/24`, `1/720`, `1/48` of the chart.
-/

namespace QuantGrav

namespace TurnCounter

open Real Matrix intervalIntegral

/-! ## The free form with a soft end -/

/-- Pointwise form of Lemma 10.23(1): `m (mA)' B - ½ (m² A B)' = ½ m² (A'B - B'A)`. -/
theorem sigma_density (m m' A A' B B' : ℝ) :
    m * (m' * A + m * A') * B - (1 / 2) * (2 * m * m' * A * B + m ^ 2 * A' * B + m ^ 2 * A * B')
      = (1 / 2) * m ^ 2 * (A' * B - B' * A) := by
  ring

/-- Lemma 10.23(1): the free form with a soft end. For `A` vanishing at the cap `a`,
`½ ∫_a^b m²(A'B - B'A) = ∫_a^b m (mA)' B - ½ m(b)² A(b) B(b)`. -/
theorem sigma_corner {a b : ℝ} {m m' A A' B B' : ℝ → ℝ}
    (hm : ∀ x ∈ Set.uIcc a b, HasDerivAt m (m' x) x)
    (hA : ∀ x ∈ Set.uIcc a b, HasDerivAt A (A' x) x)
    (hB : ∀ x ∈ Set.uIcc a b, HasDerivAt B (B' x) x)
    (cm : ContinuousOn m' (Set.uIcc a b)) (cA : ContinuousOn A' (Set.uIcc a b))
    (cB : ContinuousOn B' (Set.uIcc a b)) (hA0 : A a = 0) :
    (1 / 2) * ∫ x in a..b, m x ^ 2 * (A' x * B x - B' x * A x)
      = (∫ x in a..b, m x * (m' x * A x + m x * A' x) * B x) - (1 / 2) * (m b ^ 2 * A b * B b) := by
  have km : ContinuousOn m (Set.uIcc a b) := fun x hx => (hm x hx).continuousAt.continuousWithinAt
  have kA : ContinuousOn A (Set.uIcc a b) := fun x hx => (hA x hx).continuousAt.continuousWithinAt
  have kB : ContinuousOn B (Set.uIcc a b) := fun x hx => (hB x hx).continuousAt.continuousWithinAt
  set f' : ℝ → ℝ := fun x => 2 * m x * m' x * A x * B x + m x ^ 2 * A' x * B x + m x ^ 2 * A x * B' x
    with hf'def
  have hf : ∀ x ∈ Set.uIcc a b, HasDerivAt (fun y => m y ^ 2 * A y * B y) (f' x) x := by
    intro x hx
    have h := (((hm x hx).pow 2).mul (hA x hx)).mul (hB x hx)
    refine h.congr_deriv ?_
    simp only [hf'def, Pi.pow_apply, Pi.mul_apply]
    push_cast
    ring
  have cf' : ContinuousOn f' (Set.uIcc a b) := by
    simp only [f']
    fun_prop
  have hint : ∫ x in a..b, f' x = m b ^ 2 * A b * B b - m a ^ 2 * A a * B a :=
    integral_eq_sub_of_hasDerivAt hf (cf'.intervalIntegrable)
  have cg : ContinuousOn (fun x => m x * (m' x * A x + m x * A' x) * B x) (Set.uIcc a b) := by
    fun_prop
  have cs : ContinuousOn (fun x => m x ^ 2 * (A' x * B x - B' x * A x)) (Set.uIcc a b) := by
    fun_prop
  have key : (fun x => m x ^ 2 * (A' x * B x - B' x * A x))
      = fun x => 2 * (m x * (m' x * A x + m x * A' x) * B x) - f' x := by
    funext x
    simp only [f']
    ring
  rw [key, integral_sub ((cg.intervalIntegrable).const_mul 2) (cf'.intervalIntegrable),
    integral_const_mul, hint, hA0]
  ring

/-- A soft tail: if the density `g` vanishes on `[c, v]`, the primitive from the cap does not
change there. Hence `v^{d/2} 𝓘a` is constant above the support of `a`, and its value is the
corner charge `∫ s^{-d/2} a` (Definition 10.22). -/
theorem primitive_const_above {g : ℝ → ℝ} {a c v : ℝ} (hcv : c ≤ v)
    (hg : IntervalIntegrable g MeasureTheory.volume a c)
    (h0 : ∀ x ∈ Set.Icc c v, g x = 0) :
    ∫ x in a..v, g x = ∫ x in a..c, g x := by
  have hz : ∫ x in c..v, g x = 0 := by
    rw [integral_congr (g := fun _ => (0 : ℝ))]
    · simp
    · intro x hx
      rw [Set.uIcc_of_le hcv] at hx
      exact h0 x hx
  have hg2 : IntervalIntegrable g MeasureTheory.volume c v := by
    refine (intervalIntegrable_const (c := (0 : ℝ))).congr ?_
    intro x hx
    rw [Set.uIoc_of_le hcv] at hx
    exact (h0 x ⟨hx.1.le, hx.2⟩).symm
  rw [← integral_add_adjacent_intervals hg hg2, hz, add_zero]

/-- The field `m⁻¹ F` with `F` a primitive of `g/m`: `m · (m⁻¹ F) = F`, so
`∂_v(v^{d/2} 𝓘a) = v^{-d/2} a` where `m = v^{d/2} ≠ 0` (Definition 10.22). -/
theorem weight_inverse {m F : ℝ} (hm : m ≠ 0) : m * (F / m) = F := by
  field_simp

/-- Lemma 10.23(3): a cut-off soft mode sees the corner charge. If `χ` runs from `1` at `b`
to `0` at the corner, then `-∫_b^1 χ' c = c`. -/
theorem soft_sees_corner {χ χ' : ℝ → ℝ} {b e c : ℝ}
    (hχ : ∀ x ∈ Set.uIcc b e, HasDerivAt χ (χ' x) x)
    (hc : IntervalIntegrable χ' MeasureTheory.volume b e) (hb : χ b = 1) (he : χ e = 0) :
    -∫ x in b..e, χ' x * c = c := by
  rw [integral_mul_const, integral_eq_sub_of_hasDerivAt hχ hc, hb, he]
  ring

/-! ## The chart to first order -/

/-- Theorem 10.24(3): the pull back of a constant bilinear form `σ` by `id + t² ψ` is
`σ(Y,Z) + t²(σ(dψY,Z) + σ(Y,dψZ)) + t⁴ σ(dψY,dψZ)`. -/
theorem pullback_expand {E : Type*} [AddCommGroup E] [Module ℝ E]
    (σ : E →ₗ[ℝ] E →ₗ[ℝ] ℝ) (Y Z P Q : E) (t : ℝ) :
    σ (Y + t ^ 2 • P) (Z + t ^ 2 • Q)
      = σ Y Z + t ^ 2 * (σ P Z + σ Y Q) + t ^ 4 * σ P Q := by
  simp only [map_add, LinearMap.add_apply, map_smul, LinearMap.smul_apply, smul_eq_mul]
  ring

/-- Theorem 10.24(4): the velocity of the corner charge `t² E` along the path is `2t E`, the
leading term of the edge charge. -/
theorem corner_velocity (E t : ℝ) : HasDerivAt (fun s : ℝ => s ^ 2 * E) (2 * t * E) t := by
  refine ((hasDerivAt_pow 2 t).mul_const E).congr_deriv ?_
  norm_num

/-! ## The Euler primitive -/

/-- Euler's identity for homogeneous maps: if `f (s • x) = s ^ m • f x` for all `s`, then the
derivative of `f` at `x` in the direction `x` is `m • f x`. In Theorem 10.26 it gives
`d(ψᵢ)_X X = (2i+1) ψᵢ(X)` and `ι_𝒳 ω_k = (2k+2) Θ_k`. -/
theorem euler_homogeneous {E F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℝ F] {f : E → F} {f' : E →L[ℝ] F} {x : E} {m : ℕ}
    (hf : ∀ s : ℝ, f (s • x) = s ^ m • f x) (hd : HasFDerivAt f f' x) :
    f' x = (m : ℝ) • f x := by
  have h1 : HasDerivAt (fun s : ℝ => s • x) x 1 := by
    simpa using (hasDerivAt_id (1 : ℝ)).smul_const x
  have hd' : HasFDerivAt f f' ((1 : ℝ) • x) := by simpa using hd
  have hcomp : HasDerivAt (fun s : ℝ => f (s • x)) (f' x) 1 := hd'.comp_hasDerivAt 1 h1
  have hpow : HasDerivAt (fun s : ℝ => s ^ m • f x) (((m : ℝ) * 1 ^ (m - 1)) • f x) 1 :=
    (hasDerivAt_pow m (1 : ℝ)).smul_const (f x)
  have heq : (fun s : ℝ => f (s • x)) = fun s => s ^ m • f x := funext hf
  rw [heq] at hcomp
  rw [hcomp.unique hpow]
  simp

/-- `ad_X^{n+1} X = 0`: the datum commutes with itself, so `Θ_k|_X(X) = 0` (proof of
Theorem 10.26). -/
theorem ad_pow_self {n : Type*} [Fintype n] [DecidableEq n] (X : Matrix n n ℝ) (k : ℕ) :
    (fun M : Matrix n n ℝ => X * M - M * X)^[k + 1] X = 0 := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [Function.iterate_succ_apply', ih]
    simp

/-- The weights of the recursion (Theorem 10.26): for `k = 2` the single term `i = j = 1` has
weight `3/6 = 1/2`; for `k = 3` the terms `(1,2)` and `(2,1)` have weights `3/8` and `5/8`. -/
theorem recursion_weights :
    ((2 * 1 + 1 : ℚ) / (2 * 2 + 2) = 1 / 2) ∧ ((2 * 1 + 1 : ℚ) / (2 * 3 + 2) = 3 / 8) ∧
      ((2 * 2 + 1 : ℚ) / (2 * 3 + 2) = 5 / 8) := by
  norm_num

/-! ## The density `b₂` -/

section Trace

variable {n : Type*} [Fintype n] [DecidableEq n]

omit [DecidableEq n] in
/-- Cyclicity of the trace for three factors. -/
theorem trace_cyc3 (A B C : Matrix n n ℝ) : trace (A * (B * C)) = trace (B * (C * A)) := by
  rw [Matrix.trace_mul_comm, Matrix.mul_assoc]

omit [DecidableEq n] in
/-- Cyclicity of the trace for four factors. -/
theorem trace_cyc4 (A B C D : Matrix n n ℝ) :
    trace (A * (B * (C * D))) = trace (B * (C * (D * A))) := by
  rw [Matrix.trace_mul_comm]
  simp only [Matrix.mul_assoc]

omit [DecidableEq n] in
/-- `tr([Z,K] φ) = tr(Z [K,φ])`. -/
theorem trace_bracket_left (Z K P : Matrix n n ℝ) :
    trace ((Z * K - K * Z) * P) = trace (Z * (K * P - P * K)) := by
  simp only [Matrix.sub_mul, Matrix.mul_sub, Matrix.trace_sub, Matrix.mul_assoc]
  rw [trace_cyc3 K Z P]

omit [DecidableEq n] in
/-- `tr([X,[Z,X']] φ) = tr(Z [X',[φ,X]])`. -/
theorem trace_bracket_middle (X Z Y P : Matrix n n ℝ) :
    trace ((X * (Z * Y - Y * Z) - (Z * Y - Y * Z) * X) * P)
      = trace (Z * (Y * (P * X - X * P) - (P * X - X * P) * Y)) := by
  simp only [Matrix.sub_mul, Matrix.mul_sub, Matrix.trace_sub, Matrix.mul_assoc]
  rw [trace_cyc4 X Z Y P, (trace_cyc4 X Y Z P).trans (trace_cyc4 Y Z P X), trace_cyc4 Y Z X P]
  ring

omit [DecidableEq n] in
/-- `tr([X,[X,W]] φ) = tr(W [X,[X,φ]])`. -/
theorem trace_bracket_double (X W P : Matrix n n ℝ) :
    trace ((X * (X * W - W * X) - (X * W - W * X) * X) * P)
      = trace (W * (X * (X * P - P * X) - (X * P - P * X) * X)) := by
  simp only [Matrix.sub_mul, Matrix.mul_sub, Matrix.trace_sub, Matrix.mul_assoc]
  rw [(trace_cyc4 X X W P).trans (trace_cyc4 X W P X), trace_cyc4 X W X P]
  ring

end Trace

/-! ## The case `d = 2` -/

section TwoDim

/-- The basis `E₁ = diag(1,-1)`, `E₂` of the traceless symmetric `2 × 2` matrices. -/
def E1 : Matrix (Fin 2) (Fin 2) ℝ := !![1, 0; 0, -1]
/-- The second basis vector. -/
def E2 : Matrix (Fin 2) (Fin 2) ℝ := !![0, 1; 1, 0]
/-- The rotation generator `J` spanning `𝔰𝔬(2)`. -/
def J : Matrix (Fin 2) (Fin 2) ℝ := !![0, 1; -1, 0]

theorem bracket_E1_E2 : E1 * E2 - E2 * E1 = (2 : ℝ) • J := by
  ext i j; fin_cases i <;> fin_cases j <;> simp [E1, E2, J] <;> norm_num

/-- `[X̂, ∂X̂] = 2R²Φ' J` for `X̂ = R(cos Φ E₁ + sin Φ E₂)`, written with `c = cos Φ`,
`s = sin Φ`, `c² + s² = 1`, `R'` and `Φ'` the derivatives (Corollary 10.25). -/
theorem bracket_X_dX (R R' Φ' c s : ℝ) (hcs : c ^ 2 + s ^ 2 = 1) :
    let X := R • (c • E1 + s • E2)
    let dX := R' • (c • E1 + s • E2) + (R * Φ') • (-s • E1 + c • E2)
    X * dX - dX * X = (2 * R ^ 2 * Φ') • J := by
  intro X dX
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [X, dX, E1, E2, J] <;>
    first
    | linear_combination (2 * R ^ 2 * Φ') * hcs
    | linear_combination (-2 * R ^ 2 * Φ') * hcs
    | ring

/-- `[X̂, [X̂, ∂X̂]] = 4R³Φ' E_⊥` with `E_⊥ = -sin Φ E₁ + cos Φ E₂` (Corollary 10.25). -/
theorem bracket_X_X_dX (R Φ' c s : ℝ) :
    let X := R • (c • E1 + s • E2)
    let K := (2 * R ^ 2 * Φ') • J
    X * K - K * X = (4 * R ^ 3 * Φ') • (-s • E1 + c • E2) := by
  intro X K
  ext i j
  fin_cases i <;> fin_cases j <;> simp [X, K, E1, E2, J] <;>
    ring

/-- The normalization `(J, J)_𝔨 = -½ tr(J²) = 1`. -/
theorem J_norm : -(1 / 2 : ℝ) * trace (J * J) = 1 := by
  simp [J, Matrix.trace, Fin.sum_univ_two]
  norm_num

/-- The soft bracket of the turn counter in `d = 2` (Corollary 10.25): with
`C = ∫ R² Φ'`, `(κ²/8)([E₂, E₁], 2C J)_𝔨 = -(κ²/2) C`, which is `-κ²` times the signed area
swept by the polarization. -/
theorem soft_bracket_two (κ C : ℝ) :
    κ ^ 2 / 8 * (-(1 / 2) * trace ((E2 * E1 - E1 * E2) * ((2 * C) • J))) = -(κ ^ 2 / 2) * C := by
  simp [E1, E2, J, Matrix.trace, Fin.sum_univ_two]
  ring

/-- The constant of the edge charge in `d = 2`: `κ²/24 · 4 = κ²/6`. -/
theorem edge_constant_two (κ : ℝ) : κ ^ 2 / 24 * 4 = κ ^ 2 / 6 := by ring

end TwoDim

/-! ## Coefficients -/

/-- The coefficients of `sinh(z/2)/(z/2) = ∑ z^{2j} / (4^j (2j+1)!)`. -/
def shCoeff (j : ℕ) : ℚ := 1 / (4 ^ j * (Nat.factorial (2 * j + 1) : ℚ))

/-- The coefficients `g_k` of `G(z) = (sinh(z/2)/(z/2))² = ∑ g_k z^{2k}`. -/
def gCoeff (k : ℕ) : ℚ := ∑ i ∈ Finset.range (k + 1), shCoeff i * shCoeff (k - i)

theorem gCoeff_values :
    gCoeff 0 = 1 ∧ gCoeff 1 = 1 / 12 ∧ gCoeff 2 = 1 / 360 ∧ gCoeff 3 = 1 / 20160 := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;>
    simp [gCoeff, shCoeff, Finset.sum_range_succ, Nat.factorial] <;> norm_num

/-- The constants of the chart: `θ₁ = (κ²/24) v^d ad²_X X'`, `θ₂ = (κ⁴/720) v^d ad⁴_X X'`,
and the prefactor `½ · κ²/24 = κ²/48` of `b₂`. -/
theorem chart_constants : (1 / 2 : ℚ) * gCoeff 1 = 1 / 24 ∧ (1 / 2 : ℚ) * gCoeff 2 = 1 / 720 ∧
    (1 / 2 : ℚ) * (1 / 24) = 1 / 48 := by
  obtain ⟨-, h1, h2, -⟩ := gCoeff_values
  refine ⟨?_, ?_, ?_⟩
  · rw [h1]; norm_num
  · rw [h2]; norm_num
  · norm_num

end TurnCounter

end QuantGrav
