import Mathlib
import QuantGrav.AreaLaw

/-!
# The exact clock on all radiation (Sections 10 and 11.3 of the paper)

Finite and algebraic steps of Section 10 and of the comparison with the comment of Mogni.

* `exp_entropy_le_sum_exp`: Jensen's inequality with entropy, the discrete form of the minorant
  `∫ e^Ξ ≥ exp(∫ p Ξ + H(p))` of Lemma 10.1; `sum_mul_partial_eq`: the Fubini step
  `∑_j p_j ∑_{i ≤ j} a_i = ∑_i a_i ∑_{j ≥ i} p_j`; `weighted_exp_ge`, `add_le_mul_exp_div`: the
  average over the corner; `sum_mul_log_div_le`: `H(p) ≤ log(1-ε)` in discrete form.
* `log_add_inv_sub_one_nonneg`, `exp_neg_entropy_plam`, `rho_inf_le`, `gap_bound_plam`,
  `gap_lower_plam`, `gap_constant`, `half_sub_abs_le`, `clock_time_density`: the constants of the
  densities `p_λ`, of the clock time to the corner and of the symplectic gap (Lemma 10.2).
* `second_moment_convolution`: the second moment step of Lemma 10.3.
* `count_all_radiation`, `round_corner_product`, `round_corner_budget_exact`: Theorem 10.4.
* `planck_threshold_iff`: the area form of the threshold of Proposition 10.5.
* `exists_phase_ne_one`, `commute_all_of_commute_conj`: the two steps of Lemma 10.8.
* `integral_inv_one_sub`, `tendsto_log_ratio`: the divergence in Proposition 10.10.
* `closed_norm_bounds`, `weyl_phase_pow_card`, `displacement_second_difference`: Remark 11.7 and
  Proposition 11.6 (finite dimensional forms).
-/

namespace QuantGrav

open Finset Real Filter Topology

/-! ## Lemma 10.1 -/

/-- Jensen's inequality with entropy: `exp (∑ pᵢ xᵢ - ∑ pᵢ log pᵢ) ≤ ∑ exp xᵢ` for positive
weights summing to one. -/
theorem exp_entropy_le_sum_exp {ι : Type*} (s : Finset ι) (p x : ι → ℝ)
    (hp : ∀ i ∈ s, 0 < p i) (h1 : ∑ i ∈ s, p i = 1) :
    exp (∑ i ∈ s, p i * x i - ∑ i ∈ s, p i * log (p i)) ≤ ∑ i ∈ s, exp (x i) := by
  have key := convexOn_exp.map_sum_le (t := s) (w := p) (p := fun i => x i - log (p i))
    (fun i hi => (hp i hi).le) h1 (fun i _ => Set.mem_univ _)
  have lhs : ∑ i ∈ s, p i • (x i - log (p i)) =
      ∑ i ∈ s, p i * x i - ∑ i ∈ s, p i * log (p i) := by
    simp only [smul_eq_mul, mul_sub, sum_sub_distrib]
  have rhs : ∑ i ∈ s, p i • exp (x i - log (p i)) = ∑ i ∈ s, exp (x i) := by
    refine sum_congr rfl fun i hi => ?_
    rw [smul_eq_mul, exp_sub, exp_log (hp i hi)]
    field_simp [(hp i hi).ne']
  rw [lhs, rhs] at key
  exact key

/-- The Fubini step of Lemma 10.1: `∑_j p_j ∑_{i ≤ j} a_i = ∑_i a_i ∑_{i ≤ j < n} p_j`. -/
theorem sum_mul_partial_eq (n : ℕ) (p a : ℕ → ℝ) :
    ∑ j ∈ range n, p j * ∑ i ∈ range (j + 1), a i =
      ∑ i ∈ range n, a i * ∑ j ∈ Ico i n, p j := by
  simp only [mul_sum]
  rw [sum_comm' (t' := range n) (s' := fun i => Ico i n)]
  · refine sum_congr rfl fun i _ => sum_congr rfl fun j _ => ?_
    ring
  · intro j i
    simp only [mem_range, mem_Ico]
    omega

/-- Jensen's inequality over the corner: `A exp (∑ wᵢ zᵢ / A) ≤ ∑ wᵢ exp zᵢ`, `A = ∑ wᵢ > 0`. -/
theorem weighted_exp_ge {ι : Type*} (s : Finset ι) (w z : ι → ℝ) (hw : ∀ i ∈ s, 0 ≤ w i)
    (hA : 0 < ∑ i ∈ s, w i) :
    (∑ i ∈ s, w i) * exp ((∑ i ∈ s, w i * z i) / ∑ i ∈ s, w i) ≤ ∑ i ∈ s, w i * exp (z i) := by
  set A := ∑ i ∈ s, w i with hAdef
  have h1 : ∑ i ∈ s, w i / A = 1 := by rw [← sum_div]; exact div_self hA.ne'
  have key := convexOn_exp.map_sum_le (t := s) (w := fun i => w i / A) (p := z)
    (fun i hi => div_nonneg (hw i hi) hA.le) h1 (fun i _ => Set.mem_univ _)
  have e1 : ∑ i ∈ s, (w i / A) • z i = (∑ i ∈ s, w i * z i) / A := by
    rw [sum_div]; refine sum_congr rfl fun i _ => ?_; rw [smul_eq_mul]; ring
  have e2 : ∑ i ∈ s, (w i / A) • exp (z i) = (∑ i ∈ s, w i * exp (z i)) / A := by
    rw [sum_div]; refine sum_congr rfl fun i _ => ?_; rw [smul_eq_mul]; ring
  rw [e1, e2, le_div_iff₀ hA] at key
  linarith [key]

/-- The last step of (10.2): `A + q ≤ A exp (q / A)` for `A > 0`. -/
theorem add_le_mul_exp_div {A q : ℝ} (hA : 0 < A) : A + q ≤ A * exp (q / A) := by
  calc A + q = A * (q / A + 1) := by field_simp; ring
    _ ≤ A * exp (q / A) := mul_le_mul_of_nonneg_left (add_one_le_exp _) hA.le

/-- `H(p) ≤ log(1-ε)` in discrete form: `∑ pᵢ log (Δᵢ / pᵢ) ≤ log ∑ Δᵢ`. -/
theorem sum_mul_log_div_le {ι : Type*} (s : Finset ι) (p Δ : ι → ℝ) (hp : ∀ i ∈ s, 0 < p i)
    (hΔ : ∀ i ∈ s, 0 < Δ i) (h1 : ∑ i ∈ s, p i = 1) :
    ∑ i ∈ s, p i * log (Δ i / p i) ≤ log (∑ i ∈ s, Δ i) := by
  have key := strictConcaveOn_log_Ioi.concaveOn.le_map_sum (t := s) (w := p)
    (p := fun i => Δ i / p i) (fun i hi => (hp i hi).le) h1
    (fun i hi => Set.mem_Ioi.mpr (div_pos (hΔ i hi) (hp i hi)))
  have e : ∑ i ∈ s, p i * (Δ i / p i) = ∑ i ∈ s, Δ i := by
    refine sum_congr rfl fun i hi => ?_
    field_simp [(hp i hi).ne']
  simpa only [smul_eq_mul, e] using key

/-! ## Lemma 10.2: the densities `p_λ` and the clock time to the corner -/

/-- `log λ + 1/λ - 1 ≥ 0` for `λ > 0`, that is `λ e^{1/λ - 1} ≥ 1`. -/
theorem log_add_inv_sub_one_nonneg {l : ℝ} (hl : 0 < l) : 0 ≤ log l + 1 / l - 1 := by
  have h := log_le_sub_one_of_pos (inv_pos.mpr hl)
  rw [log_inv] at h
  rw [one_div]
  linarith

/-- `e^{-H(p_λ)} = λ e^{1/λ - 1} / (1 - ε)` for `H(p_λ) = log(1-ε) + 1 - 1/λ - log λ`. -/
theorem exp_neg_entropy_plam {ε l : ℝ} (hε : ε < 1) (hl : 0 < l) :
    exp (-(log (1 - ε) + 1 - 1 / l - log l)) = l * exp (1 / l - 1) / (1 - ε) := by
  have h1 : 0 < 1 - ε := by linarith
  rw [show -(log (1 - ε) + 1 - 1 / l - log l) = (1 / l - 1) + log l - log (1 - ε) by ring,
    exp_sub, exp_add, exp_log hl, exp_log h1]
  ring

/-- `ρ_{p_λ}^∞ = ½((1-ε)/(1-λ) - (1-ε)²/(2-λ)) ≤ (1-ε)/(2(1-λ))`. -/
theorem rho_inf_le {ε l : ℝ} (hl : l < 1) :
    (1 / 2) * ((1 - ε) / (1 - l) - (1 - ε) ^ 2 / (2 - l)) ≤ (1 - ε) / (2 * (1 - l)) := by
  have h1 : 0 < 1 - l := by linarith
  have h2 : 0 < 2 - l := by linarith
  have : 0 ≤ (1 - ε) ^ 2 / (2 - l) := div_nonneg (sq_nonneg _) h2.le
  have e : (1 - ε) / (2 * (1 - l)) = (1 / 2) * ((1 - ε) / (1 - l)) := by
    field_simp
  rw [e]
  nlinarith

/-- `π ε / (2 · (1-ε)/(2(1-λ))) = π ε (1-λ)/(1-ε)`. -/
theorem gap_bound_plam {ε l : ℝ} (hε : ε < 1) (hl : l < 1) :
    π * ε / (2 * ((1 - ε) / (2 * (1 - l)))) = π * ε * (1 - l) / (1 - ε) := by
  have h1 : (1 - ε) ≠ 0 := (sub_pos.mpr hε).ne'
  have h2 : (1 - l) ≠ 0 := (sub_pos.mpr hl).ne'
  field_simp

/-- Lemma 10.2(2) for `p_λ`: if `0 < ρ ≤ (1-ε)/(2(1-λ))`, then `π ε (1-λ)/(1-ε) ≤ π ε/(2ρ)`. -/
theorem gap_lower_plam {ε l ρ : ℝ} (hε0 : 0 < ε) (hε : ε < 1) (hl : l < 1) (hρ : 0 < ρ)
    (hρle : ρ ≤ (1 - ε) / (2 * (1 - l))) :
    π * ε * (1 - l) / (1 - ε) ≤ π * ε / (2 * ρ) := by
  rw [← gap_bound_plam hε hl]
  apply div_le_div_of_nonneg_left (by positivity) (by positivity)
  linarith

/-- The constant of Lemma 10.2(2): `√(2a) (r/(πε)) √(2b) = (2r/(πε)) √(ab)`. -/
theorem gap_constant (a b r ε : ℝ) (ha : 0 ≤ a) :
    √(2 * a) * (r / (π * ε)) * √(2 * b) = 2 * r / (π * ε) * √(a * b) := by
  have e : √(2 * a) * √(2 * b) = 2 * √(a * b) := by
    rw [← Real.sqrt_mul (by positivity : (0:ℝ) ≤ 2 * a),
      show 2 * a * (2 * b) = 2 ^ 2 * (a * b) by ring,
      Real.sqrt_mul (by positivity : (0:ℝ) ≤ 2 ^ 2), Real.sqrt_sq (by norm_num : (0:ℝ) ≤ 2)]
  calc √(2 * a) * (r / (π * ε)) * √(2 * b) = (r / (π * ε)) * (√(2 * a) * √(2 * b)) := by ring
    _ = 2 * r / (π * ε) * √(a * b) := by rw [e]; ring

/-- The two halves of `σ₁` in Lemma 10.2(2): `|A|, |B| ≤ C` gives `|(A - B)/2| ≤ C`. -/
theorem half_sub_abs_le {A B C : ℝ} (hA : |A| ≤ C) (hB : |B| ≤ C) : |(A - B) / 2| ≤ C := by
  rw [abs_le] at *
  constructor <;> linarith [hA.1, hA.2, hB.1, hB.2]

/-- Lemma 10.2(1): `s P (y s/(2P))² (2P/s) = (s²/2) y²`, the clock form in the clock time `ρ_p`. -/
theorem clock_time_density {s P y : ℝ} (hs : 0 < s) (hP : 0 < P) :
    s * P * (y * (s / (2 * P))) ^ 2 * (2 * P / s) = s ^ 2 / 2 * y ^ 2 := by
  field_simp

/-! ## Lemma 10.3 -/

/-- The second moment of a convolution with a centered law: discrete form of Lemma 10.3(2). -/
theorem second_moment_convolution {ι κ : Type*} (s : Finset ι) (t : Finset κ) (p : ι → ℝ)
    (q : κ → ℝ) (a : ι → ℝ) (b : κ → ℝ) (hq1 : ∑ j ∈ t, q j = 1)
    (hmean : ∑ j ∈ t, q j * b j = 0) :
    ∑ i ∈ s, ∑ j ∈ t, p i * q j * (a i + b j) ^ 2 =
      ∑ i ∈ s, p i * a i ^ 2 + (∑ i ∈ s, p i) * ∑ j ∈ t, q j * b j ^ 2 := by
  have hi : ∀ i, ∑ j ∈ t, p i * q j * (a i + b j) ^ 2 =
      p i * a i ^ 2 + p i * ∑ j ∈ t, q j * b j ^ 2 := by
    intro i
    have e : ∀ j, p i * q j * (a i + b j) ^ 2 =
        p i * a i ^ 2 * q j + 2 * p i * a i * (q j * b j) + p i * (q j * b j ^ 2) := by
      intro j; ring
    simp only [e, sum_add_distrib, ← mul_sum, hq1, hmean]
    ring
  simp only [hi, sum_add_distrib, ← sum_mul]

/-! ## Theorem 10.4 -/

/-- Theorem 10.4(1): with symplectic eigenvalues `νₖ ≥ ν_p > 0`, the number of states with
`∑ ħ νₖ (2nₖ + 1) ≤ Λ` is at most `fib (⌊Λ/(ħν_p)⌋ + 2) - 1`, independently of the number of
modes. -/
theorem count_all_radiation {N : ℕ} (hN : 1 ≤ N) (ν : Fin N → ℝ) {νp ħ Λ : ℝ} (hνp : 0 < νp)
    (hħ : 0 < ħ) (hν : ∀ k, νp ≤ ν k) :
    {n : Fin N → ℕ | ∑ k, ħ * ν k * (2 * (n k : ℝ) + 1) ≤ Λ}.ncard ≤
      Nat.fib (⌊Λ / (ħ * νp)⌋₊ + 2) - 1 :=
  oscillator_count_le_fib hN (fun k => ħ * ν k) (mul_pos hħ hνp)
    (fun k => mul_le_mul_of_nonneg_left (hν k) hħ.le)

/-- Round corner: `ℓ a = (1+δ)(1-ε) A` for `a = √(4πA)` and `ℓ = (1+δ)(1-ε)√(A/4π)`. -/
theorem round_corner_product {A ε δ : ℝ} (hA : 0 ≤ A) :
    ((1 + δ) * (1 - ε) * √(A / (4 * π))) * √(4 * π * A) = (1 + δ) * (1 - ε) * A := by
  have h : √(A / (4 * π)) * √(4 * π * A) = A := by
    rw [← Real.sqrt_mul (div_nonneg hA (by positivity)),
      show A / (4 * π) * (4 * π * A) = A ^ 2 by field_simp]
    exact Real.sqrt_sq hA
  calc _ = (1 + δ) * (1 - ε) * (√(A / (4 * π)) * √(4 * π * A)) := by ring
    _ = _ := by rw [h]

/-- Theorem 10.4(4): `ℓ a e^{-H(p_λ)} = (1+δ) λ e^{1/λ-1} A` for a round corner. -/
theorem round_corner_budget_exact {A ε δ l : ℝ} (hε : ε < 1) :
    (1 + δ) * (1 - ε) * A * (l * exp (1 / l - 1) / (1 - ε)) = (1 + δ) * l * exp (1 / l - 1) * A := by
  have h1 : (1 - ε) ≠ 0 := (sub_pos.mpr hε).ne'
  field_simp

/-! ## Proposition 10.5 -/

/-- The threshold of Proposition 10.5: `e^{-κ} a² ν ≥ 2/ħ` with `e^{-κ} = 8πG/ϱ_S²` holds exactly
when `ϱ_S² ≤ 4π ν ℓ_P² a²`, `ℓ_P² = ħG`. -/
theorem planck_threshold_iff {G ħ r2 a2 ν : ℝ} (hħ : 0 < ħ) (hr : 0 < r2) :
    2 / ħ ≤ 8 * π * G / r2 * a2 * ν ↔ r2 ≤ 4 * π * (ħ * G) * ν * a2 := by
  rw [show 8 * π * G / r2 * a2 * ν = (8 * π * G * a2 * ν) / r2 by ring, div_le_div_iff₀ hħ hr]
  constructor <;> intro h <;> nlinarith [h]

/-! ## Lemma 10.8 -/

/-- A nonzero symplectic pairing gives a Weyl phase different from `1` for a suitable scale. -/
theorem exists_phase_ne_one {c : ℝ} (hc : c ≠ 0) :
    ∃ s : ℝ, Complex.exp (-((s * c : ℝ) : ℂ) * Complex.I) ≠ 1 := by
  refine ⟨π / c, ?_⟩
  rw [show ((π / c * c : ℝ) : ℂ) = (π : ℂ) by rw [div_mul_cancel₀ π hc],
    show -(π : ℂ) * Complex.I = -(π * Complex.I) by ring, Complex.exp_neg, Complex.exp_pi_mul_I]
  norm_num

/-- If `W` commutes with every `U A U⁻¹`, `U` invertible, then `W` commutes with every matrix. -/
theorem commute_all_of_commute_conj {n : Type*} [Fintype n] [DecidableEq n]
    (U W : Matrix n n ℂ) (hU : IsUnit U.det) (h : ∀ A, Commute W (U * A * U⁻¹))
    (B : Matrix n n ℂ) : Commute W B := by
  have e : U * (U⁻¹ * B * U) * U⁻¹ = B := by
    simp only [Matrix.mul_assoc, Matrix.mul_nonsing_inv _ hU, Matrix.mul_one]
    rw [← Matrix.mul_assoc, Matrix.mul_nonsing_inv _ hU, Matrix.one_mul]
  simpa only [e] using h (U⁻¹ * B * U)

/-! ## Proposition 10.10 -/

/-- `∫_a^b (1-x)⁻¹ dx = log((1-a)/(1-b))` for `a, b < 1`. -/
theorem integral_inv_one_sub {a b : ℝ} (ha : a < 1) (hb : b < 1) :
    ∫ x in a..b, (1 - x)⁻¹ = log ((1 - a) / (1 - b)) := by
  rw [intervalIntegral.integral_comp_sub_left (fun x => x⁻¹) 1]
  exact integral_inv_of_pos (by linarith) (by linarith)

/-- The lower bound of Proposition 10.10 diverges: `log((1-εe^{2δ})/(1-e^{-2δ})) → ∞` as
`δ → 0⁺`, for `ε < 1`. -/
theorem tendsto_log_ratio {ε : ℝ} (hε : ε < 1) :
    Tendsto (fun δ : ℝ => log ((1 - ε * exp (2 * δ)) / (1 - exp (-(2 * δ))))) (𝓝[>] 0) atTop := by
  have hnum : Tendsto (fun δ : ℝ => 1 - ε * exp (2 * δ)) (𝓝[>] 0) (𝓝 (1 - ε)) := by
    have : Continuous (fun δ : ℝ => 1 - ε * exp (2 * δ)) := by fun_prop
    simpa using (this.tendsto 0).mono_left nhdsWithin_le_nhds
  have hden : Tendsto (fun δ : ℝ => 1 - exp (-(2 * δ))) (𝓝[>] 0) (𝓝[>] 0) := by
    refine tendsto_nhdsWithin_iff.mpr ⟨?_, ?_⟩
    · have : Continuous (fun δ : ℝ => 1 - exp (-(2 * δ))) := by fun_prop
      simpa using (this.tendsto 0).mono_left nhdsWithin_le_nhds
    · filter_upwards [self_mem_nhdsWithin] with δ hδ
      simp only [Set.mem_Ioi] at hδ ⊢
      have : exp (-(2 * δ)) < 1 := exp_lt_one_iff.mpr (by linarith)
      linarith
  have hinv := tendsto_inv_nhdsGT_zero.comp hden
  have hprod := hnum.pos_mul_atTop (by linarith) hinv
  exact tendsto_log_atTop.comp (hprod.congr fun δ => by simp [div_eq_mul_inv])

/-! ## Section 11.3 -/

/-- Remark 11.7 (from Proposition 5.1 of Mogni): if `c ≤ wᵢ ≤ 1` then `c n ≤ ∑ wᵢ ≤ n`. -/
theorem closed_norm_bounds {n : ℕ} (w : Fin n → ℝ) {c : ℝ} (hlow : ∀ i, c ≤ w i)
    (hup : ∀ i, w i ≤ 1) : c * n ≤ ∑ i, w i ∧ ∑ i, w i ≤ n := by
  constructor
  · calc c * n = ∑ _i : Fin n, c := by simp [mul_comm]
      _ ≤ ∑ i, w i := sum_le_sum fun i _ => hlow i
  · calc ∑ i, w i ≤ ∑ _i : Fin n, (1 : ℝ) := sum_le_sum fun i _ => hup i
      _ = n := by simp

/-- A Weyl relation `A B = c (B A)` between invertible `d × d` matrices forces `c ^ d = 1`. On a
one dimensional ground space the compressed Weyl phase is therefore trivial, which is the step of
Mogni's Theorem 6.1 that the symplectic gap of Proposition 11.6(3) blocks. -/
theorem weyl_phase_pow_card {n : Type*} [Fintype n] [DecidableEq n] (A B : Matrix n n ℂ) (c : ℂ)
    (hA : A.det ≠ 0) (hB : B.det ≠ 0) (h : A * B = c • (B * A)) : c ^ Fintype.card n = 1 := by
  have hd := congrArg Matrix.det h
  rw [Matrix.det_mul, Matrix.det_smul, Matrix.det_mul] at hd
  have hne : A.det * B.det ≠ 0 := mul_ne_zero hA hB
  have h2 : c ^ Fintype.card n * (A.det * B.det) = 1 * (A.det * B.det) := by
    linear_combination -hd
  exact mul_right_cancel₀ hne h2

/-- The second difference of Proposition 11.6(1):
`∑ νₘ (‖aₘ + βₘ‖² + ‖aₘ - βₘ‖² - 2‖aₘ‖²) = 2 ∑ νₘ ‖βₘ‖²`. -/
theorem displacement_second_difference {ι : Type*} (s : Finset ι) (ν : ι → ℝ) (a β : ι → ℂ) :
    ∑ m ∈ s, ν m * (‖a m + β m‖ ^ 2 + ‖a m - β m‖ ^ 2 - 2 * ‖a m‖ ^ 2) =
      2 * ∑ m ∈ s, ν m * ‖β m‖ ^ 2 := by
  rw [mul_sum]
  refine sum_congr rfl fun m _ => ?_
  have h := parallelogram_law_with_norm ℝ (a m) (β m)
  rw [sq, sq, sq, sq]
  linear_combination ν m * h

end QuantGrav
