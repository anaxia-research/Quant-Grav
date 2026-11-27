import Mathlib
import QuantGrav.Count

/-!
# The uniform count of Theorem D (Section 8 of the paper)

At a finite resolution `F` of the polarized radiation the linearized clock is a sum of `N`
oscillators with symplectic eigenvalues `ν_k ≥ ν_*`, where `ν_* > 0` is the symplectic gap of the
clock form. Its eigenvalues are `ħ ∑ ν_k (2 n_k + 1)`. With `B = Λ / (ħ ν_*)` the occupation numbers
below `Λ` lie in the set of `n : Fin N → ℕ` with `∑ (2 n_k + 1) ≤ ⌊B⌋`. This file counts that set:

* `oddCount N B` is the number of `n : Fin N → ℕ` with `∑ (2 n_k + 1) ≤ B`;
* `sum_oddCount`: `∑_{N ≤ B} oddCount N B = fib (B + 2)` (compositions into odd parts);
* `oddCount_le_fib`: `oddCount N B ≤ fib (B + 2) - 1` for `N ≥ 1`, uniformly in `N`;
* `exists_oddCount_ge`, `exists_oddCount_ge_pos`: some `N ≤ B` (with `N ≥ 1` if `B ≥ 1`) has
  `fib (B + 2) ≤ (B + 1) oddCount N B`;
* `fib_succ_le_goldenRatio_pow`, `goldenRatio_pow_le_fib`: `φ^n` bounds for `fib`;
* `oscillator_count_le_fib`: the oscillator count with `ν_k ≥ c > 0` is at most
  `fib (⌊Λ / c⌋ + 2) - 1`, independently of the number `N` of modes;
* elementary identities for the gap bounds and the round corner.
-/

namespace QuantGrav

open Finset
open scoped goldenRatio

/-- Occupation numbers `n : Fin N → ℕ` with `∑ (2 n_k + 1) ≤ B`. -/
def oddTuples (N B : ℕ) : Finset (Fin N → ℕ) :=
  (Fintype.piFinset fun _ : Fin N => range (B + 1)).filter (fun n => ∑ k, (2 * n k + 1) ≤ B)

/-- The number of occupation numbers `n : Fin N → ℕ` with `∑ (2 n_k + 1) ≤ B`. -/
def oddCount (N B : ℕ) : ℕ := (oddTuples N B).card

theorem mem_oddTuples {N B : ℕ} {n : Fin N → ℕ} :
    n ∈ oddTuples N B ↔ ∑ k, (2 * n k + 1) ≤ B := by
  unfold oddTuples
  simp only [mem_filter, Fintype.mem_piFinset, mem_range, and_iff_right_iff_imp]
  intro h k
  have : 2 * n k + 1 ≤ ∑ j, (2 * n j + 1) :=
    single_le_sum (f := fun j => 2 * n j + 1) (fun _ _ => Nat.zero_le _) (mem_univ k)
  omega

theorem oddCount_zero (B : ℕ) : oddCount 0 B = 1 := by
  unfold oddCount
  rw [card_eq_one]
  refine ⟨Fin.elim0, ?_⟩
  ext n
  simp only [mem_oddTuples, mem_singleton, univ_eq_empty, sum_empty, zero_le, true_iff]
  funext k
  exact k.elim0

/-- No tuple of length `N > B` qualifies: each mode costs at least one unit. -/
theorem oddCount_eq_zero_of_lt {N B : ℕ} (h : B < N) : oddCount N B = 0 := by
  unfold oddCount
  rw [card_eq_zero, eq_empty_iff_forall_notMem]
  intro n hn
  rw [mem_oddTuples] at hn
  have : N ≤ ∑ k, (2 * n k + 1) := by
    calc N = ∑ _k : Fin N, 1 := by simp
      _ ≤ ∑ k, (2 * n k + 1) := sum_le_sum fun _ _ => by omega
  omega

/-- Peeling off the first mode. -/
theorem oddCount_succ (N B : ℕ) :
    oddCount (N + 1) B = ∑ m ∈ range ((B + 1) / 2), oddCount N (B - (2 * m + 1)) := by
  unfold oddCount
  rw [← card_sigma]
  refine card_nbij' (fun n => (⟨n 0, Fin.tail n⟩ : Σ _ : ℕ, Fin N → ℕ))
    (fun p => Fin.cons p.1 p.2) ?_ ?_ ?_ ?_
  · intro n hn
    rw [mem_coe, mem_oddTuples, Fin.sum_univ_succ] at hn
    rw [mem_coe, mem_sigma, mem_range, mem_oddTuples]
    refine ⟨show n 0 < (B + 1) / 2 by omega, ?_⟩
    show ∑ k, (2 * Fin.tail n k + 1) ≤ B - (2 * n 0 + 1)
    simp only [Fin.tail]
    omega
  · intro p hp
    rw [mem_coe, mem_sigma, mem_range, mem_oddTuples] at hp
    rw [mem_coe, mem_oddTuples, Fin.sum_univ_succ]
    simp only [Fin.cons_zero, Fin.cons_succ]
    omega
  · intro n _
    simp
  · intro p _
    simp

/-- The total count over all lengths, `G B = ∑_{N ≤ B} oddCount N B`. -/
def oddTotal (B : ℕ) : ℕ := ∑ N ∈ range (B + 1), oddCount N B

theorem sum_range_oddCount_of_le {B M : ℕ} (h : B + 1 ≤ M) :
    ∑ N ∈ range M, oddCount N B = oddTotal B := by
  unfold oddTotal
  symm
  refine sum_subset (range_subset_range.mpr h) ?_
  intro N hN hN'
  rw [mem_range] at hN'
  exact oddCount_eq_zero_of_lt (by omega)

theorem oddTotal_eq (B : ℕ) :
    oddTotal B = 1 + ∑ m ∈ range ((B + 1) / 2), oddTotal (B - (2 * m + 1)) := by
  have h1 : oddTotal B = ∑ N ∈ range (B + 1), oddCount N B := rfl
  rw [h1, sum_range_succ', oddCount_zero]
  simp only [oddCount_succ]
  rw [sum_comm, add_comm]
  congr 1
  refine sum_congr rfl fun m hm => ?_
  rw [mem_range] at hm
  exact sum_range_oddCount_of_le (by omega)

theorem oddTotal_add_two (B : ℕ) : oddTotal (B + 2) = oddTotal (B + 1) + oddTotal B := by
  rw [oddTotal_eq (B + 2), oddTotal_eq B]
  have h : (B + 2 + 1) / 2 = (B + 1) / 2 + 1 := by omega
  rw [h, sum_range_succ']
  have h0 : B + 2 - (2 * 0 + 1) = B + 1 := by omega
  rw [h0]
  have hs : ∀ m ∈ range ((B + 1) / 2),
      oddTotal (B + 2 - (2 * (m + 1) + 1)) = oddTotal (B - (2 * m + 1)) := by
    intro m _
    congr 1
    omega
  rw [sum_congr rfl hs]
  ring

/-- The number of compositions into odd parts: `∑_{N ≤ B} oddCount N B = fib (B + 2)`. -/
theorem sum_oddCount (B : ℕ) : ∑ N ∈ range (B + 1), oddCount N B = Nat.fib (B + 2) := by
  have key : ∀ B, oddTotal B = Nat.fib (B + 2) ∧ oddTotal (B + 1) = Nat.fib (B + 3) := by
    intro B
    induction B with
    | zero =>
      refine ⟨?_, ?_⟩
      · rw [oddTotal, sum_range_one, oddCount_zero]; rfl
      · rw [oddTotal, sum_range_succ, sum_range_one, oddCount_zero, oddCount_succ,
          sum_range_one, oddCount_zero]; rfl
    | succ n ih =>
      refine ⟨ih.2, ?_⟩
      have h2 := oddTotal_add_two n
      have hf := Nat.fib_add_two (n := n + 2)
      simp only [show n + 2 + 2 = n + 1 + 3 from by omega, show n + 2 + 1 = n + 3 from by omega]
        at hf
      simp only [show n + 1 + 1 = n + 2 from by omega]
      omega
  exact (key B).1

/-- Uniform bound: for every number `N ≥ 1` of modes, `oddCount N B ≤ fib (B + 2) - 1`. -/
theorem oddCount_le_fib {N B : ℕ} (hN : 1 ≤ N) : oddCount N B ≤ Nat.fib (B + 2) - 1 := by
  rcases lt_or_ge B N with h | h
  · rw [oddCount_eq_zero_of_lt h]; exact Nat.zero_le _
  · have hsum := sum_oddCount B
    have h2 : oddCount 0 B + oddCount N B ≤ ∑ N ∈ range (B + 1), oddCount N B := by
      have hsub : ({0, N} : Finset ℕ) ⊆ range (B + 1) := by
        intro x hx
        simp only [mem_insert, mem_singleton] at hx
        rw [mem_range]; omega
      have := sum_le_sum_of_subset (f := fun N => oddCount N B) hsub
      rwa [sum_pair (by omega)] at this
    rw [oddCount_zero] at h2
    omega

/-- Pigeonhole: some length `N ≤ B` carries at least `fib (B + 2) / (B + 1)` tuples. -/
theorem exists_oddCount_ge (B : ℕ) : ∃ N ∈ range (B + 1), Nat.fib (B + 2) ≤ (B + 1) * oddCount N B := by
  refine exists_le_of_sum_le ⟨0, by simp⟩ ?_
  rw [← mul_sum, sum_oddCount, sum_const, card_range, smul_eq_mul]

/-- `B + 1 ≤ fib (B + 2)`. -/
theorem succ_le_fib_add_two (B : ℕ) : B + 1 ≤ Nat.fib (B + 2) := by
  induction B with
  | zero => simp
  | succ n ih =>
    have h := Nat.fib_add_two (n := n + 1)
    have h1 : 1 ≤ Nat.fib (n + 1) := Nat.fib_pos.mpr (by omega)
    simp only [show n + 1 + 2 = n + 3 from by omega, show n + 1 + 1 = n + 2 from by omega] at h ⊢
    omega

/-- Pigeonhole over lengths `N ≥ 1`: for `B ≥ 1` some `1 ≤ N ≤ B` has
`fib (B + 2) ≤ (B + 1) oddCount N B`. This gives the lower bound of Theorem 8.6(2). -/
theorem exists_oddCount_ge_pos {B : ℕ} (hB : 1 ≤ B) :
    ∃ N, 1 ≤ N ∧ N ≤ B ∧ Nat.fib (B + 2) ≤ (B + 1) * oddCount N B := by
  have hs := sum_oddCount B
  rw [sum_range_succ', oddCount_zero] at hs
  obtain ⟨k, hk⟩ := Nat.exists_eq_add_of_le (succ_le_fib_add_two B)
  have hsum : ∑ i ∈ range B, oddCount (i + 1) B = B + k := by omega
  obtain ⟨N, hN, hle⟩ := exists_le_of_sum_le (s := range B) (f := fun _ => Nat.fib (B + 2))
    (g := fun N => (B + 1) * oddCount (N + 1) B) ⟨0, by rw [mem_range]; omega⟩ (by
      rw [← mul_sum, sum_const, card_range, smul_eq_mul, hsum, hk]
      nlinarith)
  rw [mem_range] at hN
  exact ⟨N + 1, by omega, by omega, hle⟩

/-- `fib (n + 1) ≤ φ ^ n`. -/
theorem fib_succ_le_goldenRatio_pow (n : ℕ) : (Nat.fib (n + 1) : ℝ) ≤ φ ^ n := by
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    rcases n with _ | _ | n
    · simp
    · show (Nat.fib 2 : ℝ) ≤ φ ^ 1
      rw [Nat.fib_two, Nat.cast_one, pow_one]
      exact Real.one_lt_goldenRatio.le
    · rw [show n + 2 + 1 = (n + 1) + 2 from rfl, Nat.fib_add_two, Nat.cast_add]
      have h1 := ih n (by omega)
      have h2 := ih (n + 1) (by omega)
      have hφ : φ ^ (n + 2) = φ ^ (n + 1) + φ ^ n := by
        have := Real.goldenRatio_pow_sub_goldenRatio_pow n
        linarith
      rw [hφ]
      linarith

/-- `φ ^ n ≤ fib (n + 2)`. -/
theorem goldenRatio_pow_le_fib (n : ℕ) : φ ^ n ≤ (Nat.fib (n + 2) : ℝ) := by
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    rcases n with _ | _ | n
    · simp
    · show φ ^ 1 ≤ (Nat.fib 3 : ℝ)
      rw [show Nat.fib 3 = 2 from rfl, pow_one, Nat.cast_ofNat]
      exact Real.goldenRatio_lt_two.le
    · have h1 := ih n (by omega)
      have h2 := ih (n + 1) (by omega)
      have hφ : φ ^ (n + 2) = φ ^ (n + 1) + φ ^ n := by
        have := Real.goldenRatio_pow_sub_goldenRatio_pow n
        linarith
      have hf : (Nat.fib (n + 2 + 2) : ℝ) = Nat.fib (n + 2) + Nat.fib (n + 1 + 2) := by
        rw [show n + 1 + 2 = n + 2 + 1 from by omega, Nat.fib_add_two (n := n + 2)]
        push_cast; ring
      rw [hφ, hf]
      linarith

/-- Oscillator states below `Λ` with symplectic eigenvalues `ν_k ≥ c > 0` (with `ħ` absorbed)
lie in `oddTuples N ⌊Λ / c⌋₊`. -/
theorem oscillator_states_subset {N : ℕ} (ν : Fin N → ℝ) {c Λ : ℝ} (hc : 0 < c)
    (hν : ∀ k, c ≤ ν k) :
    {n : Fin N → ℕ | ∑ k, ν k * (2 * (n k : ℝ) + 1) ≤ Λ} ⊆ ↑(oddTuples N ⌊Λ / c⌋₊) := by
  intro n hn
  simp only [Set.mem_ofPred_eq] at hn
  rw [mem_coe, mem_oddTuples]
  have hle : c * (∑ k, (2 * (n k : ℝ) + 1)) ≤ Λ := by
    rw [mul_sum]
    refine le_trans (sum_le_sum fun k _ => ?_) hn
    have : (0 : ℝ) ≤ 2 * (n k : ℝ) + 1 := by positivity
    exact mul_le_mul_of_nonneg_right (hν k) this
  have hB : (∑ k, (2 * (n k : ℝ) + 1)) ≤ Λ / c := by
    rw [le_div_iff₀ hc]; linarith
  have hcast : ((∑ k, (2 * n k + 1) : ℕ) : ℝ) = ∑ k, (2 * (n k : ℝ) + 1) := by
    push_cast; rfl
  rw [← hcast] at hB
  exact Nat.le_floor hB

/-- **Uniform count.** With `ν_k ≥ c > 0` and `N ≥ 1`, the number of oscillator states below
`Λ` is at most `fib (⌊Λ / c⌋₊ + 2) - 1`, a bound independent of `N`. -/
theorem oscillator_count_le_fib {N : ℕ} (hN : 1 ≤ N) (ν : Fin N → ℝ) {c Λ : ℝ} (hc : 0 < c)
    (hν : ∀ k, c ≤ ν k) :
    {n : Fin N → ℕ | ∑ k, ν k * (2 * (n k : ℝ) + 1) ≤ Λ}.ncard ≤ Nat.fib (⌊Λ / c⌋₊ + 2) - 1 := by
  calc _ ≤ (↑(oddTuples N ⌊Λ / c⌋₊) : Set (Fin N → ℕ)).ncard :=
        Set.ncard_le_ncard (oscillator_states_subset ν hc hν) (finite_toSet _)
    _ = oddCount N ⌊Λ / c⌋₊ := Set.ncard_coe_finset _
    _ ≤ _ := oddCount_le_fib hN

/-- With all `N` eigenvalues equal to `c`, the count is exactly `oddCount N ⌊Λ / c⌋₊`. -/
theorem oscillator_count_const {N : ℕ} {c Λ : ℝ} (hc : 0 < c) (hΛ : 0 ≤ Λ) :
    {n : Fin N → ℕ | ∑ k, c * (2 * (n k : ℝ) + 1) ≤ Λ}.ncard = oddCount N ⌊Λ / c⌋₊ := by
  have hset : {n : Fin N → ℕ | ∑ k, c * (2 * (n k : ℝ) + 1) ≤ Λ} = ↑(oddTuples N ⌊Λ / c⌋₊) := by
    ext n
    simp only [Set.mem_ofPred_eq, mem_coe, mem_oddTuples]
    have hcast : ((∑ k, (2 * n k + 1) : ℕ) : ℝ) = ∑ k, (2 * (n k : ℝ) + 1) := by
      push_cast; rfl
    rw [← mul_sum, ← hcast, Nat.le_floor_iff (div_nonneg hΛ hc.le), le_div_iff₀ hc, mul_comm]
  rw [hset, Set.ncard_coe_finset]
  rfl

/-! ## Elementary inequalities behind the gap bounds -/

/-- Arithmetic and geometric means: `√(a b) ≤ (a + b) / 2` for `a, b ≥ 0`. -/
theorem sqrt_mul_le_half_add {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) :
    Real.sqrt (a * b) ≤ (a + b) / 2 := by
  rw [Real.sqrt_le_left (by positivity)]
  nlinarith [sq_nonneg (a - b)]

/-- The symplectic eigenvalue `√(ac - b²)/|s|` of a positive form on a symplectic plane is at most
`√(ac)/|s|`. -/
theorem sympl_eig_two_le {a b c s : ℝ} :
    Real.sqrt (a * c - b ^ 2) / |s| ≤ Real.sqrt (a * c) / |s| := by
  apply div_le_div_of_nonneg_right _ (abs_nonneg s)
  exact Real.sqrt_le_sqrt (by nlinarith [sq_nonneg b])

/-- Lower gap bound: from `|σ| ≤ (v₀² T / π) x y`, `ε x² ≤ q₁`, `ε y² ≤ q₂` follows
`|σ| ≤ (v₀² T / (π ε)) √(q₁ q₂)`. -/
theorem gap_lower {σ x y q₁ q₂ v₀ T ε : ℝ} (hx : 0 ≤ x) (hy : 0 ≤ y) (hε : 0 < ε)
    (hT : 0 ≤ T) (hσ : |σ| ≤ v₀ ^ 2 * T / Real.pi * (x * y)) (h₁ : ε * x ^ 2 ≤ q₁)
    (h₂ : ε * y ^ 2 ≤ q₂) :
    |σ| ≤ v₀ ^ 2 * T / (Real.pi * ε) * Real.sqrt (q₁ * q₂) := by
  have hxy : ε * (x * y) ≤ Real.sqrt (q₁ * q₂) := by
    rw [show ε * (x * y) = Real.sqrt ((ε * x ^ 2) * (ε * y ^ 2)) by
      rw [show (ε * x ^ 2) * (ε * y ^ 2) = (ε * (x * y)) ^ 2 by ring]
      exact (Real.sqrt_sq (by positivity)).symm]
    exact Real.sqrt_le_sqrt (mul_le_mul h₁ h₂ (by positivity) (le_trans (by positivity) h₁))
  have hc : 0 ≤ v₀ ^ 2 * T / Real.pi := by positivity
  calc |σ| ≤ v₀ ^ 2 * T / Real.pi * (x * y) := hσ
    _ = v₀ ^ 2 * T / (Real.pi * ε) * (ε * (x * y)) := by field_simp
    _ ≤ v₀ ^ 2 * T / (Real.pi * ε) * Real.sqrt (q₁ * q₂) :=
        mul_le_mul_of_nonneg_left hxy (by positivity)

/-- Upper gap bound: the test pair with `k = π / T` gives `v₀ (2 k²) / (k ε²) = 2 π v₀ / (ε² T)`. -/
theorem gap_upper_value {v₀ ε T : ℝ} (hε : ε ≠ 0) (hT : T ≠ 0) :
    v₀ * ((Real.pi / T) ^ 2 + (Real.pi / T) ^ 2) / ((Real.pi / T) * ε ^ 2) =
      2 * Real.pi * v₀ / (ε ^ 2 * T) := by
  have hπ : Real.pi ≠ 0 := Real.pi_ne_zero
  field_simp
  ring

/-- Round corner: with `a = √(4π A)` and `ℓ = (1 + δ)(1 - ε)√(A / 4π)`,
`ℓ a - (1 - ε) A = δ (1 - ε) A`. -/
theorem round_corner_budget {A δ ε : ℝ} (hA : 0 ≤ A) :
    (1 + δ) * (1 - ε) * Real.sqrt (A / (4 * Real.pi)) * Real.sqrt (4 * Real.pi * A) -
      (1 - ε) * A = δ * (1 - ε) * A := by
  have h : Real.sqrt (A / (4 * Real.pi)) * Real.sqrt (4 * Real.pi * A) = A := by
    rw [← Real.sqrt_mul (by positivity), show A / (4 * Real.pi) * (4 * Real.pi * A) = A ^ 2 by
      field_simp]
    exact Real.sqrt_sq hA
  calc (1 + δ) * (1 - ε) * Real.sqrt (A / (4 * Real.pi)) * Real.sqrt (4 * Real.pi * A) -
        (1 - ε) * A = (1 + δ) * (1 - ε) * (Real.sqrt (A / (4 * Real.pi)) *
          Real.sqrt (4 * Real.pi * A)) - (1 - ε) * A := by ring
    _ = δ * (1 - ε) * A := by rw [h]; ring

/-- Cauchy–Schwarz for the corner: `a² ≤ 4π A` gives `ℓ a - (1 - ε) A ≤ ℓ √(4π A) - (1 - ε) A`. -/
theorem budget_le_round {ℓ a A ε : ℝ} (hℓ : 0 ≤ ℓ) (hcs : a ^ 2 ≤ 4 * Real.pi * A) :
    ℓ * a - (1 - ε) * A ≤ ℓ * Real.sqrt (4 * Real.pi * A) - (1 - ε) * A := by
  have : a ≤ Real.sqrt (4 * Real.pi * A) := Real.le_sqrt_of_sq_le hcs
  nlinarith

end QuantGrav
