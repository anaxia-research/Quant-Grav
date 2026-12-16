import Mathlib

/-!
# Convergence of the turn-counter chart (Section 10.10)

Formal versions of the scalar steps behind Theorem 10.28, which proves that the series of the
turn-counter chart converges on a ball of data:

* the Cauchy factor `m (1 + 1/(m-1))^(m-1) ≤ e m` of the derivative of a homogeneous polynomial;
* `∑_{i ≤ n} 1/i² ≤ 33/20` and `∑_{i ≤ n} 1/i ≤ (n+1)/2`;
* the convolution bound `∑_{i+j=k} 1/(i²j²) ≤ 5.3/k²`;
* the factorial bounds `24 k³ ≤ (2k+2)!` and `180 (3k+1) k² ≤ 7 (2k+2)!` for the coefficients
  `τ_k = 1/(2k+2)!` and `ω̂_k = 2(3k+1)/(2k+2)!` of the exact form;
* the majorant induction: any nonnegative sequences `n_k`, `γ_k` that satisfy the recursive
  inequalities of the proof obey `n_k ≤ N ρ^k k⁻³` and `γ_k ≤ 8eN ρ^k k⁻²`, with `ρ = 1/(12N)`;
* the numerical constants of the theorem.
-/

namespace QuantGrav

namespace ChartConvergence

open Real Finset

/-! ## The Cauchy factor -/

/-- The factor of the Cauchy estimate: `m (1 + 1/(m-1))^(m-1) ≤ e m` for `m ≥ 2`. -/
theorem cauchy_factor (m : ℕ) (hm : 2 ≤ m) :
    (m : ℝ) * (1 + 1 / ((m : ℝ) - 1)) ^ (m - 1) ≤ Real.exp 1 * m := by
  have hm1 : (1 : ℝ) ≤ ((m - 1 : ℕ) : ℝ) := by
    have : 1 ≤ m - 1 := by omega
    exact_mod_cast this
  have hcast : ((m - 1 : ℕ) : ℝ) = (m : ℝ) - 1 := by
    rw [Nat.cast_sub (by omega : 1 ≤ m)]; simp
  have hpos : (0 : ℝ) < (m : ℝ) - 1 := by rw [← hcast]; linarith
  have hx : 1 + 1 / ((m : ℝ) - 1) ≤ Real.exp (1 / ((m : ℝ) - 1)) := by
    have := Real.add_one_le_exp (1 / ((m : ℝ) - 1)); linarith
  have hpow : (1 + 1 / ((m : ℝ) - 1)) ^ (m - 1) ≤ Real.exp (1 / ((m : ℝ) - 1)) ^ (m - 1) :=
    pow_le_pow_left₀ (by positivity) hx _
  have hexp : Real.exp (1 / ((m : ℝ) - 1)) ^ (m - 1) = Real.exp 1 := by
    rw [← Real.exp_nat_mul, hcast]; congr 1; field_simp
  have hm0 : (0 : ℝ) ≤ m := by positivity
  calc (m : ℝ) * (1 + 1 / ((m : ℝ) - 1)) ^ (m - 1)
      ≤ (m : ℝ) * Real.exp 1 := by rw [← hexp]; exact mul_le_mul_of_nonneg_left hpow hm0
    _ = Real.exp 1 * m := by ring

/-! ## Two sums -/

/-- `∑_{i=1}^n 1/i² ≤ 33/20 - 1/(n + 1/2)` for `n ≥ 2`, by `1/(n+1)² ≤ 1/(n+½) - 1/(n+3/2)`. -/
theorem inv_sq_sum_tele (n : ℕ) (hn : 2 ≤ n) :
    ∑ i ∈ Icc 1 n, 1 / ((i : ℝ) ^ 2) ≤ 33 / 20 - 1 / ((n : ℝ) + 1 / 2) := by
  induction n, hn using Nat.le_induction with
  | base => norm_num [Finset.sum_Icc_succ_top]
  | succ n hn ih =>
    rw [Finset.sum_Icc_succ_top (by omega)]
    have hn' : (2 : ℝ) ≤ n := by exact_mod_cast hn
    have key : 1 / (((n + 1 : ℕ) : ℝ) ^ 2) ≤ 1 / ((n : ℝ) + 1 / 2) - 1 / (((n + 1 : ℕ) : ℝ) + 1 / 2) := by
      push_cast
      rw [div_sub_div _ _ (by positivity) (by positivity), div_le_div_iff₀ (by positivity) (by positivity)]
      nlinarith
    linarith

/-- `∑_{i=1}^n 1/i² ≤ 33/20` for every `n`. -/
theorem inv_sq_sum_le (n : ℕ) : ∑ i ∈ Icc 1 n, 1 / ((i : ℝ) ^ 2) ≤ 33 / 20 := by
  rcases Nat.lt_or_ge n 2 with h | h
  · interval_cases n <;> norm_num
  · have := inv_sq_sum_tele n h
    have : 0 < 1 / ((n : ℝ) + 1 / 2) := by positivity
    linarith

/-- `∑_{i=1}^n 1/i ≤ (n+1)/2`. -/
theorem harmonic_le (n : ℕ) : ∑ i ∈ Icc 1 n, 1 / (i : ℝ) ≤ ((n : ℝ) + 1) / 2 := by
  rcases Nat.eq_zero_or_pos n with h | h
  · subst h; norm_num
  · induction n, (show 1 ≤ n from h) using Nat.le_induction with
    | base => norm_num
    | succ n hn ih =>
      rw [Finset.sum_Icc_succ_top (by omega)]
      have ih' := ih (by omega)
      have hn' : (1 : ℝ) ≤ n := by exact_mod_cast hn
      have : 1 / (((n + 1 : ℕ) : ℝ)) ≤ 1 / 2 := by
        push_cast; rw [div_le_div_iff₀ (by positivity) (by norm_num)]; linarith
      push_cast at this ⊢
      linarith

/-! ## The convolution bound -/

/-- For `i + j = k`, `1/(i²j²) = (1/k²)(1/i² + 1/j² + (2/k)(1/i + 1/j))`. -/
theorem conv_identity (i j : ℝ) (hi : 0 < i) (hj : 0 < j) :
    1 / (i ^ 2 * j ^ 2) = 1 / (i + j) ^ 2 * (1 / i ^ 2 + 1 / j ^ 2 + 2 / (i + j) * (1 / i + 1 / j)) := by
  field_simp
  ring

/-- The convolution bound `∑_{i+j=k, i,j ≥ 1} 1/(i²j²) ≤ 5.3/k²`. -/
theorem conv_bound (k : ℕ) (hk : 2 ≤ k) :
    ∑ i ∈ Ico 1 k, 1 / ((i : ℝ) ^ 2 * (((k - i : ℕ) : ℝ)) ^ 2) ≤ 53 / 10 / (k : ℝ) ^ 2 := by
  have hk0 : (0 : ℝ) < k := Nat.cast_pos.mpr (by omega)
  -- rewrite each term with the identity
  have hterm : ∀ i ∈ Ico 1 k, 1 / ((i : ℝ) ^ 2 * (((k - i : ℕ) : ℝ)) ^ 2)
      = 1 / (k : ℝ) ^ 2 * (1 / (i : ℝ) ^ 2 + 1 / (((k - i : ℕ) : ℝ)) ^ 2
          + 2 / (k : ℝ) * (1 / (i : ℝ) + 1 / (((k - i : ℕ) : ℝ)))) := by
    intro i hi
    rw [Finset.mem_Ico] at hi
    have hi0 : (0 : ℝ) < i := by exact_mod_cast hi.1
    have hj0 : (0 : ℝ) < ((k - i : ℕ) : ℝ) := by
      have : 0 < k - i := by omega
      exact_mod_cast this
    have hsum : (i : ℝ) + ((k - i : ℕ) : ℝ) = k := by
      rw [Nat.cast_sub (by omega)]; ring
    rw [conv_identity _ _ hi0 hj0, hsum]
  rw [Finset.sum_congr rfl hterm, ← Finset.mul_sum]
  -- reflect the sums over `k - i`
  have refl : ∀ f : ℕ → ℝ, ∑ i ∈ Ico 1 k, f (k - i) = ∑ i ∈ Ico 1 k, f i := by
    intro f
    rw [Finset.sum_Ico_reflect f 1 (by omega : k ≤ k + 1)]
    congr 1
    · congr 1; omega
  have hIco : Ico 1 k = Icc 1 (k - 1) := by
    ext x; simp [Finset.mem_Ico, Finset.mem_Icc]; omega
  have s2 : ∑ i ∈ Ico 1 k, 1 / ((i : ℝ) ^ 2) ≤ 33 / 20 := by
    rw [hIco]; exact inv_sq_sum_le _
  have s1 : ∑ i ∈ Ico 1 k, 1 / (i : ℝ) ≤ (k : ℝ) / 2 := by
    rw [hIco]
    have := harmonic_le (k - 1)
    rw [Nat.cast_sub (by omega)] at this
    simpa using this
  have r2 := refl (fun i => 1 / ((i : ℝ) ^ 2))
  have r1 := refl (fun i => 1 / (i : ℝ))
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_add_distrib, r2, r1]
  have hk2 : (0 : ℝ) < (k : ℝ) ^ 2 := by positivity
  have inner : ∑ i ∈ Ico 1 k, 1 / (i : ℝ) ^ 2 + ∑ i ∈ Ico 1 k, 1 / (i : ℝ) ^ 2
      + 2 / (k : ℝ) * (∑ i ∈ Ico 1 k, 1 / (i : ℝ) + ∑ i ∈ Ico 1 k, 1 / (i : ℝ)) ≤ 53 / 10 := by
    have h2k : 2 / (k : ℝ) * ((k : ℝ) / 2 + (k : ℝ) / 2) = 2 := by field_simp; ring
    have hmono : 2 / (k : ℝ) * (∑ i ∈ Ico 1 k, 1 / (i : ℝ) + ∑ i ∈ Ico 1 k, 1 / (i : ℝ))
        ≤ 2 / (k : ℝ) * ((k : ℝ) / 2 + (k : ℝ) / 2) :=
      mul_le_mul_of_nonneg_left (by linarith) (by positivity)
    linarith
  calc 1 / (k : ℝ) ^ 2 * (∑ i ∈ Ico 1 k, 1 / (i : ℝ) ^ 2 + ∑ i ∈ Ico 1 k, 1 / (i : ℝ) ^ 2
        + 2 / (k : ℝ) * (∑ i ∈ Ico 1 k, 1 / (i : ℝ) + ∑ i ∈ Ico 1 k, 1 / (i : ℝ)))
      ≤ 1 / (k : ℝ) ^ 2 * (53 / 10) := mul_le_mul_of_nonneg_left inner (by positivity)
    _ = 53 / 10 / (k : ℝ) ^ 2 := by ring

/-! ## Factorial bounds for the coefficients of the exact form -/

/-- `24 k³ ≤ (2k+2)!` for `k ≥ 1`, so `τ_k k³ ≤ 1/24`. -/
theorem tau_factorial (k : ℕ) (hk : 1 ≤ k) : 24 * k ^ 3 ≤ (2 * k + 2).factorial := by
  induction k, hk using Nat.le_induction with
  | base => decide
  | succ k hk ih =>
    have e : 2 * (k + 1) + 2 = (2 * k + 2) + 1 + 1 := by ring
    rw [e, Nat.factorial_succ, Nat.factorial_succ]
    have h1 : 24 * (k + 1) ^ 3 ≤ (2 * k + 2 + 1 + 1) * ((2 * k + 2 + 1) * (24 * k ^ 3)) := by
      have h8 : (k + 1) ^ 3 ≤ 8 * k ^ 3 := by
        calc (k + 1) ^ 3 ≤ (2 * k) ^ 3 := Nat.pow_le_pow_left (by omega) 3
          _ = 8 * k ^ 3 := by ring
      have h30 : 8 ≤ (2 * k + 2 + 1 + 1) * (2 * k + 2 + 1) := by nlinarith
      calc 24 * (k + 1) ^ 3 ≤ 8 * (24 * k ^ 3) := by omega
        _ ≤ ((2 * k + 2 + 1 + 1) * (2 * k + 2 + 1)) * (24 * k ^ 3) := Nat.mul_le_mul_right _ h30
        _ = (2 * k + 2 + 1 + 1) * ((2 * k + 2 + 1) * (24 * k ^ 3)) := by ring
    calc 24 * (k + 1) ^ 3 ≤ (2 * k + 2 + 1 + 1) * ((2 * k + 2 + 1) * (24 * k ^ 3)) := h1
      _ ≤ (2 * k + 2 + 1 + 1) * ((2 * k + 2 + 1) * (2 * k + 2).factorial) := by
          apply Nat.mul_le_mul_left; apply Nat.mul_le_mul_left; exact ih

/-- `180 (3k+1) k² ≤ 7 (2k+2)!` for `k ≥ 2`, so `ω̂_k k² ≤ 7/90`. -/
theorem omega_factorial (k : ℕ) (hk : 2 ≤ k) : 180 * (3 * k + 1) * k ^ 2 ≤ 7 * (2 * k + 2).factorial := by
  induction k, hk using Nat.le_induction with
  | base => decide
  | succ k hk ih =>
    have e : 2 * (k + 1) + 2 = (2 * k + 2) + 1 + 1 := by ring
    rw [e, Nat.factorial_succ, Nat.factorial_succ]
    have h1 : 180 * (3 * (k + 1) + 1) * (k + 1) ^ 2
        ≤ (2 * k + 2 + 1 + 1) * ((2 * k + 2 + 1) * (180 * (3 * k + 1) * k ^ 2)) := by
      have h4 : (k + 1) ^ 2 ≤ 4 * k ^ 2 := by
        calc (k + 1) ^ 2 ≤ (2 * k) ^ 2 := Nat.pow_le_pow_left (by omega) 2
          _ = 4 * k ^ 2 := by ring
      have h3 : 3 * (k + 1) + 1 ≤ 2 * (3 * k + 1) := by omega
      have h56 : 8 ≤ (2 * k + 2 + 1 + 1) * (2 * k + 2 + 1) := by nlinarith
      calc 180 * (3 * (k + 1) + 1) * (k + 1) ^ 2 ≤ 180 * (2 * (3 * k + 1)) * (4 * k ^ 2) :=
            Nat.mul_le_mul (Nat.mul_le_mul_left _ h3) h4
        _ = 8 * (180 * (3 * k + 1) * k ^ 2) := by ring
        _ ≤ ((2 * k + 2 + 1 + 1) * (2 * k + 2 + 1)) * (180 * (3 * k + 1) * k ^ 2) :=
            Nat.mul_le_mul_right _ h56
        _ = (2 * k + 2 + 1 + 1) * ((2 * k + 2 + 1) * (180 * (3 * k + 1) * k ^ 2)) := by ring
    calc 180 * (3 * (k + 1) + 1) * (k + 1) ^ 2
        ≤ (2 * k + 2 + 1 + 1) * ((2 * k + 2 + 1) * (180 * (3 * k + 1) * k ^ 2)) := h1
      _ ≤ (2 * k + 2 + 1 + 1) * ((2 * k + 2 + 1) * (7 * (2 * k + 2).factorial)) := by
          apply Nat.mul_le_mul_left; apply Nat.mul_le_mul_left; exact ih
      _ = 7 * ((2 * k + 2 + 1 + 1) * ((2 * k + 2 + 1) * (2 * k + 2).factorial)) := by ring

/-! ## The majorant induction -/

/-- The term bound of the convolution: if `n_i ≤ N ρ^i i⁻³` and `γ_j ≤ G ρ^j j⁻²`, then
`(2i+1)/(2k+2) γ_{k-i} n_i ≤ (3/(2k)) N G ρ^k /(i² (k-i)²)`. -/
theorem term_bound (N G ρ : ℝ) (_hN : 0 ≤ N) (_hG : 0 ≤ G) (hρ : 0 < ρ) (k i : ℕ) (hi : 1 ≤ i) (hik : i < k)
    (ni gj : ℝ) (hni0 : 0 ≤ ni) (hgj0 : 0 ≤ gj)
    (hni : ni ≤ N * ρ ^ i / (i : ℝ) ^ 3) (hgj : gj ≤ G * ρ ^ (k - i) / ((k - i : ℕ) : ℝ) ^ 2) :
    (2 * (i : ℝ) + 1) / (2 * (k : ℝ) + 2) * gj * ni
      ≤ 3 / (2 * (k : ℝ)) * (N * G * ρ ^ k) * (1 / ((i : ℝ) ^ 2 * ((k - i : ℕ) : ℝ) ^ 2)) := by
  have hi0 : (1 : ℝ) ≤ i := by exact_mod_cast hi
  have hk0 : (0 : ℝ) < k := Nat.cast_pos.mpr (by omega)
  have hj0 : (0 : ℝ) < ((k - i : ℕ) : ℝ) := Nat.cast_pos.mpr (by omega)
  have hρk : ρ ^ k = ρ ^ (k - i) * ρ ^ i := by rw [← pow_add]; congr 1; omega
  have hw : (2 * (i : ℝ) + 1) / (2 * (k : ℝ) + 2) ≤ 3 * i / (2 * k) := by
    rw [div_le_div_iff₀ (by positivity) (by positivity)]; nlinarith
  have hprod : gj * ni ≤ (G * ρ ^ (k - i) / ((k - i : ℕ) : ℝ) ^ 2) * (N * ρ ^ i / (i : ℝ) ^ 3) :=
    mul_le_mul hgj hni hni0 (by positivity)
  calc (2 * (i : ℝ) + 1) / (2 * (k : ℝ) + 2) * gj * ni
      = (2 * (i : ℝ) + 1) / (2 * (k : ℝ) + 2) * (gj * ni) := by ring
    _ ≤ 3 * i / (2 * k) * ((G * ρ ^ (k - i) / ((k - i : ℕ) : ℝ) ^ 2) * (N * ρ ^ i / (i : ℝ) ^ 3)) :=
        mul_le_mul hw hprod (by positivity) (by positivity)
    _ = 3 / (2 * (k : ℝ)) * (N * G * ρ ^ k) * (1 / ((i : ℝ) ^ 2 * ((k - i : ℕ) : ℝ) ^ 2)) := by
        rw [hρk]; field_simp

/-- The term bound of the second convolution: `(2b+1) n_b γ_{k-b} ≤ 3 N G ρ^k /(b² (k-b)²)`. -/
theorem term_bound_g (N G ρ : ℝ) (_hN : 0 ≤ N) (_hG : 0 ≤ G) (hρ : 0 < ρ) (k b : ℕ) (hb : 1 ≤ b)
    (hbk : b < k) (nb gj : ℝ) (hnb0 : 0 ≤ nb) (hgj0 : 0 ≤ gj)
    (hnb : nb ≤ N * ρ ^ b / (b : ℝ) ^ 3) (hgj : gj ≤ G * ρ ^ (k - b) / ((k - b : ℕ) : ℝ) ^ 2) :
    (2 * (b : ℝ) + 1) * nb * gj ≤ 3 * (N * G * ρ ^ k) * (1 / ((b : ℝ) ^ 2 * ((k - b : ℕ) : ℝ) ^ 2)) := by
  have hb0 : (1 : ℝ) ≤ b := by exact_mod_cast hb
  have hj0 : (0 : ℝ) < ((k - b : ℕ) : ℝ) := Nat.cast_pos.mpr (by omega)
  have hρk : ρ ^ k = ρ ^ b * ρ ^ (k - b) := by rw [← pow_add]; congr 1; omega
  have hw : 2 * (b : ℝ) + 1 ≤ 3 * b := by linarith
  have hprod : nb * gj ≤ (N * ρ ^ b / (b : ℝ) ^ 3) * (G * ρ ^ (k - b) / ((k - b : ℕ) : ℝ) ^ 2) :=
    mul_le_mul hnb hgj hgj0 (by positivity)
  calc (2 * (b : ℝ) + 1) * nb * gj = (2 * (b : ℝ) + 1) * (nb * gj) := by ring
    _ ≤ 3 * b * ((N * ρ ^ b / (b : ℝ) ^ 3) * (G * ρ ^ (k - b) / ((k - b : ℕ) : ℝ) ^ 2)) :=
        mul_le_mul hw hprod (by positivity) (by positivity)
    _ = 3 * (N * G * ρ ^ k) * (1 / ((b : ℝ) ^ 2 * ((k - b : ℕ) : ℝ) ^ 2)) := by
        rw [hρk]; field_simp

/-- The majorant induction of Theorem 10.28. Let `N > 0`, `ρ = 1/(12N)`, `G = 8eN`, and let the
constants `A`, `B` obey `7.95 A G ≤ 0.49` and `15.9 e B N ≤ 0.11`. If nonnegative sequences `n`, `γ`
satisfy `n₁ ≤ 1/24` and the recursive inequalities of the proof, then for every `k ≥ 1`
`n_k ≤ N ρ^k / k³` and `γ_k ≤ G ρ^k / k²`. -/
theorem majorant (A B N : ℝ) (hA : 0 ≤ A) (hB : 0 ≤ B) (hN : 0 < N) (hN1 : N ≤ 1 / 12)
    (hAG : 795 / 100 * A * (8 * Real.exp 1 * N) ≤ 49 / 100)
    (hBN : 159 / 10 * Real.exp 1 * B * N ≤ 11 / 100)
    (n γ : ℕ → ℝ) (hn0 : ∀ k, 0 ≤ n k) (hg0 : ∀ k, 0 ≤ γ k) (hn1 : n 1 ≤ 1 / 24)
    (hn : ∀ k, 2 ≤ k → n k ≤ 1 / ((2 * k + 2).factorial : ℝ)
        + A * ∑ i ∈ Ico 1 k, (2 * (i : ℝ) + 1) / (2 * (k : ℝ) + 2) * γ (k - i) * n i)
    (hg : ∀ k, 1 ≤ k → γ k ≤ 2 * (3 * (k : ℝ) + 1) / ((2 * k + 2).factorial : ℝ)
        + Real.exp 1 * (2 * (k : ℝ) + 1) * n k
        + Real.exp 1 * B * ∑ b ∈ Ico 1 k, (2 * (b : ℝ) + 1) * n b * γ (k - b)) :
    ∀ k, 1 ≤ k → n k ≤ N * (1 / (12 * N)) ^ k / (k : ℝ) ^ 3
      ∧ γ k ≤ 8 * Real.exp 1 * N * (1 / (12 * N)) ^ k / (k : ℝ) ^ 2 := by
  set ρ := 1 / (12 * N) with hρdef
  set G := 8 * Real.exp 1 * N with hGdef
  have he : (2.7 : ℝ) < Real.exp 1 := by have := Real.exp_one_gt_d9; linarith
  have he' : Real.exp 1 < 2.72 := by have := Real.exp_one_lt_d9; linarith
  have hρpos : 0 < ρ := by positivity
  have hρ1 : 1 ≤ ρ := by rw [hρdef, le_div_iff₀ (by positivity)]; linarith
  have hNρ : N * ρ = 1 / 12 := by rw [hρdef]; field_simp
  have hG0 : 0 ≤ G := by positivity
  have hGρ : G * ρ = 2 * Real.exp 1 / 3 := by rw [hGdef, mul_assoc, hNρ]; ring
  intro k hk
  induction k using Nat.strong_induction_on with
  | _ k ih =>
  -- the bound for n k
  have hnk : n k ≤ N * ρ ^ k / (k : ℝ) ^ 3 := by
    rcases Nat.lt_or_ge k 2 with h1 | h2
    · have : k = 1 := by omega
      subst this
      simp only [Nat.cast_one, one_pow, div_one, pow_one]
      rw [hNρ]; linarith
    · have hk0 : (0 : ℝ) < k := Nat.cast_pos.mpr (by omega)
      -- the convolution sum
      have hsum : ∑ i ∈ Ico 1 k, (2 * (i : ℝ) + 1) / (2 * (k : ℝ) + 2) * γ (k - i) * n i
          ≤ 3 / (2 * (k : ℝ)) * (N * G * ρ ^ k) * (53 / 10 / (k : ℝ) ^ 2) := by
        calc ∑ i ∈ Ico 1 k, (2 * (i : ℝ) + 1) / (2 * (k : ℝ) + 2) * γ (k - i) * n i
            ≤ ∑ i ∈ Ico 1 k, 3 / (2 * (k : ℝ)) * (N * G * ρ ^ k)
                * (1 / ((i : ℝ) ^ 2 * ((k - i : ℕ) : ℝ) ^ 2)) := by
              apply Finset.sum_le_sum
              intro i hi
              rw [Finset.mem_Ico] at hi
              exact term_bound N G ρ hN.le hG0 hρpos k i hi.1 hi.2 (n i) (γ (k - i)) (hn0 i) (hg0 _)
                ((ih i hi.2 hi.1).1) ((ih (k - i) (by omega) (by omega)).2)
          _ = 3 / (2 * (k : ℝ)) * (N * G * ρ ^ k)
                * ∑ i ∈ Ico 1 k, 1 / ((i : ℝ) ^ 2 * ((k - i : ℕ) : ℝ) ^ 2) := by
              rw [Finset.mul_sum]
          _ ≤ 3 / (2 * (k : ℝ)) * (N * G * ρ ^ k) * (53 / 10 / (k : ℝ) ^ 2) :=
              mul_le_mul_of_nonneg_left (conv_bound k h2) (by positivity)
      -- the inhomogeneous term
      have htau : 1 / ((2 * k + 2).factorial : ℝ) ≤ (1 / 2) * (N * ρ ^ k / (k : ℝ) ^ 3) := by
        have hf : (24 * (k : ℝ) ^ 3) ≤ ((2 * k + 2).factorial : ℝ) := by
          exact_mod_cast tau_factorial k (by omega)
        have hρk : ρ ≤ ρ ^ k := by
          calc ρ = ρ ^ 1 := (pow_one ρ).symm
            _ ≤ ρ ^ k := pow_le_pow_right₀ hρ1 (by omega)
        rw [div_le_iff₀ (by positivity)]
        have : (1 / 2) * (N * ρ ^ k / (k : ℝ) ^ 3) * ((2 * k + 2).factorial : ℝ)
            ≥ (1 / 2) * (N * ρ / (k : ℝ) ^ 3) * (24 * (k : ℝ) ^ 3) := by
          apply mul_le_mul _ hf (by positivity) (by positivity)
          apply mul_le_mul_of_nonneg_left _ (by norm_num)
          apply div_le_div_of_nonneg_right _ (by positivity)
          exact mul_le_mul_of_nonneg_left hρk hN.le
        have h2 : (1 / 2) * (N * ρ / (k : ℝ) ^ 3) * (24 * (k : ℝ) ^ 3) = 1 := by
          rw [show (1 / 2 : ℝ) * (N * ρ / (k : ℝ) ^ 3) * (24 * (k : ℝ) ^ 3) = 12 * (N * ρ) by
            field_simp; ring, hNρ]
          norm_num
        linarith
      have hmain : A * (3 / (2 * (k : ℝ)) * (N * G * ρ ^ k) * (53 / 10 / (k : ℝ) ^ 2))
          ≤ 49 / 100 * (N * ρ ^ k / (k : ℝ) ^ 3) := by
        have : A * (3 / (2 * (k : ℝ)) * (N * G * ρ ^ k) * (53 / 10 / (k : ℝ) ^ 2))
            = (795 / 100 * A * G) * (N * ρ ^ k / (k : ℝ) ^ 3) := by
          field_simp; ring
        rw [this]
        apply mul_le_mul_of_nonneg_right _ (by positivity)
        rw [hGdef]; linarith
      calc n k ≤ 1 / ((2 * k + 2).factorial : ℝ)
            + A * ∑ i ∈ Ico 1 k, (2 * (i : ℝ) + 1) / (2 * (k : ℝ) + 2) * γ (k - i) * n i := hn k h2
        _ ≤ (1 / 2) * (N * ρ ^ k / (k : ℝ) ^ 3)
            + A * (3 / (2 * (k : ℝ)) * (N * G * ρ ^ k) * (53 / 10 / (k : ℝ) ^ 2)) := by
            gcongr
        _ ≤ N * ρ ^ k / (k : ℝ) ^ 3 := by
            have : 0 ≤ N * ρ ^ k / (k : ℝ) ^ 3 := by positivity
            linarith
  refine ⟨hnk, ?_⟩
  have hk0 : (0 : ℝ) < k := Nat.cast_pos.mpr (by omega)
  have hρk : ρ ≤ ρ ^ k := by
    calc ρ = ρ ^ 1 := (pow_one ρ).symm
      _ ≤ ρ ^ k := pow_le_pow_right₀ hρ1 (by omega)
  have hGk : 2 * Real.exp 1 / 3 ≤ G * ρ ^ k := by
    rw [← hGρ]; exact mul_le_mul_of_nonneg_left hρk hG0
  -- the convolution
  have hS : ∑ b ∈ Ico 1 k, (2 * (b : ℝ) + 1) * n b * γ (k - b)
      ≤ 3 * (N * G * ρ ^ k) * (53 / 10 / (k : ℝ) ^ 2) := by
    rcases Nat.lt_or_ge k 2 with h1 | h2
    · have : k = 1 := by omega
      subst this; simp; positivity
    · calc ∑ b ∈ Ico 1 k, (2 * (b : ℝ) + 1) * n b * γ (k - b)
          ≤ ∑ b ∈ Ico 1 k, 3 * (N * G * ρ ^ k) * (1 / ((b : ℝ) ^ 2 * ((k - b : ℕ) : ℝ) ^ 2)) := by
            apply Finset.sum_le_sum
            intro b hb
            rw [Finset.mem_Ico] at hb
            exact term_bound_g N G ρ hN.le hG0 hρpos k b hb.1 hb.2 (n b) (γ (k - b)) (hn0 b) (hg0 _)
              ((ih b hb.2 hb.1).1) ((ih (k - b) (by omega) (by omega)).2)
        _ = 3 * (N * G * ρ ^ k) * ∑ b ∈ Ico 1 k, 1 / ((b : ℝ) ^ 2 * ((k - b : ℕ) : ℝ) ^ 2) := by
            rw [Finset.mul_sum]
        _ ≤ 3 * (N * G * ρ ^ k) * (53 / 10 / (k : ℝ) ^ 2) :=
            mul_le_mul_of_nonneg_left (conv_bound k h2) (by positivity)
  -- the coefficient of the exact form
  have hω : 2 * (3 * (k : ℝ) + 1) / ((2 * k + 2).factorial : ℝ) ≤ (1 / 2) * (G * ρ ^ k / (k : ℝ) ^ 2) := by
    rcases Nat.lt_or_ge k 2 with h1 | h2
    · have : k = 1 := by omega
      subst this
      norm_num [Nat.factorial]
      have : (2 * Real.exp 1 / 3) ≤ G * ρ := by rw [hGρ]
      nlinarith
    · have hf : 180 * (3 * (k : ℝ) + 1) * (k : ℝ) ^ 2 ≤ 7 * ((2 * k + 2).factorial : ℝ) := by
        exact_mod_cast omega_factorial k h2
      have hfac : (0 : ℝ) < ((2 * k + 2).factorial : ℝ) := by positivity
      have hstep : 2 * (3 * (k : ℝ) + 1) / ((2 * k + 2).factorial : ℝ) ≤ 7 / 90 / (k : ℝ) ^ 2 := by
        rw [div_le_div_iff₀ hfac (by positivity)]; nlinarith
      have h790 : 7 / 90 / (k : ℝ) ^ 2 ≤ (1 / 2) * (G * ρ ^ k / (k : ℝ) ^ 2) := by
        rw [show (1 / 2 : ℝ) * (G * ρ ^ k / (k : ℝ) ^ 2) = ((1 / 2) * (G * ρ ^ k)) / (k : ℝ) ^ 2 by ring]
        apply div_le_div_of_nonneg_right _ (by positivity)
        linarith
      linarith
  -- the term `e (2k+1) n_k`
  have hnterm : Real.exp 1 * (2 * (k : ℝ) + 1) * n k ≤ (3 / 8) * (G * ρ ^ k / (k : ℝ) ^ 2) := by
    have hk1 : (1 : ℝ) ≤ k := by exact_mod_cast hk
    have : Real.exp 1 * (2 * (k : ℝ) + 1) * n k ≤ Real.exp 1 * (3 * k) * (N * ρ ^ k / (k : ℝ) ^ 3) := by
      apply mul_le_mul _ hnk (hn0 k) (by positivity)
      apply mul_le_mul_of_nonneg_left _ (by positivity)
      linarith
    have h2 : Real.exp 1 * (3 * k) * (N * ρ ^ k / (k : ℝ) ^ 3) = (3 / 8) * (G * ρ ^ k / (k : ℝ) ^ 2) := by
      rw [hGdef]; field_simp
    linarith
  -- the term with `B`
  have hBterm : Real.exp 1 * B * (3 * (N * G * ρ ^ k) * (53 / 10 / (k : ℝ) ^ 2))
      ≤ 11 / 100 * (G * ρ ^ k / (k : ℝ) ^ 2) := by
    have : Real.exp 1 * B * (3 * (N * G * ρ ^ k) * (53 / 10 / (k : ℝ) ^ 2))
        = (159 / 10 * Real.exp 1 * B * N) * (G * ρ ^ k / (k : ℝ) ^ 2) := by
      field_simp; ring
    rw [this]
    exact mul_le_mul_of_nonneg_right hBN (by positivity)
  have hBS : Real.exp 1 * B * ∑ b ∈ Ico 1 k, (2 * (b : ℝ) + 1) * n b * γ (k - b)
      ≤ Real.exp 1 * B * (3 * (N * G * ρ ^ k) * (53 / 10 / (k : ℝ) ^ 2)) :=
    mul_le_mul_of_nonneg_left hS (by positivity)
  have hpos : 0 ≤ G * ρ ^ k / (k : ℝ) ^ 2 := by positivity
  have := hg k hk
  linarith

/-! ## The constants of the theorem -/

/-- With `x = ε^{d/2} ∈ (0,1]`, the constants `A = 7ε^{-d}`, `B = 6ε^{-d}` and `N = ε^{3d/2}/2500`
of the proof satisfy the hypotheses of `majorant`. -/
theorem constants_admissible (x : ℝ) (hx0 : 0 < x) (hx1 : x ≤ 1) :
    795 / 100 * (7 / x ^ 2) * (8 * Real.exp 1 * (x ^ 3 / 2500)) ≤ 49 / 100
      ∧ 159 / 10 * Real.exp 1 * (6 / x ^ 2) * (x ^ 3 / 2500) ≤ 11 / 100
      ∧ x ^ 3 / 2500 ≤ 1 / 12 ∧ 0 < x ^ 3 / 2500 := by
  have he : Real.exp 1 < 2.7182818286 := Real.exp_one_lt_d9
  have he0 : 0 < Real.exp 1 := Real.exp_pos 1
  have h1 : 795 / 100 * (7 / x ^ 2) * (8 * Real.exp 1 * (x ^ 3 / 2500)) = 795 * 56 / 250000 * Real.exp 1 * x := by
    field_simp; ring
  have h2 : 159 / 10 * Real.exp 1 * (6 / x ^ 2) * (x ^ 3 / 2500) = 954 / 25000 * Real.exp 1 * x := by
    field_simp; ring
  have hx3 : x ^ 3 ≤ 1 := pow_le_one₀ hx0.le hx1
  refine ⟨?_, ?_, ?_, by positivity⟩
  · rw [h1]; nlinarith
  · rw [h2]; nlinarith
  · linarith

/-- The numerical constants of Theorem 10.28: the radius `ρ^{-1/2} = (12N)^{1/2} > 0.0692 ε^{3d/4}`,
the ratio `q < 0.97` on the ball `t‖X‖_κ < ε^{3d/4}/15`, the Lipschitz constant
`(9e/2500) ∑ 1/k² < 1/50`, and the prefactors `10⁻⁴` and `2·10⁻⁵` of the bounds. -/
theorem numeric_constants :
    (0.0692 : ℝ) ^ 2 < 12 / 2500
      ∧ (1 / 15 : ℝ) / 0.069 < 0.97
      ∧ 9 * Real.exp 1 / 2500 < 1 / 100
      ∧ (1 / 100 : ℝ) * (33 / 20) < 1 / 50
      ∧ (3 / 2 / 2500 : ℝ) ^ 2 * (12 / 2500) < (1 / 10000) ^ 2
      ∧ (1 / 2 / 2500 : ℝ) ^ 2 * (12 / 2500) < (2 / 100000) ^ 2
      ∧ 1 / 3 + 3 * Real.exp 1 / 24 < 2 * Real.exp 1 / 3 := by
  have he : Real.exp 1 < 2.7182818286 := Real.exp_one_lt_d9
  have he' : 2.7182818283 < Real.exp 1 := Real.exp_one_gt_d9
  refine ⟨by norm_num, by norm_num, by linarith, by norm_num, by norm_num, by norm_num, by linarith⟩

/-- The Lipschitz sum: `∑_{k=1}^n (9e/2500)/k² < 1/50` for every `n`. -/
theorem lipschitz_sum (n : ℕ) : 9 * Real.exp 1 / 2500 * ∑ k ∈ Icc 1 n, 1 / ((k : ℝ) ^ 2) < 1 / 50 := by
  have he : Real.exp 1 < 2.7182818286 := Real.exp_one_lt_d9
  have hs := inv_sq_sum_le n
  have hs0 : 0 ≤ ∑ k ∈ Icc 1 n, 1 / ((k : ℝ) ^ 2) := Finset.sum_nonneg (fun _ _ => by positivity)
  have : 9 * Real.exp 1 / 2500 * ∑ k ∈ Icc 1 n, 1 / ((k : ℝ) ^ 2) ≤ 9 * Real.exp 1 / 2500 * (33 / 20) :=
    mul_le_mul_of_nonneg_left hs (by positivity)
  linarith

end ChartConvergence

end QuantGrav
