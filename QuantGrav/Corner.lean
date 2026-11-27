import Mathlib

/-!
# Corner obstruction: finite-dimensional invariant subspaces contain eigenvectors

Algebraic core of Lemma 6.1 of the paper. A finite-dimensional nonzero subspace that is invariant
under a linear map of a complex vector space contains an eigenvector. Hence, if an operator commuting
with a projection has no eigenvectors, the range of the projection is zero or infinite dimensional.
-/

namespace QuantGrav

variable {V : Type*} [AddCommGroup V] [Module ℂ V]

/-- A nonzero finite-dimensional `T`-invariant subspace contains an eigenvector of `T`. -/
theorem exists_eigenvector_of_invariant (T : V →ₗ[ℂ] V) (W : Submodule ℂ V)
    (hW : ∀ w ∈ W, T w ∈ W) [FiniteDimensional ℂ W] (hne : W ≠ ⊥) :
    ∃ v ∈ W, v ≠ 0 ∧ ∃ c : ℂ, T v = c • v := by
  have : Nontrivial W := Submodule.nontrivial_iff_ne_bot.mpr hne
  obtain ⟨c, hc⟩ := Module.End.exists_eigenvalue (T.restrict hW)
  obtain ⟨w, hw⟩ := hc.exists_hasEigenvector
  refine ⟨(w : V), w.2, ?_, c, ?_⟩
  · intro h
    exact hw.2 (Subtype.ext h)
  · have h := Module.End.mem_eigenspace_iff.mp hw.1
    have := congrArg Subtype.val h
    simpa [LinearMap.restrict_apply] using this

/-- The range of an idempotent commuting with `T` is `T`-invariant. -/
theorem range_invariant_of_commute (T P : V →ₗ[ℂ] V) (hTP : T ∘ₗ P = P ∘ₗ T) :
    ∀ w ∈ LinearMap.range P, T w ∈ LinearMap.range P := by
  rintro w ⟨u, rfl⟩
  refine ⟨T u, ?_⟩
  have := LinearMap.congr_fun hTP u
  simpa using this.symm

/-- Corner obstruction (algebraic form of Lemma 6.1): if `T` commutes with `P` and has no
eigenvectors, then the range of `P` is zero or not finite dimensional. -/
theorem range_eq_bot_or_not_finiteDimensional (T P : V →ₗ[ℂ] V) (hTP : T ∘ₗ P = P ∘ₗ T)
    (hT : ∀ (c : ℂ) (v : V), T v = c • v → v = 0) :
    LinearMap.range P = ⊥ ∨ ¬ FiniteDimensional ℂ (LinearMap.range P) := by
  by_cases hfin : FiniteDimensional ℂ (LinearMap.range P)
  · left
    by_contra hne
    obtain ⟨v, -, hv0, c, hc⟩ :=
      exists_eigenvector_of_invariant T (LinearMap.range P) (range_invariant_of_commute T P hTP) hne
    exact hv0 (hT c v hc)
  · exact Or.inr hfin

/-- Same statement for an arbitrary invariant subspace, for instance a spectral subspace of a
clock that commutes with a corner observable. -/
theorem invariant_eq_bot_or_not_finiteDimensional (T : V →ₗ[ℂ] V) (W : Submodule ℂ V)
    (hW : ∀ w ∈ W, T w ∈ W) (hT : ∀ (c : ℂ) (v : V), T v = c • v → v = 0) :
    W = ⊥ ∨ ¬ FiniteDimensional ℂ W := by
  by_cases hfin : FiniteDimensional ℂ W
  · left
    by_contra hne
    obtain ⟨v, -, hv0, c, hc⟩ := exists_eigenvector_of_invariant T W hW hne
    exact hv0 (hT c v hc)
  · exact Or.inr hfin

end QuantGrav
