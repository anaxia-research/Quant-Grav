import QuantGrav
import Lean

/-!
# Axiom check

`lake env lean Axioms.lean` checks every theorem whose name lies in the `QuantGrav` namespace,
including private and auxiliary ones. It fails if any of them depends on an axiom other than
`propext`, `Classical.choice` and `Quot.sound`; this also excludes `sorryAx` and
`Lean.ofReduceBool`. It then prints the axioms of the main results individually.
-/

open Lean Elab Command

/-- Collect every theorem in the `QuantGrav` namespace and check its axioms. -/
elab "#check_quant_grav_axioms" : command => do
  let env ← getEnv
  let standard : Array Name := #[``propext, ``Classical.choice, ``Quot.sound]
  let names := env.constants.fold (init := (#[] : Array Name)) fun acc n info =>
    match info with
    | .thmInfo _ => if (`QuantGrav).isPrefixOf (privateToUserName n) then acc.push n else acc
    | _ => acc
  if names.isEmpty then
    throwError "no theorem in the QuantGrav namespace"
  let mut bad : Array MessageData := #[]
  for n in names do
    let axs ← collectAxioms n
    let extra := axs.filter (fun a => !standard.contains a)
    unless extra.isEmpty do
      bad := bad.push m!"{n}: {extra}"
  unless bad.isEmpty do
    throwError m!"theorems with non-standard axioms:\n{MessageData.joinSep bad.toList "\n"}"
  logInfo m!"{names.size} theorems in the QuantGrav namespace checked: each depends at most on propext, Classical.choice and Quot.sound."

#check_quant_grav_axioms

/-! ## Main results -/

#print axioms QuantGrav.zeroPoint_pair
#print axioms QuantGrav.zeroPoint_sum
#print axioms QuantGrav.zeroPoint_card
#print axioms QuantGrav.zeroPoint_quadratic
#print axioms QuantGrav.exists_eigenvector_of_invariant
#print axioms QuantGrav.range_eq_bot_or_not_finiteDimensional
#print axioms QuantGrav.invariant_eq_bot_or_not_finiteDimensional
#print axioms QuantGrav.summable_and_tsum_le
#print axioms QuantGrav.tsum_inner_comp
#print axioms QuantGrav.clock_lower_bound
#print axioms QuantGrav.polar_mul_polar_neg
#print axioms QuantGrav.det_polar
#print axioms QuantGrav.trace_smul_mul_smul
#print axioms QuantGrav.darboux_pointwise
#print axioms QuantGrav.ibp_vsq
#print axioms QuantGrav.kernel_trivial
#print axioms QuantGrav.chiral_chain
#print axioms QuantGrav.norm_pairAmp_le
#print axioms QuantGrav.re_pairAmp
#print axioms QuantGrav.log_le_partial
#print axioms QuantGrav.quotient_tendsto_atTop
#print axioms QuantGrav.ch_log_coeff
#print axioms QuantGrav.boost_ratio
#print axioms QuantGrav.oscillator_count_finite
#print axioms QuantGrav.oscillator_count_empty
#print axioms QuantGrav.jt_orthonormal
#print axioms QuantGrav.coherent_weyl_error
#print axioms QuantGrav.sum_oddCount
#print axioms QuantGrav.oddCount_le_fib
#print axioms QuantGrav.exists_oddCount_ge_pos
#print axioms QuantGrav.fib_succ_le_goldenRatio_pow
#print axioms QuantGrav.goldenRatio_pow_le_fib
#print axioms QuantGrav.oscillator_count_le_fib
#print axioms QuantGrav.oscillator_count_const
#print axioms QuantGrav.gap_lower
#print axioms QuantGrav.round_corner_budget
#print axioms QuantGrav.polar_on_eigenspace
#print axioms QuantGrav.rotation_mul
#print axioms QuantGrav.normalOrdered_gap
#print axioms QuantGrav.coherent_number_sum
#print axioms QuantGrav.not_summable_copies
#print axioms QuantGrav.complexStructure_eq_of_commute
#print axioms QuantGrav.le_card_antidiagonalTuple
#print axioms QuantGrav.fourier_pairing_le
#print axioms QuantGrav.volterra_exp
#print axioms QuantGrav.W_sq_integral
#print axioms QuantGrav.model_ratio_sum
#print axioms QuantGrav.tendsto_corner
#print axioms QuantGrav.corner_shift_ibp
#print axioms QuantGrav.sigma_add_swap
#print axioms QuantGrav.zeta_norm_value
#print axioms QuantGrav.volterra_square
#print axioms QuantGrav.transport_energy
#print axioms QuantGrav.skew_boundary
#print axioms QuantGrav.cut_conservation
#print axioms QuantGrav.resolvent_orthogonality
#print axioms QuantGrav.corner_boundary_ibp
#print axioms QuantGrav.clock_self_pairing
#print axioms QuantGrav.killing_potential
#print axioms QuantGrav.killing_riccati
#print axioms QuantGrav.zeta_theta
#print axioms QuantGrav.clock_density_rho
#print axioms QuantGrav.effective_wave_identity
#print axioms QuantGrav.susy_square
#print axioms QuantGrav.horizon_surface_gravity
#print axioms QuantGrav.corner_approach_bound
#print axioms QuantGrav.eigen_energy_lower
#print axioms QuantGrav.weighted_energy_monotone
#print axioms QuantGrav.oscillator_energy_bound
#print axioms QuantGrav.tendsto_zero_of_antitone_average
#print axioms QuantGrav.isometry_adjoint_shift
#print axioms QuantGrav.finite_isometry_surjective
#print axioms QuantGrav.resolvent_kernel_integral
#print axioms QuantGrav.potential_exp_bound
#print axioms QuantGrav.loss_integral_eq
#print axioms QuantGrav.coisometry_idempotent
#print axioms QuantGrav.weak_limit_bound
#print axioms QuantGrav.tendsto_setIntegral_Iic_neg
#print axioms QuantGrav.half_speed_hasDerivAt
#print axioms QuantGrav.covariance_kernel
#print axioms QuantGrav.preimage_ibp
#print axioms QuantGrav.integral_inv_sq_cap
#print axioms QuantGrav.preimage_vector_field
#print axioms QuantGrav.resolvent_gap_bound
#print axioms QuantGrav.tendsto_gap_error
#print axioms QuantGrav.null_line_condition
#print axioms QuantGrav.huygens_null_radius
#print axioms QuantGrav.cone_flux_density
#print axioms QuantGrav.douglas_tail_integral
#print axioms QuantGrav.fourier_cs_bound
#print axioms QuantGrav.hardy_window
#print axioms QuantGrav.neg_log_le
#print axioms QuantGrav.sin_sq_le_sq
#print axioms QuantGrav.clock_variance_tendsto
#print axioms QuantGrav.weyl_overlap_tendsto_one
#print axioms QuantGrav.exp_entropy_le_sum_exp
#print axioms QuantGrav.sum_mul_partial_eq
#print axioms QuantGrav.weighted_exp_ge
#print axioms QuantGrav.sum_mul_log_div_le
#print axioms QuantGrav.gap_lower_plam
#print axioms QuantGrav.second_moment_convolution
#print axioms QuantGrav.count_all_radiation
#print axioms QuantGrav.planck_threshold_iff
#print axioms QuantGrav.exists_phase_ne_one
#print axioms QuantGrav.commute_all_of_commute_conj
#print axioms QuantGrav.tendsto_log_ratio
#print axioms QuantGrav.weyl_phase_pow_card
#print axioms QuantGrav.displacement_second_difference
#print axioms QuantGrav.det_exp_traceless_diagonal
#print axioms QuantGrav.symp_antisymm
#print axioms QuantGrav.chiral_change
#print axioms QuantGrav.f_lambda_ge
#print axioms QuantGrav.gap_bound_dim
#print axioms QuantGrav.beta_circ_le
#print axioms QuantGrav.count_dim
#print axioms QuantGrav.log_count_le
#print axioms QuantGrav.area_law
#print axioms QuantGrav.below_bekenstein_hawking_iff
#print axioms QuantGrav.corner_markov
#print axioms QuantGrav.corner_partition_pow
#print axioms QuantGrav.partition_decay
#print axioms QuantGrav.overlap_complete_square
#print axioms QuantGrav.overlap_centre_re
#print axioms QuantGrav.norm_add_sq_le_weighted
#print axioms QuantGrav.clock_exp_bounds
#print axioms QuantGrav.psd_cauchy_schwarz
#print axioms QuantGrav.clock_derivative_bound
#print axioms QuantGrav.shifted_symbol_deriv
#print axioms QuantGrav.commutator_sign
#print axioms QuantGrav.heisenberg_of_derivative
#print axioms QuantGrav.gaussian_average_one
#print axioms QuantGrav.patch_threshold
#print axioms QuantGrav.patch_area_iff
#print axioms QuantGrav.norm_phaseSL
#print axioms QuantGrav.phaseSL_nat
#print axioms QuantGrav.TurnCounter.sigma_corner
#print axioms QuantGrav.TurnCounter.primitive_const_above
#print axioms QuantGrav.TurnCounter.soft_sees_corner
#print axioms QuantGrav.TurnCounter.pullback_expand
#print axioms QuantGrav.TurnCounter.euler_homogeneous
#print axioms QuantGrav.TurnCounter.ad_pow_self
#print axioms QuantGrav.TurnCounter.trace_bracket_middle
#print axioms QuantGrav.TurnCounter.trace_bracket_double
#print axioms QuantGrav.TurnCounter.bracket_X_dX
#print axioms QuantGrav.TurnCounter.bracket_X_X_dX
#print axioms QuantGrav.TurnCounter.soft_bracket_two
#print axioms QuantGrav.TurnCounter.gCoeff_values
#print axioms QuantGrav.ChartConvergence.cauchy_factor
#print axioms QuantGrav.ChartConvergence.conv_bound
#print axioms QuantGrav.ChartConvergence.tau_factorial
#print axioms QuantGrav.ChartConvergence.omega_factorial
#print axioms QuantGrav.ChartConvergence.majorant
#print axioms QuantGrav.ChartConvergence.constants_admissible
#print axioms QuantGrav.ChartConvergence.numeric_constants
#print axioms QuantGrav.ChartConvergence.lipschitz_sum
