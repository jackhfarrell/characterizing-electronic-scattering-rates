module CharacterizingElectronicScatteringRates

using Dates
using HDF5
using OrdinaryDiffEqSSPRK
using Printf
using SciMLBase
using Sockets: gethostname
using StaticArrays
using TOML
using FermiSea
using Trixi

export project_root, data_dir, paper_dir, scripts_dir
export SweepPaths, SlurmConfig, SolverConfig
export CurrentControlSweepSpec, OhmicBranchingSweepSpec
export sweep_log_verbose
export flush_logs, parse_env, parse_env_float_list
export select_case_positions, select_gamma_ee_chunk_positions, select_slice_chunk_case_positions, submit_sweep!
export slurm_dict, slurm_metadata, case_basename, case_filenames
export tomographic_cases, temperature_scaled_cases
export current_control_job_layout, ohmic_job_layout
export write_toml_metadata!, solver_metadata, make_output_tree
export prepare_sweep_directory!
export sweep_metadata, case_metadata
export compute_residual, weighted_a1_b1_l2_norm, wrapped_state_array
export compute_a1_b1_relative_l2_residual, relative_l2_callbacks_builder
export collect_contact_currents, compute_branching_ratios
export append_branching_data!, write_transport_summary!
export current_control_sweep_mode
export submit_current_control_sweep!, worker_current_control_sweep!
export run_current_control_sweep!, run_ohmic_branching_sweep!
export run_current_control_smoke_test
export write_current_control_outputs!, write_branching_outputs!
export stage_worker_mesh, trixi_boundary_conditions, zero_initial_condition
export build_fan_semidiscretization, solve_fan_case
export log_interpolated_harmonic_count, resize_warm_start, gamma_grid_lookup
export contact_potential, steady_residual_callback_set
export write_gamma_grid_sweep_metadata!, current_control_targets, compute_current_mismatch
export reset_probe_potentials!, reset_current_contacts!, a0_residual_metric
export residual_max_diagnostic, boundary_average_a0, collect_probe_potentials
export residual_convergence_metric, contact_callbacks_builder, ensure_flush_callback!
export is_valid_abaqus_mesh_file, shared_contact_mesh_dir, stage_task_local_contact_mesh
export build_contact_problem, solve_contact_case

include("sweep_logging.jl")
include("sweep_env_submit.jl")
include("sweep_specs.jl")
include("sweep_metadata.jl")
include("sweep_diagnostics_relative_l2.jl")
include("sweep_branching_hdf5.jl")
include("fan_discretization.jl")
include("contact_sweep_helpers.jl")
include("current_control_workflow.jl")
include("ohmic_branching_workflow.jl")

include(joinpath(@__DIR__, "..", "assets", "fan_slenderness_matched.jl"))

"""
    project_root()

Return the repository root for the publication reproduction package.
"""
project_root() = normpath(joinpath(@__DIR__, ".."))

"""Return the directory containing compact figure data."""
data_dir() = joinpath(project_root(), "data")

"""Return the directory containing per-figure reproduction scripts."""
paper_dir() = joinpath(project_root(), "paper")

"""Return the directory containing sweep and cluster scripts."""
scripts_dir() = joinpath(project_root(), "scripts")

end
