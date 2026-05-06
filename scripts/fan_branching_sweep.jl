# This script is a "self-submitting SLURM" (TM) (jk).  There may be a better way to do
# this, but I prefer having exactly one julia script to run per experiment even on the
# cluster.
#
# The idea is that the script has two "modes".  If it is ran manually (initially), it is
# supposed to submit a SLURM array job and exit w/o doing anything else. When it is run
# within a SLURM array job though, it is meant to run some simulations with the appropriate
# parameters for that task.
#
# To detect whether the script is being run within a SLURM array job, we check for the
# environment variable SLURM_ARRAY_TASK_ID being set.
# If it is not set, we are in "submit mode" and submit a SLURM array job and exit.
# If it is submitted with SLURM_ARRAY_TASK_ID set, it will run the experiment for that task.
# TODO: factor out common setup code, more helpers, etc
#
# In particular, this script sweeps gamma_mr and gamma_ee in the fan geometry and saves
# the current partition among the drain contacts.

using Dates
using Printf
using Sockets: gethostname
using FermiSea

using CharacterizingElectronicScatteringRates: SolverConfig, append_branching_data!,
    collect_contact_currents, compute_a1_b1_relative_l2_residual, compute_branching_ratios,
    flush_logs, gamma_grid_lookup,
    relative_l2_callbacks_builder, select_gamma_ee_chunk_positions, solve_fan_case,
    stage_worker_mesh, write_transport_summary!

# ------------------------------------------------------------------------------------------
# Setup
# ------------------------------------------------------------------------------------------
# Mesh, solver, sweep grid, contacts, and cluster settings for the branching experiment.

name = "simple_geometries_fan"
project_root = normpath(joinpath(@__DIR__, ".."))
project_env = project_root
geometry_path = joinpath(project_root, "assets", "fan_slenderness_matched.geo")
mesh_path = joinpath(project_root, "assets", "fan_slenderness_matched.inp")
results_root = joinpath(project_root, "results")
mkpath(results_root)

bias = 1.0
p_scatter = 1.0
use_warm_starts = true
minimum_accepted_steps = 5
convergence_metric_name = "a1_b1_relative_l2_residual"
convergence_metric_label = "a1,b1 rel L2 residual"
convergence_metric_tol = 1.0e-5
convergence_metric_denominator_floor = 1.0e-12
cartesian_nvisnodes = 400
mesh_native_refine = 6

n_harmonics_min = 10
n_harmonics_max = 100
v_fermi = 1.0

gamma_center = 1 / 0.12
gamma_log_center = log10(gamma_center)
gamma_log_min = gamma_log_center - 2
gamma_log_max = gamma_log_center + 2
gamma_mr_vals_full = collect(10 .^ range(gamma_log_min, gamma_log_max, length = 40))
gamma_mr_vals = gamma_mr_vals_full[gamma_mr_vals_full .<= 100.0]
gamma_ee_vals = reverse!(collect(10 .^ range(gamma_log_min, gamma_log_max, length = 40)))

contact_names = (:south, :southeast, :east, :northeast, :north)
branch_ratio_contact_names = (:northeast, :east, :southeast)
branch_ratio_labels = ("NE", "E", "SE")

n_jobs_target = 200
@assert n_jobs_target % length(gamma_ee_vals) == 0
jobs_per_gamma_ee = n_jobs_target ÷ length(gamma_ee_vals)
n_jobs = length(gamma_ee_vals) * jobs_per_gamma_ee

boundary_conditions = Dict{Symbol, Any}(
    :walls => MaxwellWallBC(p_scatter),
    :south => OhmicContactBC(bias / 2),
    :southeast => OhmicContactBC(0.0),
    :east => OhmicContactBC(0.0),
    :northeast => OhmicContactBC(0.0),
    :north => OhmicContactBC(0.0),
)

solver_config = SolverConfig(;
    min_harmonic = n_harmonics_min,
    max_harmonic_auto = n_harmonics_max,
    polydeg = 3,
    tspan_end = 1.0e8,
    residual_tol = 1.0e-6,
    residual_reltol = 0.0,
    cfl = 0.5,
    log_every = 500,
    initial_dt = 1.0e-3,
)

slurm_cpus = 8
slurm = Dict(
    :job_name => "$(name)_sweep",
    :time => "24:00:00",
    :cpus_per_task => slurm_cpus,
    :mem => "16G",
    :account => "ucb485_asc2",
    :partition => "amilan",
    :qos => "normal",
)

# ------------------------------------------------------------------------------------------
# Submit Mode
# ------------------------------------------------------------------------------------------

if !haskey(ENV, "SLURM_ARRAY_TASK_ID")
    @info "Submit" name basename(geometry_path) basename(mesh_path) n_jobs

    timestamp = Dates.format(now(), "yyyy-mm-dd_HHMMSS")
    sweep_dir = joinpath(results_root, "$(name)_sweep_$(timestamp)")
    log_dir = joinpath(sweep_dir, "logs")
    mkpath(log_dir)

    cp(geometry_path, joinpath(sweep_dir, basename(geometry_path)); force = true)
    cp(mesh_path, joinpath(sweep_dir, basename(mesh_path)); force = true)

    slurm_out = joinpath(log_dir, "slurm-%A_%a.out")
    slurm_err = joinpath(log_dir, "slurm-%A_%a.err")
    export_list = "ALL,EK_SWEEP_DIR=$(sweep_dir),JULIA_NUM_THREADS=$(slurm_cpus)"
    cmd = String[
        "sbatch",
        "--array=1-$(n_jobs)",
        "--job-name=$(slurm[:job_name])",
        "--time=$(slurm[:time])",
        "--cpus-per-task=$(slurm_cpus)",
        "--mem=$(slurm[:mem])",
        "--account=$(slurm[:account])",
        "--partition=$(slurm[:partition])",
        "--qos=$(slurm[:qos])",
        "--output=$(slurm_out)",
        "--error=$(slurm_err)",
        "--export=$(export_list)",
        "--chdir=$(project_root)",
        "--wrap=julia --project=$(project_env) --threads=$(slurm_cpus) $(abspath(@__FILE__))",
    ]
    run(Cmd(cmd))

    @info "Submitted" sweep_dir mesh = basename(mesh_path)
    flush_logs()
    exit(0)
end

# ------------------------------------------------------------------------------------------
# Worker Mode
# ------------------------------------------------------------------------------------------

job_id = get(ENV, "SLURM_ARRAY_JOB_ID", "local")
task_id = parse(Int, ENV["SLURM_ARRAY_TASK_ID"])
sweep_dir = get(ENV, "EK_SWEEP_DIR", joinpath(results_root, "$(name)_sweep_$(job_id)"))
transport_dir = joinpath(sweep_dir, "data", "transport")
cartesian_dir = joinpath(sweep_dir, "data", "cartesian")
mesh_native_dir = joinpath(sweep_dir, "data", "mesh_native")
mkpath(transport_dir)
mkpath(cartesian_dir)
mkpath(mesh_native_dir)

@info "Worker" job_id task_id gethostname()

staged_mesh_path = stage_worker_mesh(mesh_path, sweep_dir, task_id; prefix = "fan_branching_mesh")
case_positions, gamma_ee_index, chunk_index = select_gamma_ee_chunk_positions(
    task_id,
    gamma_mr_vals,
    gamma_ee_vals,
    jobs_per_gamma_ee,
)
@info "Task" task_id gamma_ee_index chunk_index length(case_positions) first(case_positions) last(case_positions)

callbacks = relative_l2_callbacks_builder(;
    minimum_accepted_steps,
    convergence_metric_name,
    convergence_metric_label,
    convergence_metric_tol,
    denominator_floor = convergence_metric_denominator_floor,
)

u0_override = nothing
t0 = now()

for (k_case, index_global) in enumerate(case_positions)
    gamma_mr, gamma_ee = gamma_grid_lookup(gamma_mr_vals, gamma_ee_vals, index_global)
    gamma3 = gamma_ee
    warm = use_warm_starts && !isnothing(u0_override)

    @info "Case start" k_case index_global gamma_mr gamma_ee gamma3 restart = warm ? "warm" : "cold"

    sol, semi = solve_fan_case(
        staged_mesh_path,
        boundary_conditions,
        gamma_mr,
        gamma_ee,
        gamma3,
        solver_config;
        callbacks_builder = callbacks,
        u0_override = warm ? u0_override : nothing,
        name = "$(name)_g$(index_global)",
        v_fermi,
    )

    final_du = similar(sol.u[end])
    sol.prob.f(final_du, sol.u[end], sol.prob.p, sol.t[end])
    metric = compute_a1_b1_relative_l2_residual(
        sol.u[end],
        final_du,
        semi;
        denominator_floor = convergence_metric_denominator_floor,
    )
    isfinite(metric) || error("Nonfinite $(convergence_metric_name) for case $(index_global)")

    contact_currents = collect_contact_currents(sol, semi, contact_names)
    branching_ratios, normalization_mode = compute_branching_ratios(
        contact_currents,
        branch_ratio_contact_names,
    )

    gmr_s = @sprintf("%0.3e", gamma_mr)
    gee_s = @sprintf("%0.3e", gamma_ee)
    base = "fan_gmr_$(gmr_s)_gee_$(gee_s)"

    attrs = Dict{String, Any}(
        "case_name" => base,
        "gamma_mr" => gamma_mr,
        "gamma_ee" => gamma_ee,
        "gamma3" => gamma3,
        "sweep_name" => name,
        "convergence_metric_name" => convergence_metric_name,
        "convergence_metric_label" => convergence_metric_label,
        "convergence_metric_tolerance" => convergence_metric_tol,
        "convergence_metric_denominator_floor" => convergence_metric_denominator_floor,
        "convergence_metric_value" => metric,
        "residual_diagnostic_tolerance" => solver_config.residual_tol,
        "minimum_accepted_steps" => minimum_accepted_steps,
        "saved_observables" => "all_harmonics,contact_currents,drain_branching_ratios",
    )

    transport_path = joinpath(transport_dir, base * "_transport.h5")
    write_transport_summary!(
        transport_path,
        contact_currents,
        branching_ratios,
        normalization_mode;
        contact_names,
        branch_ratio_contact_names,
        branch_ratio_labels,
        metadata_attrs = merge(attrs, Dict("saved_observables" => "contact_currents,drain_branching_ratios")),
    )

    cartesian_path = joinpath(cartesian_dir, base * "_grid.h5")
    save_cartesian(sol, semi, cartesian_path; nvisnodes = cartesian_nvisnodes)
    append_branching_data!(
        cartesian_path,
        contact_currents,
        branching_ratios,
        normalization_mode;
        contact_names,
        branch_ratio_contact_names,
        branch_ratio_labels,
        metadata_attrs = attrs,
    )

    mesh_native_path = joinpath(mesh_native_dir, base * "_mesh_native.h5")
    save_mesh_native(sol, semi, mesh_native_path; refine = mesh_native_refine)
    append_branching_data!(
        mesh_native_path,
        contact_currents,
        branching_ratios,
        normalization_mode;
        contact_names,
        branch_ratio_contact_names,
        branch_ratio_labels,
        metadata_attrs = attrs,
    )

    @info "Case" k_case index_global gamma_mr gamma_ee metric transport = basename(transport_path)
    u0_override = use_warm_starts ? copy(sol.u[end]) : nothing
    GC.gc()
end

@info "Task done" task_id cases = length(case_positions) elapsed = Dates.canonicalize(Dates.CompoundPeriod(now() - t0))
flush_logs()
