# This script runs the gamma_3 tomography sweep with gamma_mr fixed to zero. Launch it once
# to submit the SLURM array; each worker solves a compact chunk of transport cases.

using Dates
using HDF5
using OrdinaryDiffEqSSPRK
using Printf
using SciMLBase
using Sockets: gethostname
using FermiSea
using Trixi

using CharacterizingElectronicScatteringRates: SolverConfig, append_branching_data!,
    collect_contact_currents, compute_a1_b1_relative_l2_residual, compute_branching_ratios,
    flush_logs, relative_l2_callbacks_builder, select_case_positions, solve_fan_case,
    stage_worker_mesh, submit_sweep!, write_transport_summary!

# ------------------------------------------------------------------------------------------
# Setup
# ------------------------------------------------------------------------------------------
# The tomography sweep varies gamma_ee and gamma_3 / gamma_ee at fixed gamma_mr.

name = "simple_geometries_fan_tomo"
project_root = normpath(joinpath(@__DIR__, ".."))
project_env = project_root
geometry_path = joinpath(project_root, "assets", "fan_slenderness_matched.geo")
mesh_path = joinpath(project_root, "assets", "fan_slenderness_matched.inp")
results_root = joinpath(project_root, "results")
mkpath(results_root)

drive_current = 0.1
south_current_target = -drive_current
p_scatter = 1.0
use_warm_starts = true
minimum_accepted_steps = 5
convergence_metric_name = "a1_b1_relative_l2_residual"
convergence_metric_label = "a1,b1 rel L2 residual"
convergence_metric_tol = 1.0e-5
convergence_metric_denominator_floor = 1.0e-12
cartesian_nvisnodes = 400
mesh_native_refine = 6

n_harmonics = 100
v_fermi = 1.0
gamma_mr = 0.0

gamma_center = 1 / 0.12
gamma_log_center = log10(gamma_center)
gamma_log_min = gamma_log_center - 2
gamma_log_max = gamma_log_center + 2
gamma_ee_vals = collect(10 .^ range(gamma_log_min, gamma_log_max, length = 10))
gamma3_ratio_vals = collect(10 .^ range(log10(1.0e-3), log10(1.0), length = 40))

cases = [
    (gamma_ee = gamma_ee, gamma3_ratio = ratio, gamma3 = gamma_ee * ratio)
    for ratio in gamma3_ratio_vals for gamma_ee in gamma_ee_vals
]
cases_per_job = 5
n_jobs = cld(length(cases), cases_per_job)
@assert length(cases) == 400

contact_names = (:south, :southeast, :east, :northeast, :north)
branch_ratio_contact_names = (:northeast, :east, :southeast)
branch_ratio_labels = ("NE", "E", "SE")

boundary_conditions = Dict{Symbol, Any}(
    :walls => MaxwellWallBC(p_scatter),
    :south => CurrentContactBC(south_current_target),
    :southeast => OhmicContactBC(0.0),
    :east => OhmicContactBC(0.0),
    :northeast => OhmicContactBC(0.0),
    :north => OhmicContactBC(0.0),
)

solver_config = SolverConfig(;
    min_harmonic = n_harmonics,
    max_harmonic_auto = n_harmonics,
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
# Helpers
# ------------------------------------------------------------------------------------------
# Case names and attrs match the compact transport files consumed by the paper scripts.

function case_basename(gamma_ee, gamma3)
    gee = @sprintf("%0.3e", gamma_ee)
    g3 = @sprintf("%0.3e", gamma3)
    return "fan_tomo_gee_$(gee)_g3_$(g3)"
end

transport_filename(gamma_ee, gamma3) = case_basename(gamma_ee, gamma3) * "_transport.h5"
cartesian_filename(gamma_ee, gamma3) = case_basename(gamma_ee, gamma3) * "_grid.h5"
mesh_native_filename(gamma_ee, gamma3) = case_basename(gamma_ee, gamma3) * "_mesh_native.h5"

function case_attrs(case, convergence_metric_value; saved_observables)
    return Dict{String, Any}(
        "gamma_mr" => gamma_mr,
        "gamma_ee" => case.gamma_ee,
        "gamma3_ratio" => case.gamma3_ratio,
        "gamma3" => case.gamma3,
        "convergence_metric_name" => convergence_metric_name,
        "convergence_metric_label" => convergence_metric_label,
        "convergence_metric_tolerance" => convergence_metric_tol,
        "convergence_metric_denominator_floor" => convergence_metric_denominator_floor,
        "convergence_metric_value" => convergence_metric_value,
        "residual_diagnostic_tolerance" => solver_config.residual_tol,
        "minimum_accepted_steps" => minimum_accepted_steps,
        "saved_observables" => saved_observables,
    )
end

function write_outputs!(dirs, case, sol, semi, convergence_metric_value)
    contact_currents = collect_contact_currents(sol, semi, contact_names)
    branching_ratios, normalization_mode = compute_branching_ratios(
        contact_currents,
        branch_ratio_contact_names,
    )

    transport_path = joinpath(dirs.transport, transport_filename(case.gamma_ee, case.gamma3))
    write_transport_summary!(
        transport_path,
        contact_currents,
        branching_ratios,
        normalization_mode;
        contact_names,
        branch_ratio_contact_names,
        branch_ratio_labels,
        metadata_attrs = case_attrs(case, convergence_metric_value;
                                   saved_observables = "contact_currents,drain_branching_ratios"),
    )

    grid_path = joinpath(dirs.cartesian, cartesian_filename(case.gamma_ee, case.gamma3))
    save_cartesian(sol, semi, grid_path; nvisnodes = cartesian_nvisnodes)
    append_branching_data!(
        grid_path,
        contact_currents,
        branching_ratios,
        normalization_mode;
        contact_names,
        branch_ratio_contact_names,
        branch_ratio_labels,
        metadata_attrs = case_attrs(case, convergence_metric_value;
                                   saved_observables = "all_harmonics,contact_currents,drain_branching_ratios"),
    )

    mesh_path_out = joinpath(dirs.mesh_native, mesh_native_filename(case.gamma_ee, case.gamma3))
    save_mesh_native(sol, semi, mesh_path_out; refine = mesh_native_refine)
    append_branching_data!(
        mesh_path_out,
        contact_currents,
        branching_ratios,
        normalization_mode;
        contact_names,
        branch_ratio_contact_names,
        branch_ratio_labels,
        metadata_attrs = case_attrs(case, convergence_metric_value;
                                   saved_observables = "all_harmonics,contact_currents,drain_branching_ratios"),
    )
    return transport_path
end

# ------------------------------------------------------------------------------------------
# Submit Mode
# ------------------------------------------------------------------------------------------

if !haskey(ENV, "SLURM_ARRAY_TASK_ID")
    @info "Submit" name basename(geometry_path) basename(mesh_path) n_jobs cases = length(cases)

    timestamp = Dates.format(now(), "yyyy-mm-dd_HHMMSS")
    sweep_dir = joinpath(results_root, "$(name)_sweep_$(timestamp)")
    log_dir = joinpath(sweep_dir, "logs")
    mkpath(log_dir)

    cp(geometry_path, joinpath(sweep_dir, basename(geometry_path)); force = true)
    cp(mesh_path, joinpath(sweep_dir, basename(mesh_path)); force = true)

    submit_sweep!(;
        script = abspath(@__FILE__),
        n_jobs,
        project_dir = project_env,
        env = Dict("EK_SWEEP_DIR" => sweep_dir, "FERMISEA_SWEEP_DIR" => sweep_dir,
                   "JULIA_NUM_THREADS" => slurm_cpus),
        sbatch = merge(slurm, Dict(
            :output => joinpath(log_dir, "slurm-%A_%a.out"),
            :error => joinpath(log_dir, "slurm-%A_%a.err"),
            :chdir => project_root,
        )),
    )

    @info "Submitted" sweep_dir mesh = basename(mesh_path)
    flush_logs()
    exit(0)
end

# ------------------------------------------------------------------------------------------
# Worker Mode
# ------------------------------------------------------------------------------------------

job_id = get(ENV, "SLURM_ARRAY_JOB_ID", "local")
task_id = parse(Int, ENV["SLURM_ARRAY_TASK_ID"])
sweep_dir = get(ENV, "FERMISEA_SWEEP_DIR", get(ENV, "EK_SWEEP_DIR",
                joinpath(results_root, "$(name)_sweep_$(job_id)")))
dirs = (
    transport = joinpath(sweep_dir, "data", "transport"),
    cartesian = joinpath(sweep_dir, "data", "cartesian"),
    mesh_native = joinpath(sweep_dir, "data", "mesh_native"),
)
mkpath(dirs.transport)
mkpath(dirs.cartesian)
mkpath(dirs.mesh_native)

@info "Worker" job_id task_id gethostname()

staged_mesh_path = stage_worker_mesh(mesh_path, sweep_dir, task_id; prefix = "fan_tomo_mesh")
case_positions = select_case_positions(task_id, cases_per_job, length(cases))
@info "Task" task_id length(case_positions) first(case_positions) last(case_positions)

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
    case = cases[index_global]
    warm = use_warm_starts && !isnothing(u0_override)
    @info "Case start" k_case index_global gamma_mr gamma_ee = case.gamma_ee gamma3 = case.gamma3 restart = warm ? "warm" : "cold"

    sol, semi = solve_fan_case(
        staged_mesh_path,
        boundary_conditions,
        gamma_mr,
        case.gamma_ee,
        case.gamma3,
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

    transport_path = write_outputs!(dirs, case, sol, semi, metric)
    @info "Case" k_case index_global gamma_ee = case.gamma_ee gamma3 = case.gamma3 metric transport = basename(transport_path)

    u0_override = use_warm_starts ? copy(sol.u[end]) : nothing
    GC.gc()
end

@info "Task done" task_id cases = length(case_positions) elapsed = Dates.canonicalize(Dates.CompoundPeriod(now() - t0))
flush_logs()
