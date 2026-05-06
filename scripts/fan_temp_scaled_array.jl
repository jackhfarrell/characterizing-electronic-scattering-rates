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
# In particular, this script follows temperature-scaled fan trajectories with
# gamma_3 = gamma_ee^2 / gamma_0 and saves the current partition among the drain contacts.

using Dates
using Printf
using Sockets: gethostname
using FermiSea

using CharacterizingElectronicScatteringRates: SolverConfig, append_branching_data!,
    collect_contact_currents, compute_a1_b1_relative_l2_residual, compute_branching_ratios,
    flush_logs, parse_env, parse_env_float_list, relative_l2_callbacks_builder,
    select_case_positions, solve_fan_case, stage_worker_mesh,
    write_transport_summary!

# ------------------------------------------------------------------------------------------
# Setup
# ------------------------------------------------------------------------------------------
# A small family of fixed-gamma_0 curves traces the temperature-scaled response.

name = "simple_geometries_fan_temp_scaled"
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
convergence_metric_tol = 5.0e-5
convergence_metric_denominator_floor = 1.0e-12
cartesian_nvisnodes = 500
mesh_native_refine = 6

n_harmonics = 80
v_fermi = 1.0
gamma_mr = 0.0

gamma_center = 1 / 0.12
gamma_log_center = log10(gamma_center)
gamma_log_min = gamma_log_center - 2
gamma_log_max = gamma_log_center + 2
gamma_ee_count = parse_env(Int, "EK_GAMMA_EE_COUNT", 40)
gamma_ee_vals = gamma_ee_count == 1 ?
                 [gamma_center] :
                 collect(10 .^ range(gamma_log_min, gamma_log_max, length = gamma_ee_count))
default_gamma0_vals = gamma_center .* (10 .^ range(-1, 1, length = 5))
gamma0_vals = haskey(ENV, "EK_GAMMA0") ?
              [parse_env(Float64, "EK_GAMMA0", gamma_center)] :
              parse_env_float_list("EK_GAMMA0_LIST", collect(default_gamma0_vals))

cases = [
    (
        gamma_0 = gamma0,
        gamma_ee = gamma_ee,
        gamma3_ratio = gamma_ee / gamma0,
        gamma3 = gamma_ee^2 / gamma0,
    )
    for gamma0 in gamma0_vals for gamma_ee in gamma_ee_vals
]
cases_per_job = parse_env(Int, "EK_CASES_PER_JOB", 1)
n_jobs = cld(length(cases), cases_per_job)
@assert !isempty(cases)

contact_names = (:south, :southeast, :east, :northeast, :north)
branch_ratio_contact_names = (:northeast, :east, :southeast)
branch_ratio_labels = ("NE", "E", "SE")

boundary_conditions = Dict{Symbol, Any}(
    :walls => MaxwellWallBC(p_scatter),
    :south => OhmicContactBC(bias / 2),
    :southeast => OhmicContactBC(-bias / 2),
    :east => OhmicContactBC(-bias / 2),
    :northeast => OhmicContactBC(-bias / 2),
    :north => OhmicContactBC(-bias / 2),
)

solver_config = SolverConfig(;
    min_harmonic = n_harmonics,
    max_harmonic_auto = n_harmonics,
    polydeg = 3,
    tspan_end = 1.0e8,
    residual_tol = 5.0e-5,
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
    @info "Submit" name basename(geometry_path) basename(mesh_path) n_jobs cases = length(cases)

    timestamp = Dates.format(now(), "yyyy-mm-dd_HHMMSS")
    sweep_dir = joinpath(results_root, "$(name)_sweep_$(timestamp)")
    log_dir = joinpath(sweep_dir, "logs")
    mkpath(log_dir)

    cp(geometry_path, joinpath(sweep_dir, basename(geometry_path)); force = true)
    cp(mesh_path, joinpath(sweep_dir, basename(mesh_path)); force = true)

    slurm_out = joinpath(log_dir, "slurm-%A_%a.out")
    slurm_err = joinpath(log_dir, "slurm-%A_%a.err")
    export_list = "ALL,EK_SWEEP_DIR=$(sweep_dir),FERMISEA_SWEEP_DIR=$(sweep_dir),JULIA_NUM_THREADS=$(slurm_cpus)"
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
sweep_dir = get(ENV, "FERMISEA_SWEEP_DIR", get(ENV, "EK_SWEEP_DIR",
                joinpath(results_root, "$(name)_sweep_$(job_id)")))
dirs = (
    transport = joinpath(sweep_dir, "data", "transport"),
    cartesian = joinpath(sweep_dir, "data"),
    mesh_native = joinpath(sweep_dir, "data"),
)
mkpath(dirs.cartesian)
mkpath(dirs.transport)

@info "Worker" job_id task_id gethostname()

staged_mesh_path = stage_worker_mesh(mesh_path, sweep_dir, task_id; prefix = "fan_temp_scaled_mesh")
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
    @assert isapprox(case.gamma3, case.gamma_ee^2 / case.gamma_0; rtol = 1.0e-12)
    warm = use_warm_starts && !isnothing(u0_override)

    @info "Case start" k_case index_global gamma_mr gamma_0 = case.gamma_0 gamma_ee = case.gamma_ee gamma3 = case.gamma3 restart = warm ? "warm" : "cold"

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

    contact_currents = collect_contact_currents(sol, semi, contact_names)
    branching_ratios, normalization_mode = compute_branching_ratios(
        contact_currents,
        branch_ratio_contact_names,
    )

    g0_s = @sprintf("%0.3e", case.gamma_0)
    gee_s = @sprintf("%0.3e", case.gamma_ee)
    g3_s = @sprintf("%0.3e", case.gamma3)
    base = "fan_temp_scaled_g0_$(g0_s)_gee_$(gee_s)_g3_$(g3_s)"

    attrs = Dict{String, Any}(
        "gamma_mr" => gamma_mr,
        "gamma_0" => case.gamma_0,
        "gamma_ee" => case.gamma_ee,
        "gamma3_ratio" => case.gamma3_ratio,
        "gamma3" => case.gamma3,
        "convergence_metric_name" => convergence_metric_name,
        "convergence_metric_label" => convergence_metric_label,
        "convergence_metric_tolerance" => convergence_metric_tol,
        "convergence_metric_denominator_floor" => convergence_metric_denominator_floor,
        "convergence_metric_value" => metric,
        "residual_diagnostic_tolerance" => solver_config.residual_tol,
        "minimum_accepted_steps" => minimum_accepted_steps,
        "saved_observables" => "all_harmonics,contact_currents,drain_branching_ratios",
    )

    transport_path = joinpath(dirs.transport, base * "_transport.h5")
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

    grid_path = joinpath(dirs.cartesian, base * "_grid.h5")
    save_cartesian(sol, semi, grid_path; nvisnodes = cartesian_nvisnodes)
    append_branching_data!(
        grid_path,
        contact_currents,
        branching_ratios,
        normalization_mode;
        contact_names,
        branch_ratio_contact_names,
        branch_ratio_labels,
        metadata_attrs = attrs,
    )

    mesh_native_path = joinpath(dirs.mesh_native, base * "_mesh_native.h5")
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

    @info "Case" k_case index_global gamma_0 = case.gamma_0 gamma_ee = case.gamma_ee gamma3 = case.gamma3 metric transport = basename(transport_path)

    u0_override = use_warm_starts ? copy(sol.u[end]) : nothing
    GC.gc()
end

@info "Task done" task_id cases = length(case_positions) elapsed = Dates.canonicalize(Dates.CompoundPeriod(now() - t0))
flush_logs()
