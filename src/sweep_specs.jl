# ------------------------------------------------------------------------------------------
# Sweep specifications
# ------------------------------------------------------------------------------------------
# Small data containers keep the scripts readable while workflows own the mechanics.

Base.@kwdef struct SweepPaths
    root::String = project_root()
    project_env::String = root
    results_root::String = joinpath(root, "results")
    geometry_path::String = joinpath(root, "assets", "fan_slenderness_matched.geo")
    mesh_path::String = joinpath(root, "assets", "fan_slenderness_matched.inp")
end

Base.@kwdef struct SlurmConfig
    job_name::String
    time::String = "24:00:00"
    cpus_per_task::Int = 1
    mem::String = "8G"
    account::String = "ucb485_asc2"
    partition::String = "amilan"
    qos::String = "normal"
    export_env::String = "ALL"
end

Base.@kwdef struct SolverConfig
    min_harmonic::Int
    max_harmonic_auto::Int
    polydeg::Int = 3
    tspan_end::Float64 = 1.0e8
    residual_tol::Float64
    residual_reltol::Float64 = 0.0
    cfl::Float64 = 0.5
    log_every::Int = 500
    initial_dt::Float64 = 1.0e-3
    use_source_timestep_estimator::Bool = false
    source_timestep_safety::Float64 = 1.0
end

Base.@kwdef struct CurrentControlSweepSpec
    name::String
    case_prefix::String
    paths::SweepPaths
    slurm::SlurmConfig
    solver_config::SolverConfig
    mesh_build
    gamma_mr_vals
    gamma_ee_vals
    boundary_conditions::Dict{Symbol, Any}
    current_targets::Dict{Symbol, Float64}
    current_contact_names
    contact_voltage_names
    contact_voltage_values
    drain_contact_name::Symbol
    probe_contact_names
    probe_contact_labels
    drive_current::Float64
    passive_current_target::Float64 = NaN
    current_control_tol::Float64 = 1.0e-10
    p_scatter::Float64 = 1.0
    floating_probe_a0_init::Float64 = 0.0
    gamma3_policy::Symbol = :match_gamma_ee
    use_warm_starts::Bool = true
    reset_floating_probe_potentials_each_case::Bool = true
    min_warm_start_accepted_steps::Int = 2000
    convergence_metric_name::String = "residual"
    convergence_metric_label::String = "total steady-state residual"
    convergence_metric_tol::Float64
    convergence_metric_denominator_floor::Float64 = 1.0e-12
    transport_nvisnodes::Int = 32
    cartesian_nvisnodes::Int = 400
    mesh_native_refine::Int = 6
    contact_current_center_offset::Float64 = 0.2
    contact_current_band_width::Float64 = 0.05
    contact_current_band_samples::Int = 9
    contact_current_line_samples::Int = 1024
    n_jobs_target::Int = 800
    sweep_order::Symbol = :ascending
    include_max_residual::Bool = false
    saved_observables::String = "a0,a1,b1,contact_currents,probe_voltages"
end

Base.@kwdef struct OhmicBranchingSweepSpec
    name::String
    case_prefix::String
    paths::SweepPaths
    slurm::SlurmConfig
    solver_config::SolverConfig
    cases
    grid_metadata::Dict{String, Any}
    boundary_conditions::Dict{Symbol, Any}
    contact_names
    branch_ratio_contact_names
    branch_ratio_labels
    gamma_mr::Float64 = 0.0
    p_scatter::Float64 = 1.0
    bias::Float64 = NaN
    drive_current::Float64 = NaN
    south_current_target::Float64 = NaN
    n_harmonics::Int
    v_fermi::Float64 = 1.0
    gamma3_policy::Symbol
    cases_per_job::Int = 1
    use_warm_starts::Bool = true
    minimum_accepted_steps::Int = 5
    convergence_metric_name::String = "a1_b1_relative_l2_residual"
    convergence_metric_label::String = "a1,b1 rel L2 residual"
    convergence_metric_tol::Float64
    convergence_metric_denominator_floor::Float64 = 1.0e-12
    cartesian_nvisnodes::Int = 400
    mesh_native_refine::Int = 6
    cartesian_subdir
    mesh_native_subdir
    saved_observables::String = "all_harmonics,contact_currents,drain_branching_ratios"
end

function slurm_dict(config::SlurmConfig)
    return Dict(
        :job_name => config.job_name,
        :time => config.time,
        :cpus_per_task => config.cpus_per_task,
        :mem => config.mem,
        :account => config.account,
        :partition => config.partition,
        :qos => config.qos,
        :export => config.export_env,
    )
end

function slurm_metadata(config::SlurmConfig; extra = Dict{String, Any}())
    metadata = Dict{String, Any}(
        "job_name" => config.job_name,
        "time" => config.time,
        "cpus_per_task" => config.cpus_per_task,
        "mem" => config.mem,
        "account" => config.account,
        "partition" => config.partition,
        "qos" => config.qos,
    )
    merge!(metadata, extra)
    return metadata
end

format_case_value(value) = @sprintf("%0.3e", Float64(value))

function case_basename(prefix::AbstractString, params)
    parts = String[String(prefix)]
    for pair in params
        push!(parts, "$(pair.first)_$(format_case_value(pair.second))")
    end
    return join(parts, "_")
end

function case_filenames(prefix::AbstractString, params)
    base = case_basename(prefix, params)
    return (
        transport = base * "_transport.h5",
        cartesian = base * "_grid.h5",
        mesh_native = base * "_mesh_native.h5",
    )
end

function tomographic_cases(gamma_ee_vals, gamma3_ratio_vals; gamma_mr = 0.0)
    return [
        (
            gamma_mr = Float64(gamma_mr),
            gamma_ee = Float64(gamma_ee),
            gamma3_ratio = Float64(gamma3_ratio),
            gamma3 = Float64(gamma_ee * gamma3_ratio),
            params = (:gee => gamma_ee, :g3 => gamma_ee * gamma3_ratio),
        )
        for gamma3_ratio in gamma3_ratio_vals for gamma_ee in gamma_ee_vals
    ]
end

function temperature_scaled_cases(gamma0_vals, gamma_ee_vals; gamma_mr = 0.0)
    return [
        (
            gamma_mr = Float64(gamma_mr),
            gamma_0 = Float64(gamma0),
            gamma_ee = Float64(gamma_ee),
            gamma3_ratio = Float64(gamma_ee / gamma0),
            gamma3 = Float64(gamma_ee^2 / gamma0),
            params = (:g0 => gamma0, :gee => gamma_ee, :g3 => gamma_ee^2 / gamma0),
        )
        for gamma0 in gamma0_vals for gamma_ee in gamma_ee_vals
    ]
end

current_control_job_layout(spec) = begin
    n_ee = length(spec.gamma_ee_vals)
    spec.n_jobs_target % n_ee == 0 ||
        error("n_jobs_target must divide the gamma_ee column count")
    jobs_per_gamma_ee = spec.n_jobs_target ÷ n_ee
    cases_per_job = cld(length(spec.gamma_mr_vals), jobs_per_gamma_ee)
    return (n_jobs = n_ee * jobs_per_gamma_ee,
            jobs_per_gamma_ee = jobs_per_gamma_ee,
            cases_per_job = cases_per_job)
end

ohmic_job_layout(spec::OhmicBranchingSweepSpec) =
    (n_jobs = cld(length(spec.cases), spec.cases_per_job), cases_per_job = spec.cases_per_job)
