# ------------------------------------------------------------------------------------------
# Ohmic branching sweeps
# ------------------------------------------------------------------------------------------
# Tomographic and temperature-scaled sweeps differ mainly by their case iterator.

function sweep_metadata(spec::OhmicBranchingSweepSpec)
    metadata = Dict{String, Any}(
        "p_scatter" => spec.p_scatter,
        "equations" => "IsotropicFermiHarmonics2D",
        "n_harmonics" => spec.n_harmonics,
        "v_fermi" => spec.v_fermi,
        "collision_model" => "LinearCollisionMatrix",
        "geometry" => spec.paths.geometry_path,
        "mesh" => spec.paths.mesh_path,
        "project_environment" => spec.paths.project_env,
        "fixed_gamma_mr" => spec.gamma_mr,
        "gamma3_policy" => String(spec.gamma3_policy),
        "use_warm_starts" => spec.use_warm_starts,
        "minimum_accepted_steps" => spec.minimum_accepted_steps,
        "convergence_metric" => spec.convergence_metric_name,
        "convergence_metric_name" => spec.convergence_metric_name,
        "convergence_metric_label" => spec.convergence_metric_label,
        "convergence_metric_tolerance" => spec.convergence_metric_tol,
        "convergence_metric_denominator_floor" =>
            spec.convergence_metric_denominator_floor,
        "residual_diagnostic_tolerance" => spec.solver_config.residual_tol,
        "cartesian_output_nvisnodes" => spec.cartesian_nvisnodes,
        "mesh_native_refine" => spec.mesh_native_refine,
        "contact_current_names" => join(string.(spec.contact_names), ","),
        "saved_observables" => spec.saved_observables,
    )
    isfinite(spec.bias) && (metadata["bias"] = spec.bias)
    isfinite(spec.drive_current) && (metadata["drive_current"] = spec.drive_current)
    isfinite(spec.south_current_target) &&
        (metadata["south_current_target"] = spec.south_current_target)
    return metadata
end

function ohmic_sweep_metadata!(sweep_dir, spec::OhmicBranchingSweepSpec)
    layout = ohmic_job_layout(spec)
    write_toml_metadata!(
        sweep_dir;
        solver = solver_metadata(spec.solver_config),
        sweep = sweep_metadata(spec),
        slurm = slurm_metadata(
            spec.slurm;
            extra = Dict("n_jobs" => layout.n_jobs,
                         "cases_per_job" => layout.cases_per_job),
        ),
        grid = spec.grid_metadata,
    )
end

function ohmic_output_tree(sweep_dir, spec::OhmicBranchingSweepSpec)
    data_dir = joinpath(sweep_dir, "data")
    dirs = (
        data = data_dir,
        transport = joinpath(data_dir, "transport"),
        cartesian = isnothing(spec.cartesian_subdir) ? data_dir :
                    joinpath(data_dir, spec.cartesian_subdir),
        mesh_native = isnothing(spec.mesh_native_subdir) ? data_dir :
                      joinpath(data_dir, spec.mesh_native_subdir),
        logs = joinpath(sweep_dir, "logs"),
    )
    mkpath(dirs.transport)
    mkpath(dirs.cartesian)
    mkpath(dirs.mesh_native)
    mkpath(dirs.logs)
    return dirs
end

prepare_sweep_directory!(sweep_dir, spec::OhmicBranchingSweepSpec) =
    ohmic_output_tree(sweep_dir, spec)

function case_metadata(case, spec::OhmicBranchingSweepSpec, convergence_metric_value;
                       saved_observables = spec.saved_observables)
    metadata = Dict{String, Any}(
        "gamma_mr" => case.gamma_mr,
        "gamma_ee" => case.gamma_ee,
        "gamma3_ratio" => case.gamma3_ratio,
        "gamma3" => case.gamma3,
        "convergence_metric_name" => spec.convergence_metric_name,
        "convergence_metric_label" => spec.convergence_metric_label,
        "convergence_metric_tolerance" => spec.convergence_metric_tol,
        "convergence_metric_denominator_floor" =>
            spec.convergence_metric_denominator_floor,
        "convergence_metric_value" => convergence_metric_value,
        "residual_diagnostic_tolerance" => spec.solver_config.residual_tol,
        "minimum_accepted_steps" => spec.minimum_accepted_steps,
        "saved_observables" => saved_observables,
    )
    haskey(case, :gamma_0) && (metadata["gamma_0"] = case.gamma_0)
    return metadata
end

function write_branching_outputs!(dirs, spec::OhmicBranchingSweepSpec, sweep_case, sol, semi,
                                  convergence_metric_value)
    contact_currents = collect_contact_currents(sol, semi, spec.contact_names)
    branching_ratios, normalization_mode = compute_branching_ratios(
        contact_currents,
        spec.branch_ratio_contact_names,
    )
    filenames = case_filenames(spec.case_prefix, sweep_case.params)

    transport_path = joinpath(dirs.transport, filenames.transport)
    write_transport_summary!(
        transport_path,
        contact_currents,
        branching_ratios,
        normalization_mode;
        contact_names = spec.contact_names,
        branch_ratio_contact_names = spec.branch_ratio_contact_names,
        branch_ratio_labels = spec.branch_ratio_labels,
        metadata_attrs = case_metadata(
            sweep_case,
            spec,
            convergence_metric_value;
            saved_observables = "contact_currents,drain_branching_ratios",
        ),
    )

    data_attrs = case_metadata(sweep_case, spec, convergence_metric_value)
    grid_path = joinpath(dirs.cartesian, filenames.cartesian)
    save_cartesian(sol, semi, grid_path; nvisnodes = spec.cartesian_nvisnodes)
    append_branching_data!(
        grid_path,
        contact_currents,
        branching_ratios,
        normalization_mode;
        contact_names = spec.contact_names,
        branch_ratio_contact_names = spec.branch_ratio_contact_names,
        branch_ratio_labels = spec.branch_ratio_labels,
        metadata_attrs = data_attrs,
    )

    mesh_native_path = joinpath(dirs.mesh_native, filenames.mesh_native)
    save_mesh_native(sol, semi, mesh_native_path; refine = spec.mesh_native_refine)
    append_branching_data!(
        mesh_native_path,
        contact_currents,
        branching_ratios,
        normalization_mode;
        contact_names = spec.contact_names,
        branch_ratio_contact_names = spec.branch_ratio_contact_names,
        branch_ratio_labels = spec.branch_ratio_labels,
        metadata_attrs = data_attrs,
    )

    return (
        transport = transport_path,
        cartesian = grid_path,
        mesh_native = mesh_native_path,
        contact_currents = contact_currents,
    )
end

function run_ohmic_submit!(spec::OhmicBranchingSweepSpec)
    isfile(joinpath(spec.paths.project_env, "Project.toml")) ||
        error("Project.toml not found at $(spec.paths.project_env)")
    isfile(spec.paths.geometry_path) || error("Geometry file not found: $(spec.paths.geometry_path)")
    isfile(spec.paths.mesh_path) || error("Mesh file not found: $(spec.paths.mesh_path)")

    layout = ohmic_job_layout(spec)
    @info "Ohmic branching sweep submission" name = spec.name geometry = basename(
        spec.paths.geometry_path,
    ) mesh = basename(spec.paths.mesh_path) total_cases = length(spec.cases)

    timestamp = Dates.format(now(), "yyyy-mm-dd_HHMMSS")
    sweep_dir = joinpath(spec.paths.results_root, "$(spec.name)_sweep_$(timestamp)")
    dirs = ohmic_output_tree(sweep_dir, spec)

    ohmic_sweep_metadata!(sweep_dir, spec)
    cp(spec.paths.geometry_path, joinpath(sweep_dir, basename(spec.paths.geometry_path));
       force = true)
    cp(spec.paths.mesh_path, joinpath(sweep_dir, basename(spec.paths.mesh_path)); force = true)

    slurm_cpus = spec.slurm.cpus_per_task
    slurm_out = joinpath(dirs.logs, "slurm-%A_%a.out")
    slurm_err = joinpath(dirs.logs, "slurm-%A_%a.err")
    export_list = "ALL,EK_SWEEP_DIR=$(sweep_dir),FERMISEA_SWEEP_DIR=$(sweep_dir),JULIA_NUM_THREADS=$(slurm_cpus)"
    script = joinpath(scripts_dir(), ohmic_script_name(spec))
    cmd = String[
        "sbatch",
        "--array=1-$(layout.n_jobs)",
        "--job-name=$(spec.slurm.job_name)",
        "--time=$(spec.slurm.time)",
        "--cpus-per-task=$(slurm_cpus)",
        "--mem=$(spec.slurm.mem)",
        "--account=$(spec.slurm.account)",
        "--partition=$(spec.slurm.partition)",
        "--qos=$(spec.slurm.qos)",
        "--output=$(slurm_out)",
        "--error=$(slurm_err)",
        "--export=$(export_list)",
        "--chdir=$(spec.paths.root)",
        "--wrap=julia --project=$(spec.paths.project_env) --threads=$(slurm_cpus) $(script)",
    ]
    run(Cmd(cmd))

    @info "Submitted" output_dir = sweep_dir
    flush_logs()
    return nothing
end

function ohmic_script_name(spec::OhmicBranchingSweepSpec)
    spec.case_prefix == "fan_tomo" && return "fan_tomo_array.jl"
    spec.case_prefix == "fan_temp_scaled" && return "fan_temp_scaled_array.jl"
    return "$(spec.case_prefix)_array.jl"
end

function run_ohmic_worker!(spec::OhmicBranchingSweepSpec)
    layout = ohmic_job_layout(spec)
    job_id = get(ENV, "SLURM_ARRAY_JOB_ID", "local")
    task_id = parse(Int, ENV["SLURM_ARRAY_TASK_ID"])
    sweep_dir = get(ENV, "FERMISEA_SWEEP_DIR",
                    get(ENV, "EK_SWEEP_DIR",
                        joinpath(spec.paths.results_root, "$(spec.name)_sweep_$(job_id)")))
    dirs = ohmic_output_tree(sweep_dir, spec)

    @info "Worker starting" job_id task_id hostname = gethostname() julia = VERSION threads = Threads.nthreads()

    isfile(spec.paths.mesh_path) || error("Mesh file not found: $(spec.paths.mesh_path)")
    resolved_mesh_path = stage_worker_mesh(spec.paths.mesh_path, sweep_dir, task_id;
                                           prefix = "$(spec.case_prefix)_mesh")
    sweep_log_verbose() &&
        @info "Using staged mesh" source_mesh = spec.paths.mesh_path staged_mesh = resolved_mesh_path

    case_positions = select_case_positions(task_id, layout.cases_per_job, length(spec.cases))
    sweep_log_verbose() &&
        @info "Task assignment" task_id cases = length(case_positions) position_range = (
            first(case_positions),
            last(case_positions),
        )

    callbacks = relative_l2_callbacks_builder(;
        minimum_accepted_steps = spec.minimum_accepted_steps,
        convergence_metric_name = spec.convergence_metric_name,
        convergence_metric_label = spec.convergence_metric_label,
        convergence_metric_tol = spec.convergence_metric_tol,
        denominator_floor = spec.convergence_metric_denominator_floor,
    )

    u0_override = nothing
    task_start = now()

    for (case_counter, index_global) in enumerate(case_positions)
        sweep_case = spec.cases[index_global]
        gamma_total = sweep_case.gamma_mr + sweep_case.gamma_ee
        restart = spec.use_warm_starts && !isnothing(u0_override) ? "warm" : "cold"
        sweep_log_verbose() &&
            @info "Starting case" progress = "$(case_counter)/$(length(case_positions))" index = index_global gamma_mr = sweep_case.gamma_mr gamma_ee = sweep_case.gamma_ee gamma3_ratio = sweep_case.gamma3_ratio gamma3 = sweep_case.gamma3 gamma_total restart

        case_start = now()
        sol, semi = solve_fan_case(
            resolved_mesh_path,
            spec.boundary_conditions,
            sweep_case.gamma_mr,
            sweep_case.gamma_ee,
            sweep_case.gamma3,
            spec.solver_config;
            callbacks_builder = callbacks,
            u0_override = spec.use_warm_starts ? u0_override : nothing,
            name = "$(spec.name)_g$(index_global)",
            v_fermi = spec.v_fermi,
            initial_dt = spec.solver_config.initial_dt,
        )

        final_du_ode = similar(sol.u[end])
        sol.prob.f(final_du_ode, sol.u[end], sol.prob.p, sol.t[end])
        convergence_metric_value = compute_a1_b1_relative_l2_residual(
            sol.u[end],
            final_du_ode,
            semi;
            denominator_floor = spec.convergence_metric_denominator_floor,
        )
        isfinite(convergence_metric_value) ||
            error("Nonfinite $(spec.convergence_metric_name) for case $(index_global)")

        outputs = write_branching_outputs!(
            dirs,
            spec,
            sweep_case,
            sol,
            semi,
            convergence_metric_value,
        )
        sweep_log_verbose() &&
            @info "Saved outputs" duration = Dates.canonicalize(
                Dates.CompoundPeriod(now() - case_start),
            ) metric = convergence_metric_value transport = basename(outputs.transport)

        u0_override = spec.use_warm_starts ? copy(sol.u[end]) : nothing
        GC.gc()
    end

    total_duration = Dates.canonicalize(Dates.CompoundPeriod(now() - task_start))
    total_ms = Dates.value(now() - task_start)
    avg_ms = round(Int, total_ms / length(case_positions))
    @info "Task complete" task_id cases = length(case_positions) total_time = total_duration avg_per_case = Dates.canonicalize(
        Dates.CompoundPeriod(Dates.Millisecond(avg_ms)),
    )
    flush_logs()
    return nothing
end

function run_ohmic_branching_sweep!(spec::OhmicBranchingSweepSpec)
    if !haskey(ENV, "SLURM_ARRAY_TASK_ID")
        return run_ohmic_submit!(spec)
    else
        return run_ohmic_worker!(spec)
    end
end
