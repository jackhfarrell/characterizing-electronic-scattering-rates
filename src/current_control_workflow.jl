# ------------------------------------------------------------------------------------------
# Current-control sweeps
# ------------------------------------------------------------------------------------------
# Contact and dogleg experiments share submission, warm starts, and output writing.

function sweep_metadata(spec)
    layout = current_control_job_layout(spec)
    mesh_kind = hasproperty(spec.mesh_build, :name) ? "HOHQMesh" : "prebuilt_Abaqus_mesh"
    metadata = Dict{String, Any}(
        "drive_current" => spec.drive_current,
        "current_control_tol" => spec.current_control_tol,
        "p_scatter" => spec.p_scatter,
        "surface" => "IsotropicFermiHarmonics2D(v_fermi=1.0)",
        "discretization" => "log_interp_n_harmonics=$(spec.solver_config.min_harmonic):$(spec.solver_config.max_harmonic_auto)",
        "streaming" => "built_in_isotropic_harmonic_flux",
        "collision_model" => "LinearCollisionMatrix(gamma_mr, gamma_mc, gamma_3)",
        "gamma3_policy" => String(spec.gamma3_policy),
        "gamma_ee_schedule" => "ascending",
        "gamma_mr_max_for_sweep" => maximum(spec.gamma_mr_vals),
        "mesh_kind" => mesh_kind,
        "mesh_mesh_polydeg" => spec.mesh_build.mesh_polydeg,
        "use_warm_starts" => spec.use_warm_starts,
        "reset_floating_probe_potentials_each_case" =>
            spec.reset_floating_probe_potentials_each_case,
        "task_axis" => "gamma_ee_chunk",
        "jobs_per_gamma_ee" => layout.jobs_per_gamma_ee,
        "gamma_mr_sweep_order_within_task" => String(spec.sweep_order),
        "min_warm_start_accepted_steps" => spec.min_warm_start_accepted_steps,
        "convergence_metric" => spec.convergence_metric_name,
        "convergence_metric_name" => spec.convergence_metric_name,
        "convergence_metric_label" => spec.convergence_metric_label,
        "convergence_metric_tolerance" => spec.convergence_metric_tol,
        "convergence_metric_denominator_floor" =>
            spec.convergence_metric_denominator_floor,
        "residual_diagnostic_tolerance" => spec.solver_config.residual_tol,
        "contact_current_measurement" => "boundary_integrated_contact_current",
        "contact_current_center_offset" => spec.contact_current_center_offset,
        "contact_current_band_width" => spec.contact_current_band_width,
        "contact_current_band_samples" => spec.contact_current_band_samples,
        "contact_current_line_samples" => spec.contact_current_line_samples,
        "saved_observables" => spec.saved_observables,
        "floating_probe_initial_guess" => spec.floating_probe_a0_init,
        "use_source_timestep_estimator" =>
            spec.solver_config.use_source_timestep_estimator,
        "source_timestep_safety" => spec.solver_config.source_timestep_safety,
        "geometry" => spec.paths.geometry_path,
        "project_environment" => spec.paths.project_env,
        "gamma_mr_min" => minimum(spec.gamma_mr_vals),
        "gamma_mr_max" => maximum(spec.gamma_mr_vals),
        "gamma_ee_min" => minimum(spec.gamma_ee_vals),
        "gamma_ee_max" => maximum(spec.gamma_ee_vals),
        "gamma_mr_grid_size" => length(spec.gamma_mr_vals),
        "gamma_ee_grid_size" => length(spec.gamma_ee_vals),
        "transport_output_nvisnodes" => spec.transport_nvisnodes,
        "cartesian_output_nvisnodes" => spec.cartesian_nvisnodes,
        "mesh_native_refine" => spec.mesh_native_refine,
        "contact_current_names" => join(string.(spec.current_contact_names), ","),
        "contact_voltage_names" => join(string.(spec.contact_voltage_names), ","),
        "probe_voltage_names" => join(spec.probe_contact_labels, ","),
        "output_directories" => "transport,cartesian,mesh_native",
    )
    hasproperty(spec.mesh_build, :background_spacing) &&
        (metadata["mesh_background_spacing"] = spec.mesh_build.background_spacing)
    hasproperty(spec.mesh_build, :mesh_file_format) &&
        (metadata["mesh_file_format"] = spec.mesh_build.mesh_file_format)
    hasproperty(spec.mesh_build, :smoother_iterations) &&
        (metadata["mesh_smoother_iterations"] = spec.mesh_build.smoother_iterations)
    for (name, target) in spec.current_targets
        metadata["$(name)_current_target"] = target
    end
    isfinite(spec.passive_current_target) &&
        (metadata["passive_current_target"] = spec.passive_current_target)
    return metadata
end

function current_control_sweep_metadata!(sweep_dir, spec)
    layout = current_control_job_layout(spec)
    write_gamma_grid_sweep_metadata!(
        sweep_dir,
        spec.solver_config,
        sweep_metadata(spec),
        slurm_metadata(
            spec.slurm;
            extra = Dict(
                "n_jobs" => layout.n_jobs,
                "cases_per_job" => layout.cases_per_job,
                "jobs_per_gamma_ee" => layout.jobs_per_gamma_ee,
            ),
        ),
        spec.gamma_mr_vals,
        spec.gamma_ee_vals,
    )
end

prepare_sweep_directory!(sweep_dir, ::CurrentControlSweepSpec) = make_output_tree(sweep_dir)

function current_control_case_attrs(spec, gamma_mr, gamma_ee, gamma3,
                                    n_harmonics, contact_currents, current_mismatch,
                                    convergence_metric_value)
    attrs = Dict{String, Any}(
        "case_name" => case_basename(spec.case_prefix, (:gmr => gamma_mr, :gee => gamma_ee)),
        "gamma_mr" => gamma_mr,
        "gamma_ee" => gamma_ee,
        "gamma3" => gamma3,
        "n_harmonics" => n_harmonics,
        "sweep_name" => spec.name,
        "drive_current" => spec.drive_current,
        "current_control_tol" => spec.current_control_tol,
        "p_scatter" => spec.p_scatter,
        "contact_current_names" => join(string.(spec.current_contact_names), ","),
        "current_mismatch" => current_mismatch,
        "current_mismatch_normalization" => "abs(I_S)",
        "convergence_metric_name" => spec.convergence_metric_name,
        "convergence_metric_label" => spec.convergence_metric_label,
        "convergence_metric_tolerance" => spec.convergence_metric_tol,
        "convergence_metric_denominator_floor" =>
            spec.convergence_metric_denominator_floor,
        "convergence_metric_value" => convergence_metric_value,
        "residual_diagnostic_tolerance" => spec.solver_config.residual_tol,
        "minimum_accepted_steps" => spec.min_warm_start_accepted_steps,
        "contact_voltage_names" => join(string.(spec.contact_voltage_names), ","),
        "probe_voltage_names" => join(spec.probe_contact_labels, ","),
        "floating_probe_initial_guess" => spec.floating_probe_a0_init,
        "saved_observables" => spec.saved_observables,
    )
    for (name, target) in spec.current_targets
        attrs["$(name)_current_target"] = target
        attrs["$(name)_contact_current"] = contact_currents[name]
    end
    for (name, voltage) in zip(spec.contact_voltage_names, spec.contact_voltage_values)
        attrs["$(name)_contact_voltage"] = voltage
    end
    isfinite(spec.passive_current_target) &&
        (attrs["passive_current_target"] = spec.passive_current_target)
    return attrs
end

function append_current_control_summary!(filename, spec, gamma_mr,
                                         gamma_ee, gamma3, n_harmonics, contact_currents,
                                         probe_potentials, current_mismatch,
                                         convergence_metric_value)
    h5open(filename, "r+") do file
        attrs = attributes(file)
        for (key, value) in current_control_case_attrs(
            spec,
            gamma_mr,
            gamma_ee,
            gamma3,
            n_harmonics,
            contact_currents,
            current_mismatch,
            convergence_metric_value,
        )
            attrs[key] = value
        end

        haskey(file, "contact_currents") && delete_object(file, "contact_currents")
        haskey(file, "contact_voltages") && delete_object(file, "contact_voltages")
        haskey(file, "probe_voltages") && delete_object(file, "probe_voltages")

        file["contact_currents"] = [contact_currents[name] for name in spec.current_contact_names]
        file["contact_voltages"] = collect(spec.contact_voltage_values)
        file["probe_voltages"] = [probe_potentials[name] for name in spec.probe_contact_names]
    end
    return nothing
end

function write_current_control_outputs!(dirs, spec, case,
                                        gamma_mr, gamma_ee, metric)
    contact_currents = collect_contact_currents(case.sol, case.semi, spec.current_contact_names)
    probe_potentials = collect_probe_potentials(case.sol, case.semi, spec.probe_contact_names)
    current_mismatch = compute_current_mismatch(contact_currents, spec.drain_contact_name)
    filenames = case_filenames(spec.case_prefix, (:gmr => gamma_mr, :gee => gamma_ee))

    transport_path = joinpath(dirs.transport, filenames.transport)
    save_cartesian(case.sol, case.semi, transport_path; nvisnodes = spec.transport_nvisnodes)
    append_current_control_summary!(
        transport_path,
        spec,
        gamma_mr,
        gamma_ee,
        case.gamma3,
        case.n_harmonics,
        contact_currents,
        probe_potentials,
        current_mismatch,
        metric,
    )

    cartesian_path = joinpath(dirs.cartesian, filenames.cartesian)
    save_cartesian(case.sol, case.semi, cartesian_path; nvisnodes = spec.cartesian_nvisnodes)
    append_current_control_summary!(
        cartesian_path,
        spec,
        gamma_mr,
        gamma_ee,
        case.gamma3,
        case.n_harmonics,
        contact_currents,
        probe_potentials,
        current_mismatch,
        metric,
    )

    mesh_native_path = joinpath(dirs.mesh_native, filenames.mesh_native)
    save_mesh_native(case.sol, case.semi, mesh_native_path; refine = spec.mesh_native_refine)
    append_current_control_summary!(
        mesh_native_path,
        spec,
        gamma_mr,
        gamma_ee,
        case.gamma3,
        case.n_harmonics,
        contact_currents,
        probe_potentials,
        current_mismatch,
        metric,
    )

    return (
        transport = transport_path,
        cartesian = cartesian_path,
        mesh_native = mesh_native_path,
        contact_currents = contact_currents,
        current_mismatch = current_mismatch,
    )
end

function submit_current_control_sweep!(spec::CurrentControlSweepSpec)
    isfile(joinpath(spec.paths.project_env, "Project.toml")) ||
        error("Project.toml not found at $(spec.paths.project_env)")
    isfile(spec.paths.geometry_path) || error("Geometry file not found: $(spec.paths.geometry_path)")

    layout = current_control_job_layout(spec)
    @info "Current-control sweep submission" name = spec.name geometry = basename(
        spec.paths.geometry_path,
    ) total_cases = length(spec.gamma_mr_vals) * length(spec.gamma_ee_vals)

    timestamp = Dates.format(now(), "yyyy-mm-dd_HHMMSS")
    sweep_dir = joinpath(spec.paths.results_root, "$(spec.name)_sweep_$(timestamp)")
    dirs = make_output_tree(sweep_dir)

    shared_mesh_dir = shared_contact_mesh_dir(spec.mesh_build; sweep_dir)
    _, shared_mesh_path = build_contact_problem(
        spec.boundary_conditions,
        spec.mesh_build;
        mesh_dir = shared_mesh_dir,
        allow_mesh_rebuild = true,
        mesh_builder = build_fan_slenderness_matched_hohqmesh,
    )

    current_control_sweep_metadata!(sweep_dir, spec)
    cp(spec.paths.geometry_path, joinpath(sweep_dir, basename(spec.paths.geometry_path));
       force = true)

    slurm_cpus = spec.slurm.cpus_per_task
    slurm_out = joinpath(dirs.logs, "slurm-%A_%a.out")
    slurm_err = joinpath(dirs.logs, "slurm-%A_%a.err")
    export_list = "ALL,EK_SWEEP_DIR=$(sweep_dir),JULIA_NUM_THREADS=$(slurm_cpus)"
    script = joinpath(scripts_dir(), current_control_script_name(spec))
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

    @info "Submitted" output_dir = sweep_dir shared_mesh = shared_mesh_path
    flush_logs()
    return nothing
end

function current_control_script_name(spec::CurrentControlSweepSpec)
    spec.case_prefix == "fan_dogleg" && return "fan_dogleg_sweep.jl"
    return "$(spec.case_prefix)_array.jl"
end

function worker_current_control_sweep!(spec::CurrentControlSweepSpec)
    layout = current_control_job_layout(spec)
    job_id = get(ENV, "SLURM_ARRAY_JOB_ID", "local")
    task_id = parse(Int, ENV["SLURM_ARRAY_TASK_ID"])
    sweep_dir = get(ENV, "EK_SWEEP_DIR", joinpath(spec.paths.results_root,
                                                  "$(spec.name)_sweep_$(job_id)"))
    dirs = make_output_tree(sweep_dir)

    @info "Worker starting" job_id task_id hostname = gethostname() julia = VERSION threads = Threads.nthreads()

    shared_mesh_dir = shared_contact_mesh_dir(spec.mesh_build; sweep_dir)
    problem, shared_mesh_path = build_contact_problem(
        spec.boundary_conditions,
        spec.mesh_build;
        mesh_dir = shared_mesh_dir,
        allow_mesh_rebuild = false,
    )
    staged_mesh_path = stage_task_local_contact_mesh(shared_mesh_path, task_id;
                                                     results_root = spec.paths.results_root)
    problem = (; problem..., mesh_path = staged_mesh_path)
    sweep_log_verbose() &&
        @info "Resolved mesh" shared_mesh = shared_mesh_path staged_mesh = staged_mesh_path

    case_positions, gamma_ee_index, chunk_index = select_gamma_ee_chunk_positions(
        task_id,
        spec.gamma_mr_vals,
        spec.gamma_ee_vals,
        layout.jobs_per_gamma_ee;
        order = spec.sweep_order,
    )
    sweep_log_verbose() &&
        @info "Task assignment" task_id gamma_ee_index chunk_index cases = length(
            case_positions,
        ) position_range = (first(case_positions), last(case_positions))

    u0_override = nothing
    warm_start_n_harmonics = nothing
    task_start = now()

    for (case_counter, index_global) in enumerate(case_positions)
        gamma_mr, gamma_ee = gamma_grid_lookup(spec.gamma_mr_vals, spec.gamma_ee_vals,
                                               index_global)
        gamma_total = gamma_mr + gamma_ee
        n_harmonics = log_interpolated_harmonic_count(
            gamma_mr,
            gamma_ee,
            spec.gamma_mr_vals,
            spec.gamma_ee_vals,
            spec.solver_config,
        )
        warm_start_available = spec.use_warm_starts && !isnothing(u0_override)
        restart = warm_start_available ? "warm" : "cold"
        min_accepted_steps = restart == "warm" ? spec.min_warm_start_accepted_steps : 0

        if restart == "cold" || spec.reset_floating_probe_potentials_each_case
            reset_current_contacts!(spec.boundary_conditions, spec.current_targets)
            reset_probe_potentials!(
                spec.boundary_conditions,
                spec.probe_contact_names,
                spec.floating_probe_a0_init,
            )
        end

        sweep_log_verbose() &&
            @info "Starting case" progress = "$(case_counter)/$(length(case_positions))" index = index_global gamma_mr gamma_ee gamma_total n_harmonics restart

        case_start = now()
        case = solve_contact_case(
            problem,
            gamma_mr,
            gamma_ee,
            spec.solver_config,
            spec.mesh_build,
            n_harmonics;
            callbacks_builder = contact_callbacks_builder(
                min_accepted_steps;
                convergence_metric_name = spec.convergence_metric_name,
                convergence_metric_tol = spec.convergence_metric_tol,
                include_max_residual = spec.include_max_residual,
            ),
            u0_override = warm_start_available ? u0_override : nothing,
            previous_n_harmonics = warm_start_n_harmonics,
            run_name = "$(spec.name)_g$(index_global)",
        )
        metric = residual_convergence_metric(case.sol, case.semi)
        isfinite(metric) ||
            error("Nonfinite $(spec.convergence_metric_name) for case $(index_global)")

        outputs = write_current_control_outputs!(dirs, spec, case, gamma_mr, gamma_ee, metric)
        sweep_log_verbose() &&
            @info "Finished case" index = index_global duration = Dates.canonicalize(
                Dates.CompoundPeriod(now() - case_start),
            ) metric current_mismatch = outputs.current_mismatch transport = basename(
                outputs.transport,
            )

        if spec.use_warm_starts
            u0_override = copy(case.sol.u[end])
            warm_start_n_harmonics = case.n_harmonics
        else
            u0_override = nothing
            warm_start_n_harmonics = nothing
        end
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

# ------------------------------------------------------------------------------------------
# Public entry points
# ------------------------------------------------------------------------------------------
# Script-facing entrypoints.

current_control_sweep_mode() = haskey(ENV, "SLURM_ARRAY_TASK_ID") ? :worker : :submit

function run_current_control_sweep!(spec::CurrentControlSweepSpec)
    if current_control_sweep_mode() == :submit
        return submit_current_control_sweep!(spec)
    else
        return worker_current_control_sweep!(spec)
    end
end

run_current_control_submit!(spec::CurrentControlSweepSpec) = submit_current_control_sweep!(spec)
run_current_control_worker!(spec::CurrentControlSweepSpec) = worker_current_control_sweep!(spec)

function run_current_control_smoke_test(spec::CurrentControlSweepSpec)
    problem, resolved_mesh_path = build_contact_problem(
        spec.boundary_conditions,
        spec.mesh_build;
        mesh_dir = shared_contact_mesh_dir(spec.mesh_build),
        allow_mesh_rebuild = true,
        mesh_builder = build_fan_slenderness_matched_hohqmesh,
    )
    @info "Resolved mesh" mesh = resolved_mesh_path

    gamma_mr = spec.gamma_mr_vals[cld(length(spec.gamma_mr_vals), 2)]
    gamma_ee = spec.gamma_ee_vals[cld(length(spec.gamma_ee_vals), 2)]
    n_harmonics = log_interpolated_harmonic_count(
        gamma_mr,
        gamma_ee,
        spec.gamma_mr_vals,
        spec.gamma_ee_vals,
        spec.solver_config,
    )
    smoke_dir = mktempdir(; prefix = "$(spec.name)_smoke_")
    metadata_dir = joinpath(smoke_dir, "metadata")
    mkpath(metadata_dir)
    current_control_sweep_metadata!(metadata_dir, spec)

    reset_current_contacts!(spec.boundary_conditions, spec.current_targets)
    reset_probe_potentials!(
        spec.boundary_conditions,
        spec.probe_contact_names,
        spec.floating_probe_a0_init,
    )
    cold_case = solve_contact_case(
        problem,
        gamma_mr,
        gamma_ee,
        spec.solver_config,
        spec.mesh_build,
        n_harmonics;
        callbacks_builder = contact_callbacks_builder(
            0;
            convergence_metric_name = spec.convergence_metric_name,
            convergence_metric_tol = spec.convergence_metric_tol,
            include_max_residual = spec.include_max_residual,
        ),
        run_name = "$(spec.name)_smoke_cold",
    )
    cold_metric = residual_convergence_metric(cold_case.sol, cold_case.semi)
    ensure_flush_callback!(
        cold_case.semi,
        spec.solver_config;
        convergence_metric_name = spec.convergence_metric_name,
        convergence_metric_tol = spec.convergence_metric_tol,
    )

    reset_current_contacts!(spec.boundary_conditions, spec.current_targets)
    reset_probe_potentials!(
        spec.boundary_conditions,
        spec.probe_contact_names,
        spec.floating_probe_a0_init,
    )
    warm_case = solve_contact_case(
        problem,
        gamma_mr,
        gamma_ee,
        spec.solver_config,
        spec.mesh_build,
        n_harmonics;
        callbacks_builder = contact_callbacks_builder(
            spec.min_warm_start_accepted_steps;
            convergence_metric_name = spec.convergence_metric_name,
            convergence_metric_tol = spec.convergence_metric_tol,
            include_max_residual = spec.include_max_residual,
        ),
        u0_override = copy(cold_case.sol.u[end]),
        run_name = "$(spec.name)_smoke_warm",
    )
    warm_metric = residual_convergence_metric(warm_case.sol, warm_case.semi)

    for (label, metric) in (("cold", cold_metric), ("warm", warm_metric))
        isfinite(metric) || error("Nonfinite $(spec.convergence_metric_name) in $(label)")
        metric <= spec.convergence_metric_tol ||
            error("Smoke $(label) solve did not satisfy $(spec.convergence_metric_name)")
    end

    dirs = (transport = smoke_dir, cartesian = smoke_dir, mesh_native = smoke_dir)
    write_current_control_outputs!(dirs, spec, warm_case, gamma_mr, gamma_ee, warm_metric)

    metadata = TOML.parsefile(joinpath(metadata_dir, "sweep.toml"))
    metadata["solver"]["polydeg"] == spec.solver_config.polydeg ||
        error("Smoke metadata polydeg mismatch")
    metadata["solver"]["cfl"] == spec.solver_config.cfl ||
        error("Smoke metadata CFL mismatch")

    @info "Smoke test complete" smoke_dir gamma_mr gamma_ee cold_metric warm_metric
    return nothing
end
