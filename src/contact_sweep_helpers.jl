# ------------------------------------------------------------------------------------------
# Contact problems: warm-start, probes, callbacks, mesh staging, DG solve
# ------------------------------------------------------------------------------------------

function log_interpolated_harmonic_count(gamma_mr, gamma_ee, gamma_mr_vals, gamma_ee_vals, config)
    gamma_ref = sqrt(Float64(gamma_mr) * Float64(gamma_ee))
    gamma_min = min(minimum(gamma_mr_vals), minimum(gamma_ee_vals))
    gamma_max = max(maximum(gamma_mr_vals), maximum(gamma_ee_vals))
    log_gamma = clamp(log10(gamma_ref), log10(gamma_min), log10(gamma_max))
    gamma_fraction = (log_gamma - log10(gamma_min)) / (log10(gamma_max) - log10(gamma_min))

    log_harmonic_min = log10(config.min_harmonic)
    log_harmonic_max = log10(config.max_harmonic_auto)
    log_harmonics = log_harmonic_max + gamma_fraction * (log_harmonic_min - log_harmonic_max)
    return round(Int, 10^log_harmonics)
end

function resize_warm_start(u_prev, u_target_template, previous_n_harmonics::Int,
                           requested_n_harmonics::Int)
    previous_nvars = 2 * previous_n_harmonics + 1
    requested_nvars = 2 * requested_n_harmonics + 1
    previous_length = length(u_prev)
    target_length = length(u_target_template)

    previous_length % previous_nvars == 0 ||
        error("Warm start length $(previous_length) is not divisible by previous nvars $(previous_nvars)")
    target_length % requested_nvars == 0 ||
        error("Target state length $(target_length) is not divisible by requested nvars $(requested_nvars)")

    previous_blocks = previous_length ÷ previous_nvars
    requested_blocks = target_length ÷ requested_nvars
    previous_blocks == requested_blocks ||
        error("Warm start spatial block count $(previous_blocks) does not match target $(requested_blocks)")

    previous_state = reshape(u_prev, previous_nvars, previous_blocks)
    resized_state = zeros(eltype(u_target_template), requested_nvars, previous_blocks)
    copied_nvars = min(previous_nvars, requested_nvars)
    resized_state[1:copied_nvars, :] .= previous_state[1:copied_nvars, :]

    mode = previous_nvars == requested_nvars ? "same" :
           previous_nvars > requested_nvars ? "truncated" : "padded"
    return (u0 = vec(resized_state), mode = mode, copied_nvars = copied_nvars)
end

function gamma_grid_lookup(gamma_mr_vals, gamma_ee_vals, idx)
    n_mr = length(gamma_mr_vals)
    i = (idx - 1) % n_mr + 1
    j = (idx - 1) ÷ n_mr + 1
    return gamma_mr_vals[i], gamma_ee_vals[j]
end

function reset_probe_potentials!(boundary_conditions, probe_contact_names, a0)
    for name in probe_contact_names
        bc = boundary_conditions[name]
        bc isa FloatingProbeBC || error("Expected FloatingProbeBC for $(name), got $(typeof(bc))")
        boundary_conditions[name] = FloatingProbeBC()
    end
    return nothing
end

function current_control_targets(drive_current::Real, drain_contact::Symbol)
    return Dict{Symbol, Float64}(
        :south => -Float64(drive_current),
        drain_contact => Float64(drive_current),
    )
end

function compute_current_mismatch(contact_currents, drain_contact::Symbol; source_contact::Symbol = :south)
    source_current = contact_currents[source_contact]
    source_magnitude = abs(source_current)
    source_magnitude > sqrt(eps(Float64)) || return Inf
    return abs(contact_currents[drain_contact] + source_current) / source_magnitude
end

function a0_residual_metric(u_ode, du_ode, semi; abstol::Float64, reltol::Float64)
    u = Trixi.wrap_array(u_ode, semi)
    du = Trixi.wrap_array(du_ode, semi)
    equations = semi.equations
    node_range = Trixi.eachnode(semi.solver)

    best_ratio = -Inf
    best_raw = NaN
    best_scale = NaN
    best_threshold = NaN

    @inbounds for element in Trixi.eachelement(semi.solver, semi.cache), j in node_range, i in node_range
        u_local = Trixi.get_node_vars(u, equations, semi.solver, i, j, element)
        du_local = Trixi.get_node_vars(du, equations, semi.solver, i, j, element)
        raw = abs(Float64(du_local[1]))
        scale = abs(Float64(u_local[1]))
        threshold = abstol + reltol * scale
        ratio = threshold > 0 ? raw / threshold : (raw == 0.0 ? 0.0 : Inf)
        if ratio > best_ratio
            best_ratio = ratio
            best_raw = raw
            best_scale = scale
            best_threshold = threshold
        end
    end

    return (ratio = best_ratio, raw = best_raw, scale = best_scale, threshold = best_threshold)
end

function residual_max_diagnostic(du_ode, semi)
    du = Trixi.wrap_array(du_ode, semi)
    equations = semi.equations
    solver = semi.solver
    cache = semi.cache
    variable_names = Trixi.varnames(Trixi.cons2cons, equations)

    best_value = -Inf
    best_variable = 0
    best_i = 0
    best_j = 0
    best_element = 0
    best_x = NaN
    best_y = NaN

    @inbounds for element in Trixi.eachelement(solver, cache), j in Trixi.eachnode(solver), i in Trixi.eachnode(solver)
        for variable in Trixi.eachvariable(equations)
            value = abs(Float64(du[variable, i, j, element]))
            if value > best_value
                coordinates = Trixi.get_node_coords(
                    cache.elements.node_coordinates,
                    equations,
                    solver,
                    i,
                    j,
                    element,
                )
                best_value = value
                best_variable = variable
                best_i = i
                best_j = j
                best_element = element
                best_x = Float64(coordinates[1])
                best_y = Float64(coordinates[2])
            end
        end
    end

    return (
        value = best_value,
        variable = variable_names[best_variable],
        variable_index = best_variable,
        element = best_element,
        i = best_i,
        j = best_j,
        x = best_x,
        y = best_y,
    )
end

function boundary_average_a0(sol, semi, boundary_symbol::Symbol)
    u = wrapped_state_array(sol.u[end], semi)
    _, _, solver, cache = Trixi.mesh_equations_solver_cache(semi)
    boundaries = cache.boundaries
    contravariant_vectors = cache.elements.contravariant_vectors
    weights = solver.basis.weights
    index_range = Trixi.eachnode(solver)
    boundary_indices = semi.boundary_conditions.boundary_symbol_indices[boundary_symbol]

    total = 0.0
    total_weight = 0.0
    for boundary in boundary_indices
        element = boundaries.neighbor_ids[boundary]
        node_indices = boundaries.node_indices[boundary]
        direction = Trixi.indices2direction(node_indices)

        i_start, i_step = Trixi.index_to_start_step_2d(node_indices[1], index_range)
        j_start, j_step = Trixi.index_to_start_step_2d(node_indices[2], index_range)

        i_node = i_start
        j_node = j_start
        for node_index in index_range
            normal = Trixi.get_normal_direction(direction, contravariant_vectors,
                                                i_node, j_node, element)
            weight = weights[node_index] * hypot(normal[1], normal[2])
            state = Trixi.get_node_vars(u, semi.equations, solver, i_node, j_node, element)
            total += weight * Float64(state[1])
            total_weight += weight
            i_node += i_step
            j_node += j_step
        end
    end

    total_weight > 0 || error("No boundary nodes found for $(boundary_symbol)")
    return total / total_weight
end

function collect_probe_potentials(sol, semi, probe_contact_names)
    potentials = Dict{Symbol, Float64}()
    for name in probe_contact_names
        potentials[name] = boundary_average_a0(sol, semi, name)
    end
    return potentials
end

function reset_current_contacts!(boundary_conditions, current_targets)
    for name in keys(current_targets)
        bc = boundary_conditions[name]
        bc isa CurrentContactBC || error("Expected CurrentContactBC for $(name), got $(typeof(bc))")
        boundary_conditions[name] = CurrentContactBC(current_targets[name])
    end
    return nothing
end

function contact_potential(semi, bc::Union{CurrentContactBC, FloatingProbeBC})
    _, equations, solver, cache = Trixi.mesh_equations_solver_cache(semi)
    return Float64(FermiSea._current_contact_potential(bc, equations, solver, cache))
end

function steady_residual_callback_set(semi, config, min_accepted_steps::Int, convergence_metric_tol)
    callbacks = Any[Trixi.StepsizeCallback(cfl = config.cfl), FlushOutputCallback(; interval = config.log_every)]
    push!(
        callbacks,
        SciMLBase.DiscreteCallback(
            (u, t, integrator) -> integrator.stats.naccept > 0 &&
                (integrator.stats.naccept == 1 || integrator.stats.naccept % config.log_every == 0),
            integrator -> begin
                du_ode = Trixi.get_du(integrator)
                integrator.f(du_ode, integrator.u, integrator.p, integrator.t)
                residual = compute_residual(integrator, semi)
                metric = a0_residual_metric(
                    integrator.u,
                    du_ode,
                    semi;
                    abstol = config.residual_tol,
                    reltol = config.residual_reltol,
                )
                max_residual = residual_max_diagnostic(du_ode, semi)
                @info "Progress" iter = integrator.stats.naccept t = integrator.t residual metric.raw max_residual.variable
                return nothing
            end;
            save_positions = (false, false),
        ),
    )
    push!(
        callbacks,
        SciMLBase.DiscreteCallback(
            function (u, t, integrator)
                du_ode = Trixi.get_du(integrator)
                integrator.f(du_ode, integrator.u, integrator.p, integrator.t)
                residual = compute_residual(integrator, semi)
                return !isfinite(residual) ||
                       (integrator.stats.naccept >= min_accepted_steps &&
                        residual <= convergence_metric_tol)
            end,
            function (integrator)
                du_ode = Trixi.get_du(integrator)
                integrator.f(du_ode, integrator.u, integrator.p, integrator.t)
                residual = compute_residual(integrator, semi)
                @info "Stop" iter = integrator.stats.naccept residual
                SciMLBase.terminate!(integrator)
            end;
            save_positions = (false, false),
        ),
    )
    return Trixi.CallbackSet(callbacks...)
end

function contact_callback_set(semi, config, min_accepted_steps::Int; convergence_metric_name,
                              convergence_metric_tol, include_max_residual::Bool = false)
    callbacks = Any[
        Trixi.StepsizeCallback(cfl = config.cfl),
        FlushOutputCallback(; interval = config.log_every),
    ]

    progress_callback = SciMLBase.DiscreteCallback(
        (u, t, integrator) -> integrator.stats.naccept > 0 &&
            (integrator.stats.naccept == 1 || integrator.stats.naccept % config.log_every == 0),
        integrator -> begin
            sweep_log_verbose() || return nothing
            du_ode = Trixi.get_du(integrator)
            integrator.f(du_ode, integrator.u, integrator.p, integrator.t)
            residual = compute_residual(integrator, semi)
            metric = a0_residual_metric(
                integrator.u,
                du_ode,
                semi;
                abstol = config.residual_tol,
                reltol = config.residual_reltol,
            )
            if include_max_residual
                max_residual = residual_max_diagnostic(du_ode, semi)
                @info "Progress" iter = integrator.stats.naccept t = round(integrator.t, digits = 4) dt = round(integrator.dt, digits = 6) residual = round(residual, sigdigits = 3) residual_stop_tolerance = convergence_metric_tol residual_variable = max_residual.variable residual_variable_index = max_residual.variable_index residual_x = round(max_residual.x, sigdigits = 5) residual_y = round(max_residual.y, sigdigits = 5) residual_element = max_residual.element raw_a0_residual = round(metric.raw, sigdigits = 3) a0_stop_threshold = round(metric.threshold, sigdigits = 3) a0_scale = round(metric.scale, sigdigits = 3) a0_residual_ratio = round(metric.ratio, sigdigits = 3) a0_tolerance_abs = config.residual_tol a0_tolerance_rel = config.residual_reltol
            else
                @info "Progress" iter = integrator.stats.naccept t = round(integrator.t, digits = 4) dt = round(integrator.dt, digits = 6) residual = round(residual, sigdigits = 3) residual_stop_tolerance = convergence_metric_tol raw_a0_residual = round(metric.raw, sigdigits = 3) a0_stop_threshold = round(metric.threshold, sigdigits = 3) a0_scale = round(metric.scale, sigdigits = 3) a0_residual_ratio = round(metric.ratio, sigdigits = 3) a0_tolerance_abs = config.residual_tol a0_tolerance_rel = config.residual_reltol
            end
            return nothing
        end;
        save_positions = (false, false),
    )
    push!(callbacks, progress_callback)

    metric_callback = SciMLBase.DiscreteCallback(
        function (u, t, integrator)
            du_ode = Trixi.get_du(integrator)
            integrator.f(du_ode, integrator.u, integrator.p, integrator.t)
            residual = compute_residual(integrator, semi)
            return !isfinite(residual) ||
                   (integrator.stats.naccept >= min_accepted_steps &&
                    residual <= convergence_metric_tol)
        end,
        function (integrator)
            du_ode = Trixi.get_du(integrator)
            integrator.f(du_ode, integrator.u, integrator.p, integrator.t)
            residual = compute_residual(integrator, semi)
            metric = a0_residual_metric(
                integrator.u,
                du_ode,
                semi;
                abstol = config.residual_tol,
                reltol = config.residual_reltol,
            )
            if include_max_residual
                max_residual = residual_max_diagnostic(du_ode, semi)
                if !isfinite(residual) || !isfinite(metric.ratio) || !isfinite(metric.raw)
                    @warn "Stopping on nonfinite convergence diagnostic" iter = integrator.stats.naccept t = integrator.t metric_name = convergence_metric_name metric = residual residual_variable = max_residual.variable residual_variable_index = max_residual.variable_index residual_x = max_residual.x residual_y = max_residual.y residual_element = max_residual.element raw_a0_residual = metric.raw a0_stop_threshold = metric.threshold
                elseif sweep_log_verbose()
                    @info "Stopping on convergence metric" iter = integrator.stats.naccept t = integrator.t metric_name = convergence_metric_name metric = residual tolerance = convergence_metric_tol residual_variable = max_residual.variable residual_variable_index = max_residual.variable_index residual_x = max_residual.x residual_y = max_residual.y residual_element = max_residual.element raw_a0_residual = metric.raw a0_stop_threshold = metric.threshold scale = metric.scale a0_abstol = config.residual_tol a0_reltol = config.residual_reltol
                end
            elseif !isfinite(residual) || !isfinite(metric.ratio) || !isfinite(metric.raw)
                @warn "Stopping on nonfinite convergence diagnostic" iter = integrator.stats.naccept t = integrator.t metric_name = convergence_metric_name metric = residual raw_a0_residual = metric.raw a0_stop_threshold = metric.threshold
            elseif sweep_log_verbose()
                @info "Stopping on convergence metric" iter = integrator.stats.naccept t = integrator.t metric_name = convergence_metric_name metric = residual tolerance = convergence_metric_tol raw_a0_residual = metric.raw a0_stop_threshold = metric.threshold scale = metric.scale a0_abstol = config.residual_tol a0_reltol = config.residual_reltol
            end
            SciMLBase.terminate!(integrator)
        end;
        save_positions = (false, false),
    )
    push!(callbacks, metric_callback)
    return Trixi.CallbackSet(callbacks...)
end

function contact_callbacks_builder(min_accepted_steps::Int; convergence_metric_name,
                                   convergence_metric_tol, include_max_residual::Bool = false)
    return (semi, ode, config, live_visualization, name) -> contact_callback_set(
        semi,
        config,
        min_accepted_steps;
        convergence_metric_name,
        convergence_metric_tol,
        include_max_residual,
    )
end

function residual_convergence_metric(sol, semi)
    final_du_ode = similar(sol.u[end])
    sol.prob.f(final_du_ode, sol.u[end], sol.prob.p, sol.t[end])
    final_du = Trixi.wrap_array(final_du_ode, semi)
    return Trixi.residual_steady_state(final_du, semi.equations)
end

function ensure_flush_callback!(semi, config; convergence_metric_name, convergence_metric_tol)
    callbacks = contact_callback_set(
        semi,
        config,
        0;
        convergence_metric_name,
        convergence_metric_tol,
    )
    callback_text = sprint(show, MIME("text/plain"), callbacks)
    occursin("FlushOutputCallback", callback_text) ||
        error("Expected FlushOutputCallback in contact callback set")
    return nothing
end

function is_valid_abaqus_mesh_file(mesh_path::AbstractString)
    isfile(mesh_path) || return false
    filesize(mesh_path) > 0 || return false
    text = read(mesh_path, String)
    has_node_section = occursin(r"(?mi)^\s*\*NODE\b", text)
    has_element_section = occursin(r"(?mi)^\s*\*ELEMENT\b", text)
    return has_node_section && has_element_section
end

resolved_contact_mesh_path(mesh_dir::AbstractString, mesh_build) =
    joinpath(mesh_dir, mesh_build.name * ".inp")

function shared_contact_mesh_dir(mesh_build; sweep_dir::Union{Nothing, AbstractString} = nothing)
    if !isnothing(sweep_dir)
        return joinpath(sweep_dir, "mesh")
    elseif haskey(ENV, "EK_SWEEP_DIR")
        return joinpath(ENV["EK_SWEEP_DIR"], "mesh")
    elseif hasproperty(mesh_build, :output_dir)
        return mesh_build.output_dir
    else
        return dirname(mesh_build.mesh_path)
    end
end

function task_local_mesh_root(results_root)
    for key in ("SLURM_TMPDIR", "TMPDIR", "TMP")
        root = get(ENV, key, "")
        isempty(root) || return root
    end

    sweep_dir = get(ENV, "EK_SWEEP_DIR", results_root)
    return joinpath(sweep_dir, "tmp")
end

function stage_task_local_contact_mesh(shared_mesh_path::AbstractString, task_id; results_root,
                                       stage_name::AbstractString = "fan_contact_mesh")
    sweep_tag = haskey(ENV, "EK_SWEEP_DIR") ? basename(ENV["EK_SWEEP_DIR"]) : "local"
    stage_dir = joinpath(task_local_mesh_root(results_root), stage_name, sweep_tag, "task_$(task_id)")
    mkpath(stage_dir)

    staged_mesh_path = joinpath(stage_dir, basename(shared_mesh_path))
    cp(shared_mesh_path, staged_mesh_path; force = true)
    is_valid_abaqus_mesh_file(staged_mesh_path) ||
        error("Staged mesh copy is invalid: $(staged_mesh_path)")
    return staged_mesh_path
end

function build_contact_problem(boundary_conditions, mesh_build; mesh_dir::AbstractString,
                               allow_mesh_rebuild::Bool = false, mesh_builder = nothing)
    if is_valid_abaqus_mesh_file(mesh_build.mesh_path)
        problem = (; mesh_path = mesh_build.mesh_path, boundary_conditions)
        return problem, mesh_build.mesh_path
    end

    mkpath(mesh_dir)
    resolved_mesh_path = resolved_contact_mesh_path(mesh_dir, mesh_build)
    if !is_valid_abaqus_mesh_file(resolved_mesh_path)
        if allow_mesh_rebuild
            isnothing(mesh_builder) && error("allow_mesh_rebuild requires a mesh_builder function")
            isfile(resolved_mesh_path) &&
                @warn "Existing mesh file is missing Abaqus node/element data; rebuilding" mesh = resolved_mesh_path size = filesize(resolved_mesh_path)
            mesh_builder(
                mesh_dir;
                name = mesh_build.name,
                background_spacing = mesh_build.background_spacing,
                mesh_polydeg = mesh_build.mesh_polydeg,
                mesh_file_format = mesh_build.mesh_file_format,
                smoother_iterations = mesh_build.smoother_iterations,
                background_padding_factor = mesh_build.background_padding_factor,
                subdivision_maximum = mesh_build.subdivision_maximum,
                verbose = true,
            )
        else
            file_size = isfile(resolved_mesh_path) ? filesize(resolved_mesh_path) : 0
            error("Resolved mesh is missing or invalid and worker auto-rebuild is disabled: $(resolved_mesh_path) (size=$(file_size) bytes)")
        end
    end
    is_valid_abaqus_mesh_file(resolved_mesh_path) ||
        error("Resolved mesh is not a valid Abaqus mesh file: $(resolved_mesh_path)")
    problem = (; mesh_path = resolved_mesh_path, boundary_conditions)
    return problem, resolved_mesh_path
end

function solve_contact_case(problem, gamma_mr, gamma_ee, solver_config, mesh_build, n_harmonics;
                            callbacks_builder, u0_override = nothing,
                            previous_n_harmonics = nothing, min_accepted_steps::Int = 0,
                            run_name::AbstractString = "fan_contact", v_fermi = 1.0)
    gamma3 = gamma_ee
    mesh = Trixi.P4estMesh{2}(
        problem.mesh_path;
        polydeg = mesh_build.mesh_polydeg,
        boundary_symbols = sort!(collect(keys(problem.boundary_conditions))),
    )
    equations = IsotropicFermiHarmonics2D(n_harmonics; v_fermi)
    source_terms = SourceTerms(LinearCollisionMatrix(equations;
        gamma_mr,
        gamma_mc = gamma_ee,
        gamma_3 = gamma3,
    ))

    semi = Trixi.SemidiscretizationHyperbolic(
        mesh,
        equations,
        zero_initial_condition,
        Trixi.DGSEM(polydeg = solver_config.polydeg, surface_flux = Trixi.flux_lax_friedrichs);
        source_terms,
        boundary_conditions = (; problem.boundary_conditions...),
    )
    ode = Trixi.semidiscretize(semi, (0.0, solver_config.tspan_end))
    if !isnothing(u0_override)
        warm_u0 = if length(u0_override) == length(ode.u0)
            copy(u0_override)
        else
            isnothing(previous_n_harmonics) &&
                error("Warm start length $(length(u0_override)) does not match solver state $(length(ode.u0)) and previous_n_harmonics was not provided")
            resized = resize_warm_start(u0_override, ode.u0, previous_n_harmonics, n_harmonics)
            if sweep_log_verbose()
                @info "Warm start resized" previous_n_harmonics requested_n_harmonics = n_harmonics mode = resized.mode copied_nvars = resized.copied_nvars previous_length = length(u0_override) requested_length = length(ode.u0)
            end
            resized.u0
        end
        ode = SciMLBase.remake(ode; u0 = warm_u0)
    end
    callbacks = callbacks_builder(semi, ode, solver_config, nothing, run_name)
    sol = SciMLBase.solve(
        ode,
        SSPRK43();
        adaptive = false,
        dt = solver_config.initial_dt,
        callback = callbacks,
        save_everystep = false,
    )
    return (sol = sol, semi = semi, gamma3 = gamma3, n_harmonics = n_harmonics)
end
