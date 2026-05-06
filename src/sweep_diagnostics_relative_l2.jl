# ------------------------------------------------------------------------------------------
# Diagnostics: residuals, a1/b1 norms, relative-L2 callbacks (tomography / temp-scaled sweeps)
# ------------------------------------------------------------------------------------------

function compute_residual(integrator, semi)
    du_ode = Trixi.get_du(integrator)
    integrator.f(du_ode, integrator.u, integrator.p, integrator.t)
    du = Trixi.wrap_array(du_ode, semi)
    return Trixi.residual_steady_state(du, semi.equations)
end

function weighted_a1_b1_l2_norm(state, semi)
    weights = semi.solver.basis.weights
    inverse_jacobian = semi.cache.elements.inverse_jacobian
    node_range = Trixi.eachnode(semi.solver)

    total = 0.0
    @inbounds for element in Trixi.eachelement(semi.solver, semi.cache), j in node_range, i in node_range
        jacobian = 1.0 / inverse_jacobian[i, j, element]
        quadrature_weight = weights[i] * weights[j] * jacobian
        a1 = Float64(state[2, i, j, element])
        b1 = Float64(state[3, i, j, element])
        total += quadrature_weight * (a1 * a1 + b1 * b1)
    end

    return sqrt(total)
end

wrapped_state_array(state, semi) = ndims(state) == 4 ? state : Trixi.wrap_array(state, semi)

function compute_a1_b1_relative_l2_residual(u_ode, du_ode, semi; denominator_floor::Float64)
    denominator_floor > 0 || throw(ArgumentError("denominator_floor must be > 0"))
    u = wrapped_state_array(u_ode, semi)
    du = wrapped_state_array(du_ode, semi)
    numerator = weighted_a1_b1_l2_norm(du, semi)
    denominator = max(weighted_a1_b1_l2_norm(u, semi), denominator_floor)
    return numerator / denominator
end

function relative_l2_callbacks_builder(; minimum_accepted_steps, convergence_metric_name,
                                       convergence_metric_label, convergence_metric_tol,
                                       denominator_floor)
    return (semi, ode, config, name) -> begin
        callbacks = Any[Trixi.StepsizeCallback(cfl = config.cfl)]

        monitor_callback = SciMLBase.DiscreteCallback(
            (u, t, integrator) -> true,
            integrator -> begin
                accepted_steps = integrator.stats.naccept
                log_due = accepted_steps > 0 && accepted_steps % config.log_every == 0
                log_due || return nothing
                sweep_log_verbose() || return nothing

                du_ode = Trixi.get_du(integrator)
                integrator.f(du_ode, integrator.u, integrator.p, integrator.t)
                residual = compute_residual(integrator, semi)
                metric_value = compute_a1_b1_relative_l2_residual(
                    integrator.u,
                    du_ode,
                    semi;
                    denominator_floor,
                )
                u = Trixi.wrap_array(integrator.u, semi)
                u_norm = Trixi.residual_steady_state(u, semi.equations)
                rel_residual = u_norm > 0 ? residual / u_norm : Inf
                @info "Progress" iter = accepted_steps t = round(integrator.t, digits = 4) dt = round(integrator.dt, digits = 6) metric_name = convergence_metric_name metric_label = convergence_metric_label metric_value = round(metric_value, sigdigits = 3) tolerance = convergence_metric_tol residual = round(residual, sigdigits = 3) rel_residual = round(rel_residual, sigdigits = 3)
                flush_logs()
                return nothing
            end;
            save_positions = (false, false),
        )
        push!(callbacks, monitor_callback)

        metric_callback = SciMLBase.DiscreteCallback(
            function (u, t, integrator)
                du_ode = Trixi.get_du(integrator)
                integrator.f(du_ode, integrator.u, integrator.p, integrator.t)
                metric = compute_a1_b1_relative_l2_residual(
                    integrator.u,
                    du_ode,
                    semi;
                    denominator_floor,
                )
                return !isfinite(metric) ||
                       (integrator.stats.naccept >= minimum_accepted_steps &&
                        metric <= convergence_metric_tol)
            end,
            function (integrator)
                du_ode = Trixi.get_du(integrator)
                integrator.f(du_ode, integrator.u, integrator.p, integrator.t)
                metric = compute_a1_b1_relative_l2_residual(
                    integrator.u,
                    du_ode,
                    semi;
                    denominator_floor,
                )
                residual = compute_residual(integrator, semi)
                if !isfinite(metric) || !isfinite(residual)
                    @warn "Stopping on nonfinite convergence diagnostic" iter = integrator.stats.naccept t = integrator.t metric_name = convergence_metric_name metric residual
                else
                    if sweep_log_verbose()
                        @info "Stopping on convergence metric" iter = integrator.stats.naccept t = integrator.t metric_name = convergence_metric_name metric tolerance = convergence_metric_tol residual residual_tolerance = config.residual_tol
                    end
                end
                flush_logs()
                SciMLBase.terminate!(integrator)
            end;
            save_positions = (false, false),
        )
        push!(callbacks, metric_callback)
        return Trixi.CallbackSet(callbacks...)
    end
end
