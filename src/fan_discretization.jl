# ------------------------------------------------------------------------------------------
# Fan semidiscretization: staged mesh, DGSEM, harmonic collision source
# ------------------------------------------------------------------------------------------

function stage_worker_mesh(source_mesh_path::AbstractString, sweep_dir::AbstractString,
                           task_id::Integer; prefix::AbstractString = "fan_mesh")
    stage_root = get(ENV, "SLURM_TMPDIR", joinpath(sweep_dir, "mesh"))
    stage_dir = joinpath(stage_root, "$(prefix)_task_$(task_id)")
    mkpath(stage_dir)

    staged_mesh_path = joinpath(stage_dir, basename(source_mesh_path))
    cp(source_mesh_path, staged_mesh_path; force = true)
    return staged_mesh_path
end

function trixi_boundary_conditions(boundary_conditions::Dict{Symbol, Any};
                                   names = (:walls, :south, :southeast, :east, :northeast, :north))
    return NamedTuple{names}(boundary_conditions[name] for name in names)
end

function zero_initial_condition(x, t, equations)
    return zero(SVector{Trixi.nvariables(equations), typeof(equations.v_fermi)})
end

function build_fan_semidiscretization(mesh_path, boundary_conditions, gamma_mr, gamma_ee, gamma3,
                                      config; v_fermi = 1.0, mesh_polydeg = 1,
                                      boundary_symbols = [:walls, :south, :southeast, :east,
                                                          :northeast, :north])
    mesh = Trixi.P4estMesh{2}(mesh_path; polydeg = mesh_polydeg, boundary_symbols)
    equations = IsotropicFermiHarmonics2D(config.max_harmonic_auto; v_fermi)
    collision = LinearCollisionMatrix(equations; gamma_mr, gamma_mc = gamma_ee, gamma_3 = gamma3)
    solver = Trixi.DGSEM(polydeg = config.polydeg, surface_flux = Trixi.flux_lax_friedrichs)
    return Trixi.SemidiscretizationHyperbolic(
        mesh,
        equations,
        zero_initial_condition,
        solver;
        source_terms = collision,
        boundary_conditions = trixi_boundary_conditions(boundary_conditions),
    )
end

function solve_fan_case(mesh_path, boundary_conditions, gamma_mr, gamma_ee, gamma3, config;
                        callbacks_builder, u0_override = nothing, name = "fan",
                        v_fermi = 1.0, initial_dt = 1.0e-3)
    semi = build_fan_semidiscretization(
        mesh_path,
        boundary_conditions,
        gamma_mr,
        gamma_ee,
        gamma3,
        config;
        v_fermi,
    )
    ode = Trixi.semidiscretize(semi, (0.0, config.tspan_end))
    ode = isnothing(u0_override) ? ode : SciMLBase.remake(ode; u0 = u0_override)
    callbacks = callbacks_builder(semi, ode, config, name)
    sol = SciMLBase.solve(
        ode,
        SSPRK43();
        adaptive = false,
        dt = initial_dt,
        callback = callbacks,
        save_everystep = false,
    )
    return sol, semi
end
