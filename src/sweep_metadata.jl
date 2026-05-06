# ------------------------------------------------------------------------------------------
# TOML metadata and output directory layout
# ------------------------------------------------------------------------------------------

function solver_metadata(config; extra = Dict{String, Any}())
    metadata = Dict{String, Any}(
        "min_harmonic" => config.min_harmonic,
        "max_harmonic_auto" => config.max_harmonic_auto,
        "polydeg" => config.polydeg,
        "tspan_end" => config.tspan_end,
        "residual_tol" => config.residual_tol,
        "residual_reltol" => config.residual_reltol,
        "cfl" => config.cfl,
        "log_every" => config.log_every,
        "initial_dt" => config.initial_dt,
    )
    merge!(metadata, extra)
    return metadata
end

function write_toml_metadata!(sweep_dir; solver, sweep, slurm, grid)
    meta = Dict("solver" => solver, "sweep" => sweep, "slurm" => slurm, "grid" => grid)
    open(joinpath(sweep_dir, "sweep.toml"), "w") do io
        TOML.print(io, meta)
    end
    return nothing
end

function make_output_tree(sweep_dir; cartesian_subdir = "cartesian", mesh_native_subdir = "mesh_native")
    data_dir = joinpath(sweep_dir, "data")
    dirs = (
        data = data_dir,
        transport = joinpath(data_dir, "transport"),
        cartesian = joinpath(data_dir, cartesian_subdir),
        mesh_native = joinpath(data_dir, mesh_native_subdir),
        logs = joinpath(sweep_dir, "logs"),
    )
    mkpath(dirs.transport)
    mkpath(dirs.cartesian)
    mkpath(dirs.mesh_native)
    mkpath(dirs.logs)
    return dirs
end

function write_gamma_grid_sweep_metadata!(sweep_dir, solver_config, sweep_metadata, slurm_metadata,
                                          gamma_mr_vals, gamma_ee_vals)
    write_toml_metadata!(
        sweep_dir;
        solver = solver_metadata(
            solver_config;
            extra = Dict(
                "use_source_timestep_estimator" => solver_config.use_source_timestep_estimator,
                "source_timestep_safety" => solver_config.source_timestep_safety,
                "harmonic_schedule" => "log_interp_geometric_mean_gamma",
            ),
        ),
        sweep = sweep_metadata,
        slurm = slurm_metadata,
        grid = Dict(
            "gamma_mr_vals" => collect(gamma_mr_vals),
            "gamma_ee_vals" => collect(gamma_ee_vals),
        ),
    )
end
