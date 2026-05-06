using Test
using HDF5
using CharacterizingElectronicScatteringRates
using FermiSea

function toy_paths()
    root = mktempdir()
    return SweepPaths(;
        root,
        project_env = root,
        results_root = joinpath(root, "results"),
        geometry_path = joinpath(root, "fan.geo"),
        mesh_path = joinpath(root, "fan.inp"),
    )
end

function toy_mesh_build(paths)
    return (
        output_dir = joinpath(paths.root, "assets", "out"),
        name = "fan",
        mesh_path = paths.mesh_path,
        background_spacing = 0.03,
        mesh_polydeg = 1,
        mesh_file_format = "ABAQUS",
        smoother_iterations = 25,
        background_padding_factor = 1.25,
        subdivision_maximum = 8,
    )
end

function toy_current_spec()
    paths = toy_paths()
    drive_current = 0.1
    current_targets = Dict(:south => -drive_current, :north => drive_current)
    boundary_conditions = Dict{Symbol, Any}(
        :walls => MaxwellWallBC(1.0),
        :south => CurrentContactBC(current_targets[:south]),
        :southeast => FloatingProbeBC(),
        :east => FloatingProbeBC(),
        :northeast => FloatingProbeBC(),
        :north => CurrentContactBC(current_targets[:north]),
    )
    return CurrentControlSweepSpec(;
        name = "toy_contact",
        case_prefix = "fan_contact",
        paths,
        slurm = SlurmConfig(; job_name = "toy_contact_sweep"),
        solver_config = SolverConfig(;
            min_harmonic = 2,
            max_harmonic_auto = 4,
            residual_tol = 1.0e-4,
        ),
        mesh_build = toy_mesh_build(paths),
        gamma_mr_vals = [1.0, 2.0, 3.0, 4.0],
        gamma_ee_vals = [10.0, 20.0],
        boundary_conditions,
        current_targets,
        current_contact_names = (:south, :north),
        contact_voltage_names = (:south, :north),
        contact_voltage_values = (NaN, NaN),
        drain_contact_name = :north,
        probe_contact_names = (:northeast, :east, :southeast),
        probe_contact_labels = ("NE", "E", "SE"),
        drive_current,
        convergence_metric_tol = 1.0e-4,
        n_jobs_target = 4,
    )
end

function toy_ohmic_spec()
    paths = toy_paths()
    gamma_ee_vals = [1.0, 10.0]
    gamma3_ratio_vals = [0.1, 1.0]
    cases = tomographic_cases(gamma_ee_vals, gamma3_ratio_vals)
    boundary_conditions = Dict{Symbol, Any}(
        :walls => MaxwellWallBC(1.0),
        :south => CurrentContactBC(-0.1),
        :southeast => OhmicContactBC(0.0),
        :east => OhmicContactBC(0.0),
        :northeast => OhmicContactBC(0.0),
        :north => OhmicContactBC(0.0),
    )
    return OhmicBranchingSweepSpec(;
        name = "toy_tomo",
        case_prefix = "fan_tomo",
        paths,
        slurm = SlurmConfig(; job_name = "toy_tomo_sweep"),
        solver_config = SolverConfig(;
            min_harmonic = 4,
            max_harmonic_auto = 4,
            residual_tol = 1.0e-6,
        ),
        cases,
        grid_metadata = Dict{String, Any}(
            "gamma_mr" => 0.0,
            "gamma_ee_vals" => gamma_ee_vals,
            "gamma3_ratio_vals" => gamma3_ratio_vals,
        ),
        boundary_conditions,
        contact_names = (:south, :southeast, :east, :northeast, :north),
        branch_ratio_contact_names = (:northeast, :east, :southeast),
        branch_ratio_labels = ("NE", "E", "SE"),
        n_harmonics = 4,
        gamma3_policy = :gamma3_ratio_times_gamma_ee,
        convergence_metric_tol = 1.0e-5,
        cartesian_subdir = nothing,
        mesh_native_subdir = nothing,
    )
end

@testset "case naming and iterators" begin
    @test case_basename("fan", (:gmr => 1.0, :gee => 2.0)) ==
          "fan_gmr_1.000e+00_gee_2.000e+00"
    filenames = case_filenames("fan", (:gmr => 1.0, :gee => 2.0))
    @test filenames.transport == "fan_gmr_1.000e+00_gee_2.000e+00_transport.h5"
    @test filenames.cartesian == "fan_gmr_1.000e+00_gee_2.000e+00_grid.h5"

    tomo = tomographic_cases([1.0, 10.0], [0.1, 1.0])
    @test length(tomo) == 4
    @test tomo[1].gamma3 == 0.1
    @test tomo[2].gamma3 == 1.0

    temp = temperature_scaled_cases([2.0], [4.0])
    @test only(temp).gamma3 == 8.0
    @test only(temp).gamma3_ratio == 2.0
end

@testset "layouts and metadata" begin
    current_spec = toy_current_spec()
    layout = current_control_job_layout(current_spec)
    @test layout.n_jobs == 4
    @test layout.jobs_per_gamma_ee == 2
    @test layout.cases_per_job == 2

    current_metadata = sweep_metadata(current_spec)
    @test current_metadata["mesh_background_spacing"] == 0.03
    @test current_metadata["gamma_mr_grid_size"] == 4
    @test current_metadata["south_current_target"] == -0.1

    ohmic_spec = toy_ohmic_spec()
    @test ohmic_job_layout(ohmic_spec).n_jobs == 4
    @test sweep_metadata(ohmic_spec)["n_harmonics"] == 4
    @test case_metadata(ohmic_spec.cases[1], ohmic_spec, 1.0e-8)["gamma3_ratio"] == 0.1
end

@testset "output directories and HDF5 summaries" begin
    current_dirs = prepare_sweep_directory!(mktempdir(), toy_current_spec())
    @test isdir(current_dirs.transport)
    @test isdir(current_dirs.cartesian)
    @test isdir(current_dirs.mesh_native)

    ohmic_dirs = prepare_sweep_directory!(mktempdir(), toy_ohmic_spec())
    @test ohmic_dirs.cartesian == ohmic_dirs.data
    @test isdir(ohmic_dirs.transport)

    path = joinpath(mktempdir(), "transport.h5")
    currents = Dict(:south => -1.0, :northeast => 0.4, :east => 0.3, :southeast => 0.3)
    ratios = Dict(:northeast => 0.4, :east => 0.3, :southeast => 0.3)
    write_transport_summary!(
        path,
        currents,
        ratios,
        "positive_outward_current";
        contact_names = (:south, :northeast, :east, :southeast),
        branch_ratio_contact_names = (:northeast, :east, :southeast),
        branch_ratio_labels = ("NE", "E", "SE"),
        metadata_attrs = Dict("gamma_ee" => 1.0),
    )
    h5open(path, "r") do h5
        @test h5["contact_currents"][:] == [-1.0, 0.4, 0.3, 0.3]
        @test h5["drain_branching_ratios"][:] == [0.4, 0.3, 0.3]
        @test read(attributes(h5)["gamma_ee"]) == 1.0
    end
end

if get(ENV, "EK_RUN_EXPENSIVE_TESTS", "0") == "1"
    include("smoke_contact_sweeps.jl")
end
