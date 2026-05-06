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
# In particular, this script biases fixed current around a corner between S and E in the
# and saves contact potentials at N, NE, S, SE, SW

using Dates
using HDF5
using OrdinaryDiffEqSSPRK
using Printf
using SciMLBase
using Sockets: gethostname
using StaticArrays
using FermiSea # my package!!
using Trixi

# some helpers:
using CharacterizingElectronicScatteringRates: contact_potential, gamma_grid_lookup,
    log_interpolated_harmonic_count, resize_warm_start, select_slice_chunk_case_positions,
    steady_residual_callback_set

# Setup:
name = "simple_geometries_fan_dogleg"
project_root = normpath(joinpath(@__DIR__, ".."))
project_env = project_root
geometry_path = joinpath(project_root, "assets", "fan_slenderness_matched.geo")
include(joinpath(project_root, "assets", "fan_slenderness_matched.jl"))
results_root = joinpath(project_root, "results")
mkpath(results_root)

drive_current = 0.1
p_scatter = 1.0 # diffuse walls
use_warm_starts = true
min_warm_start_accepted_steps = 2000 # take at least this many steps
residual_stop_tol = 1.0e-5
cartesian_nvisnodes = 400 # save data on 400 x 400 cartesian grid for analysis
mesh_native_refine = 6 # for saving data at high res, refine mesh locally

# mesh path and polynomial degree for Trixi
mesh_path = joinpath(project_root, "assets", "fan_slenderness_matched.inp")
mesh_polydeg = 1 # TODO: need this or not?

# sweep on log scales where the "center" of the sweep is gamma^-1 = min arm width
gamma_center = 1 / 0.12
gamma_log_center = log10(gamma_center)
gamma_log_min = gamma_log_center - 2
gamma_log_max = gamma_log_center + 2
gamma_mr_log_max = log10(8.3)
gamma_mr_vals = collect(10 .^ range(gamma_log_min, gamma_mr_log_max, length = 40))
gamma_ee_vals = collect(10 .^ range(gamma_log_min, gamma_log_max, length = 40))

# pick which boundary voltages we want to save eventually
probe_contact_names = (:north, :northeast, :southeast)

# how many jobds we want to run; then break up our total of 1600 cases evenly across jobs
n_jobs_target = 800
@assert n_jobs_target % length(gamma_ee_vals) == 0
jobs_per_gamma_ee = n_jobs_target ÷ length(gamma_ee_vals)
n_jobs = length(gamma_ee_vals) * jobs_per_gamma_ee

# ------------------------------------------------------------------------------------------
# Submit Mode
# ------------------------------------------------------------------------------------------

# if there is no SLURM_ARRAY_TASK_ID set, we are in "submit mode"...
if !haskey(ENV, "SLURM_ARRAY_TASK_ID")
    @info "Submit" name basename(geometry_path) n_jobs

    timestamp = Dates.format(now(), "yyyy-mm-dd_HHMMSS")
    sweep_dir = joinpath(results_root, "$(name)_sweep_$(timestamp)")
    log_dir = joinpath(sweep_dir, "logs")
    mkpath(log_dir)

    # copy the geometry file to the sweep directory for posterity
    cp(geometry_path, joinpath(sweep_dir, basename(geometry_path)); force = true)

    slurm_cpus = 8
    slurm_out = joinpath(log_dir, "slurm-%A_%a.out")
    slurm_err = joinpath(log_dir, "slurm-%A_%a.err")
    export_list = "ALL,EK_SWEEP_DIR=$(sweep_dir),JULIA_NUM_THREADS=$(slurm_cpus)"
    cmd = String[
        "sbatch",
        "--array=1-$(n_jobs)",
        "--job-name=$(name)_sweep",
        "--time=24:00:00",
        "--cpus-per-task=$(slurm_cpus)",
        "--mem=8G",
        "--account=ucb485_asc2",
        "--partition=amilan",
        "--qos=normal",
        "--output=$(slurm_out)",
        "--error=$(slurm_err)",
        "--export=$(export_list)",
        "--chdir=$(project_root)",
        "--wrap=julia --project=$(project_env) --threads=$(slurm_cpus) $(abspath(@__FILE__))",
    ]
    run(Cmd(cmd))
    @info "Submitted" sweep_dir mesh = basename(mesh_path)
    flush(stdout)
    flush(stderr)
    exit(0)
end

# ------------------------------------------------------------------------------------------
# Worker Mode
# ------------------------------------------------------------------------------------------

job_id = get(ENV, "SLURM_ARRAY_JOB_ID", "local")
task_id = parse(Int, ENV["SLURM_ARRAY_TASK_ID"])
sweep_dir = get(ENV, "EK_SWEEP_DIR", joinpath(results_root, "$(name)_sweep_$(job_id)"))
transport_dir = joinpath(sweep_dir, "data", "transport")
cartesian_dir = joinpath(sweep_dir, "data", "cartesian")
mesh_native_dir = joinpath(sweep_dir, "data", "mesh_native")

# create path
mkpath(transport_dir)
mkpath(cartesian_dir)
mkpath(mesh_native_dir)

@info "Worker" job_id task_id gethostname()

# Staged .inp: many concurrent readers on one shared mesh file can misbehave on NFS.
stage_dir = mktempdir(; prefix="fan_dogleg_mesh_")
staged_mesh_path = joinpath(stage_dir, basename(mesh_path))
cp(mesh_path, staged_mesh_path; force = true)

solver = DGSEM(polydeg = 3, surface_flux = flux_lax_friedrichs)
tspan = (0.0, 1.0e8)
initial_dt = 1.0e-3

n_mr = length(gamma_mr_vals)
case_positions = select_slice_chunk_case_positions(task_id, n_mr, jobs_per_gamma_ee)
@info "Task" task_id length(case_positions) first(case_positions) last(case_positions)

u0_override = nothing
warm_n_harm = nothing
t0 = now()

for (k_case, index_global) in enumerate(case_positions)
    gamma_mr, gamma_ee = gamma_grid_lookup(gamma_mr_vals, gamma_ee_vals, index_global)
    n_harmonics = log_interpolated_harmonic_count(
        gamma_mr,
        gamma_ee,
        gamma_mr_vals,
        gamma_ee_vals,
        (; min_harmonic = 10, max_harmonic_auto = 100),
    )

    warm = use_warm_starts && !isnothing(u0_override)
    min_acc = warm ? min_warm_start_accepted_steps : 0
    boundary_conditions = (;
        walls = MaxwellWallBC(p_scatter),
        south = CurrentContactBC(-drive_current),
        southeast = FloatingProbeBC(),
        east = CurrentContactBC(drive_current),
        northeast = FloatingProbeBC(),
        north = FloatingProbeBC(),
    )
    boundary_symbols = sort(collect(keys(boundary_conditions)))

    mesh = P4estMesh{2}(staged_mesh_path; polydeg = mesh_polydeg, boundary_symbols)
    equations = IsotropicFermiHarmonics2D(n_harmonics; v_fermi = 1.0)
    collisions = LinearCollisionMatrix(equations; gamma_mr = gamma_mr, gamma_mc = gamma_ee)
    initial_condition(x, t, eq) = zero(SVector{nvariables(eq), typeof(eq.v_fermi)})
    semi = SemidiscretizationHyperbolic(
        mesh,
        equations,
        initial_condition,
        solver;
        source_terms = SourceTerms(collisions),
        boundary_conditions,
    )
    ode = semidiscretize(semi, tspan)

    # warm start
    if !isnothing(u0_override)
        ode = if length(u0_override) == length(ode.u0)
            SciMLBase.remake(ode; u0 = copy(u0_override))
        else
            isnothing(warm_n_harm) && error("warm start without previous_n_harmonics")
            u0r = resize_warm_start(u0_override, ode.u0, warm_n_harm, n_harmonics).u0
            SciMLBase.remake(ode; u0 = u0r)
        end
    end


    # set up the group of callbacks we are using:
    steady_callback_config = (;
        cfl = 0.5,
        log_every = 500,
        residual_tol = 1.0e-5,
        residual_reltol = 0.0,
    )

    # solve
    sol = SciMLBase.solve(
        ode,
        SSPRK43();
        adaptive = false,
        dt = initial_dt,
        callback = steady_residual_callback_set(semi, steady_callback_config, min_acc, residual_stop_tol),
        save_everystep = false,
    )

    # compute final residual and probe potentials
    final_du = similar(sol.u[end])
    sol.prob.f(final_du, sol.u[end], sol.prob.p, sol.t[end])
    metric = Trixi.residual_steady_state(Trixi.wrap_array(final_du, semi), semi.equations)

    probes = Dict(nm => contact_potential(semi, getproperty(boundary_conditions, nm)) for nm in probe_contact_names)

    gmr_s = @sprintf("%0.3e", gamma_mr)
    gee_s = @sprintf("%0.3e", gamma_ee)
    base = "fan_dogleg_gmr_$(gmr_s)_gee_$(gee_s)"

    # save transport summary only (no space-resolved fields)
    transport_path = joinpath(transport_dir, base * "_transport.h5")
    h5open(transport_path, "w") do file
        a = attributes(file)
        a["gamma_mr"] = gamma_mr
        a["gamma_ee"] = gamma_ee
        a["n_harmonics"] = n_harmonics
        a["residual_metric"] = metric
        file["probe_voltages"] = [probes[nm] for nm in probe_contact_names]
    end

    # save space-resolved data interpolated on cartesian grid for analysis
    cartesian_path = joinpath(cartesian_dir, base * "_grid.h5")
    save_cartesian(sol, semi, cartesian_path; nvisnodes = cartesian_nvisnodes)
    h5open(cartesian_path, "r+") do file
        a = attributes(file)
        a["gamma_mr"] = gamma_mr
        a["gamma_ee"] = gamma_ee
        a["n_harmonics"] = n_harmonics
        haskey(file, "probe_voltages") && delete_object(file, "probe_voltages")
        file["probe_voltages"] = [probes[nm] for nm in probe_contact_names]
    end

    # save space-resolved data with full mesh info for prettier visualizations
    mesh_native_path = joinpath(mesh_native_dir, base * "_mesh_native.h5")
    save_mesh_native(sol, semi, mesh_native_path; refine = mesh_native_refine)
    h5open(mesh_native_path, "r+") do file
        a = attributes(file)
        a["gamma_mr"] = gamma_mr
        a["gamma_ee"] = gamma_ee
        a["n_harmonics"] = n_harmonics
        haskey(file, "probe_voltages") && delete_object(file, "probe_voltages")
        file["probe_voltages"] = [probes[nm] for nm in probe_contact_names]
    end

    @info "Case" k_case index_global gamma_mr gamma_ee metric

    # save warm start data for use in subsequent simulations
    if use_warm_starts
        u0_override = copy(sol.u[end])
        warm_n_harm = n_harmonics
    else
        u0_override = warm_n_harm = nothing
    end
end

@info "Task done" task_id cases = length(case_positions) elapsed = Dates.canonicalize(Dates.CompoundPeriod(now() - t0))
flush(stdout)
flush(stderr)
