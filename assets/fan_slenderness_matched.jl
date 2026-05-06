using HOHQMesh

const FAN_SLENDER_POINT3 = Vector{Float64}

fan_slender_point3(x, y) = FAN_SLENDER_POINT3([Float64(x), Float64(y), 0.0])

fan_slender_line_curve(name::Symbol, p0, p1) =
    newEndPointsLineCurve(String(name), fan_slender_point3(p0...), fan_slender_point3(p1...))

fan_slender_arc_point(radius, theta) = (radius * cos(theta), radius * sin(theta))

fan_slender_arc_curve(name::Symbol, radius, start_angle, end_angle) =
    newCircularArcCurve(String(name), fan_slender_point3(0.0, 0.0), Float64(radius),
                        Float64(start_angle), Float64(end_angle), "radians")

function fan_slenderness_matched_geometry_spec(; background_spacing::Real = 0.03)
    radius = 0.22
    theta_se = -0.5091713152452746
    theta_e = -0.32381034441187345
    theta_ne = 0.4132292586997136

    p7 = fan_slender_arc_point(radius, theta_se)
    p8 = fan_slender_arc_point(radius, theta_e)
    p11 = fan_slender_arc_point(radius, -theta_e)
    p12 = fan_slender_arc_point(radius, theta_ne)

    curves = [
        fan_slender_line_curve(:south, (-0.075000, -0.720000), (0.075000, -0.720000)),
        fan_slender_line_curve(:walls, (0.075000, -0.720000), (0.075000, -0.220000)),
        fan_slender_line_curve(:walls, (0.075000, -0.220000), (0.107240, -0.192093)),
        fan_slender_line_curve(:walls, (0.107240, -0.192093), (0.390083, -0.474936)),
        fan_slender_line_curve(:southeast, (0.390083, -0.474936), (0.474935, -0.390083)),
        fan_slender_line_curve(:walls, (0.474935, -0.390083), p7),
        fan_slender_arc_curve(:walls, radius, theta_se, theta_e),
        fan_slender_line_curve(:walls, p8, (0.675233, -0.070000)),
        fan_slender_line_curve(:east, (0.675233, -0.070000), (0.675233, 0.070000)),
        fan_slender_line_curve(:walls, (0.675233, 0.070000), p11),
        fan_slender_arc_curve(:walls, radius, -theta_e, theta_ne),
        fan_slender_line_curve(:walls, p12, (0.578606, 0.465469)),
        fan_slender_line_curve(:northeast, (0.578606, 0.465469), (0.465469, 0.578606)),
        fan_slender_line_curve(:walls, (0.465469, 0.578606), (0.088345, 0.201482)),
        fan_slender_line_curve(:walls, (0.088345, 0.201482), (0.075000, 0.220000)),
        fan_slender_line_curve(:walls, (0.075000, 0.220000), (0.075000, 0.720000)),
        fan_slender_line_curve(:north, (0.075000, 0.720000), (-0.075000, 0.720000)),
        fan_slender_line_curve(:walls, (-0.075000, 0.720000), (-0.075000, 0.220000)),
        fan_slender_line_curve(:walls, (-0.075000, 0.220000), (-0.075000, -0.220000)),
        fan_slender_line_curve(:walls, (-0.075000, -0.220000), (-0.075000, -0.720000)),
    ]

    boundary_symbols = (:walls, :south, :southeast, :east, :northeast, :north)

    return (; curves, background_spacing = Float64(background_spacing), boundary_symbols)
end

fan_slenderness_matched_bounds() = (;
    xmin = -0.075000,
    xmax = 0.675233,
    ymin = -0.720000,
    ymax = 0.720000,
)

function repair_fan_slenderness_matched_control_file!(control_file::AbstractString)
    control_text = read(control_file, String)
    control_input = match(r"(?s)\\begin\{CONTROL_INPUT\}.*?\\end\{CONTROL_INPUT\}",
                          control_text)
    model = match(r"(?s)\\begin\{MODEL\}.*?\\end\{MODEL\}", control_text)

    if control_input === nothing || model === nothing
        error("Could not repair HOHQMesh control file at $control_file")
    end

    open(control_file, "w") do io
        write(io, control_input.match)
        write(io, "\n")
        write(io, model.match)
        write(io, "\n")
    end

    return control_file
end

function fan_slenderness_mesh_extension(mesh_file_format::AbstractString)
    if mesh_file_format == "ABAQUS"
        return ".inp"
    elseif mesh_file_format in ("ISM", "ISM-V2", "ISM-v2")
        return ".mesh"
    else
        error("Unsupported HOHQMesh mesh file format: $mesh_file_format")
    end
end

function fan_slenderness_runtime_name(name::AbstractString)
    # HOHQMesh truncates long basenames and can overwrite the mesh with its
    # bad-element report when both collapse to the same shortened stem.
    return ncodeunits(name) <= 8 ? String(name) : "fan_sm"
end

function resolve_fan_slenderness_mesh_file(output_dir::AbstractString,
                                           expected_mesh_file::AbstractString,
                                           mesh_file_format::AbstractString)
    isfile(expected_mesh_file) && return expected_mesh_file

    mesh_extension = fan_slenderness_mesh_extension(mesh_file_format)
    expected_stem = splitext(basename(expected_mesh_file))[1]
    candidate_paths = String[]
    if isdir(output_dir)
        for entry in readdir(output_dir; join = true)
            isfile(entry) || continue
            basename(entry) == basename(expected_mesh_file) && return entry
            endswith(lowercase(entry), ".control") && continue
            endswith(lowercase(entry), ".tec") && continue
            endswith(lowercase(entry), ".txt") && continue
            basename(entry) == expected_stem && push!(candidate_paths, entry)
            startswith(splitext(basename(entry))[1], expected_stem) && push!(candidate_paths, entry)
            endswith(lowercase(entry), lowercase(mesh_extension)) && push!(candidate_paths, entry)
            startswith(basename(entry), expected_stem) && push!(candidate_paths, entry)
        end
    end

    unique!(candidate_paths)

    if isempty(candidate_paths)
        return expected_mesh_file
    elseif length(candidate_paths) == 1
        return only(candidate_paths)
    end

    matching_prefix_paths = filter(path -> startswith(splitext(basename(path))[1], expected_stem[1:min(end, 6)]),
                                   candidate_paths)
    if length(matching_prefix_paths) == 1
        return only(matching_prefix_paths)
    end

    sort!(candidate_paths; by = path -> stat(path).mtime)
    return last(candidate_paths)
end

function add_fan_slenderness_matched_background_grid!(project, background_spacing::Real;
                                                      background_padding_factor::Real = 1.25)
    bounds = fan_slenderness_matched_bounds()
    spacing = Float64(background_spacing)
    left_padding = Float64(background_padding_factor) * spacing
    bottom_padding = spacing
    right_padding = max(2.0, Float64(background_padding_factor)) * spacing
    top_padding = spacing
    x0 = [bounds.xmin - left_padding, bounds.ymin - bottom_padding, 0.0]
    x_upper = bounds.xmax + right_padding
    y_upper = bounds.ymax + top_padding
    steps = [ceil(Int, (x_upper - x0[1]) / spacing),
             ceil(Int, (y_upper - x0[2]) / spacing),
             0]

    addBackgroundGrid!(project, x0, [spacing, spacing, 0.0], steps)
    return (; x0, dx = [spacing, spacing, 0.0], steps)
end

function add_fan_slenderness_matched_curvature_refinement_regions!(project, background_spacing::Real)
    local_spacing = 0.4 * Float64(background_spacing)
    local_width = 0.075

    refinement_regions = (
        newRefinementCenter("fan_lower_wall_corner", "smooth",
                            [0.07, -0.24, 0.0], local_spacing, local_width),
        newRefinementCenter("fan_source_lower_inner_corner", "smooth",
                            [0.075, -0.22, 0.0], local_spacing, local_width),
        newRefinementCenter("fan_back_lower_inner_corner", "smooth",
                            [-0.075, -0.22, 0.0], local_spacing, local_width),
        newRefinementCenter("fan_lower_arm_junction", "smooth",
                            [0.22, -0.055, 0.0], local_spacing, local_width),
        newRefinementCenter("fan_upper_arm_junction", "smooth",
                            [0.22, 0.055, 0.0], local_spacing, local_width),
        newRefinementCenter("fan_upper_wall_corner", "smooth",
                            [0.07, 0.22, 0.0], local_spacing, local_width),
        newRefinementCenter("fan_north_lower_inner_corner", "smooth",
                            [0.075, 0.22, 0.0], local_spacing, local_width),
        newRefinementCenter("fan_back_upper_inner_corner", "smooth",
                            [-0.075, 0.22, 0.0], local_spacing, local_width),
        newRefinementCenter("fan_east_tip", "smooth",
                            [0.66, 0.063, 0.0], local_spacing, local_width),
    )

    for region in refinement_regions
        addRefinementRegion!(project, region)
    end

    return refinement_regions
end

function write_fan_slenderness_matched_control(output_dir::AbstractString;
                                               name::AbstractString = "fan_slenderness_matched",
                                               background_spacing::Real = 0.03,
                                               mesh_polydeg::Integer = 1,
                                               mesh_file_format::AbstractString = "ABAQUS",
                                               smoother_iterations::Integer = 25,
                                               background_padding_factor::Real = 1.25)
    spec = fan_slenderness_matched_geometry_spec(; background_spacing)
    mkpath(output_dir)

    project = newProject(name, output_dir)
    for curve in spec.curves
        addCurveToOuterBoundary!(project, curve)
    end

    setPolynomialOrder!(project, mesh_polydeg)
    setMeshFileFormat!(project, mesh_file_format)
    setPlotFileFormat!(project, "sem")
    add_fan_slenderness_matched_background_grid!(project, spec.background_spacing;
                                                 background_padding_factor)
    add_fan_slenderness_matched_curvature_refinement_regions!(project, spec.background_spacing)
    addSpringSmoother!(project, "ON", "LinearAndCrossbarSpring", smoother_iterations)
    saveProject(project)

    control_file = joinpath(output_dir, "$name.control")
    repair_fan_slenderness_matched_control_file!(control_file)
    return control_file, spec.boundary_symbols
end

function build_fan_slenderness_matched_hohqmesh(output_dir::AbstractString;
                                                name::AbstractString = "fan_slenderness_matched",
                                                background_spacing::Real = 0.03,
                                                mesh_polydeg::Integer = 1,
                                                mesh_file_format::AbstractString = "ABAQUS",
                                                smoother_iterations::Integer = 25,
                                                background_padding_factor::Real = 1.25,
                                                subdivision_maximum::Integer = 8,
                                                verbose::Bool = true)
    runtime_name = fan_slenderness_runtime_name(name)
    control_file, boundary_symbols = write_fan_slenderness_matched_control(output_dir;
        name = runtime_name,
        background_spacing = background_spacing,
        mesh_polydeg = mesh_polydeg,
        mesh_file_format = mesh_file_format,
        smoother_iterations = smoother_iterations,
        background_padding_factor = background_padding_factor,
    )

    generate_mesh(control_file;
                  output_directory = output_dir,
                  verbose = verbose,
                  subdivision_maximum = subdivision_maximum)

    runtime_mesh_file = joinpath(output_dir, runtime_name * fan_slenderness_mesh_extension(mesh_file_format))
    mesh_file = resolve_fan_slenderness_mesh_file(
        output_dir,
        runtime_mesh_file,
        mesh_file_format,
    )
    expected_mesh_file = joinpath(output_dir, name * fan_slenderness_mesh_extension(mesh_file_format))
    if mesh_file != expected_mesh_file && isfile(mesh_file)
        mv(mesh_file, expected_mesh_file; force = true)
        mesh_file = expected_mesh_file
    end
    if !isfile(mesh_file)
        stats_file = joinpath(output_dir, "$runtime_name.txt")
        plot_file = joinpath(output_dir, "$runtime_name.tec")
        output_files = isdir(output_dir) ? sort(readdir(output_dir)) : String[]
        stats_excerpt = isfile(stats_file) ? read(stats_file, String) : "(no stats file written)"
        error("HOHQMesh did not write expected mesh file: $mesh_file\ncontrol file: $control_file\nplot file: $plot_file\nstats file: $stats_file\nfiles in output directory: $(join(output_files, ", "))\nstats contents:\n$stats_excerpt")
    end
    return mesh_file, boundary_symbols
end

function parse_fan_slenderness_mesh_args(args)
    config = Dict{Symbol, Any}(
        :output_dir => joinpath(@__DIR__, "out", "fan_slenderness_matched_hohqmesh"),
        :name => "fan_slenderness_matched",
        :background_spacing => 0.03,
        :mesh_polydeg => 1,
        :mesh_file_format => "ABAQUS",
        :smoother_iterations => 25,
        :background_padding_factor => 1.25,
        :subdivision_maximum => 8,
        :verbose => true,
        :control_only => false,
    )

    i = 1
    while i <= length(args)
        arg = args[i]
        if arg == "--output-dir"
            i += 1
            config[:output_dir] = args[i]
        elseif arg == "--name"
            i += 1
            config[:name] = args[i]
        elseif arg == "--background"
            i += 1
            config[:background_spacing] = parse(Float64, args[i])
        elseif arg == "--polydeg"
            i += 1
            config[:mesh_polydeg] = parse(Int, args[i])
        elseif arg == "--mesh-format"
            i += 1
            config[:mesh_file_format] = args[i]
        elseif arg == "--smoother-iterations"
            i += 1
            config[:smoother_iterations] = parse(Int, args[i])
        elseif arg == "--background-padding-factor"
            i += 1
            config[:background_padding_factor] = parse(Float64, args[i])
        elseif arg == "--subdivision-maximum"
            i += 1
            config[:subdivision_maximum] = parse(Int, args[i])
        elseif arg == "--quiet"
            config[:verbose] = false
        elseif arg == "--control-only"
            config[:control_only] = true
        else
            error("Unknown argument: $arg")
        end
        i += 1
    end

    return config
end

if abspath(PROGRAM_FILE) == @__FILE__
    config = parse_fan_slenderness_mesh_args(ARGS)
    if config[:control_only]
        control_file, boundary_symbols = write_fan_slenderness_matched_control(config[:output_dir];
            name = config[:name],
            background_spacing = config[:background_spacing],
            mesh_polydeg = config[:mesh_polydeg],
            mesh_file_format = config[:mesh_file_format],
            smoother_iterations = config[:smoother_iterations],
            background_padding_factor = config[:background_padding_factor],
        )
        config[:verbose] && @info "Wrote control file" control_file boundary_symbols
    else
        mesh_file, boundary_symbols = build_fan_slenderness_matched_hohqmesh(config[:output_dir];
            name = config[:name],
            background_spacing = config[:background_spacing],
            mesh_polydeg = config[:mesh_polydeg],
            mesh_file_format = config[:mesh_file_format],
            smoother_iterations = config[:smoother_iterations],
            background_padding_factor = config[:background_padding_factor],
            subdivision_maximum = config[:subdivision_maximum],
            verbose = config[:verbose],
        )
        config[:verbose] && @info "Built HOHQMesh mesh" mesh_file boundary_symbols
    end
end
