# ------------------------------------------------------------------------------------------
# HDF5: contact currents, branching ratios, transport summaries
# ------------------------------------------------------------------------------------------

function collect_contact_currents(sol, semi, contact_names)
    final_du = similar(sol.u[end])
    sol.prob.f(final_du, sol.u[end], sol.prob.p, sol.t[end])

    currents = Dict{Symbol, Float64}()
    for name in contact_names
        currents[name] = Trixi.analyze(ContactCurrent(name), final_du, sol.u[end], sol.t[end], semi)
    end
    return currents
end

function compute_branching_ratios(contact_currents, branch_ratio_contact_names)
    drain_currents = [max(contact_currents[name], 0.0) for name in branch_ratio_contact_names]
    normalization = sum(drain_currents)
    normalization_mode = "positive_outward_current"

    if normalization <= sqrt(eps(Float64))
        drain_currents = [abs(contact_currents[name]) for name in branch_ratio_contact_names]
        normalization = sum(drain_currents)
        normalization_mode = "absolute_current"
    end

    ratios = Dict{Symbol, Float64}()
    for (name, current) in zip(branch_ratio_contact_names, drain_currents)
        ratios[name] = normalization > 0 ? current / normalization : NaN
    end

    return ratios, normalization_mode
end

function write_branching_datasets!(file, contact_currents, branching_ratios;
                                   contact_names, branch_ratio_contact_names)
    haskey(file, "contact_currents") && delete_object(file, "contact_currents")
    haskey(file, "drain_branching_ratios") && delete_object(file, "drain_branching_ratios")
    file["contact_currents"] = [contact_currents[name] for name in contact_names]
    file["drain_branching_ratios"] = [branching_ratios[name] for name in branch_ratio_contact_names]
    return nothing
end

function write_branching_attrs!(attrs, metadata_attrs, contact_currents, branching_ratios;
                                contact_names, branch_ratio_contact_names,
                                branch_ratio_labels, normalization_mode)
    attrs["contact_current_names"] = join(string.(contact_names), ",")
    attrs["drain_branch_names"] = join(branch_ratio_labels, ",")
    attrs["drain_branching_ratio_normalization"] = normalization_mode
    for (key, value) in metadata_attrs
        attrs[key] = value
    end
    return nothing
end

function append_branching_data!(filename, contact_currents, branching_ratios, normalization_mode;
                                contact_names, branch_ratio_contact_names,
                                branch_ratio_labels, metadata_attrs)
    h5open(filename, "r+") do file
        write_branching_datasets!(
            file,
            contact_currents,
            branching_ratios;
            contact_names,
            branch_ratio_contact_names,
        )
        write_branching_attrs!(
            HDF5.attributes(file),
            metadata_attrs,
            contact_currents,
            branching_ratios;
            contact_names,
            branch_ratio_contact_names,
            branch_ratio_labels,
            normalization_mode,
        )
    end
    return nothing
end

function write_transport_summary!(filename, contact_currents, branching_ratios, normalization_mode;
                                  contact_names, branch_ratio_contact_names,
                                  branch_ratio_labels, metadata_attrs)
    h5open(filename, "w") do file
        write_branching_datasets!(
            file,
            contact_currents,
            branching_ratios;
            contact_names,
            branch_ratio_contact_names,
        )
        attrs = HDF5.attributes(file)
        attrs["grid_type"] = "transport_summary"
        write_branching_attrs!(
            attrs,
            metadata_attrs,
            contact_currents,
            branching_ratios;
            contact_names,
            branch_ratio_contact_names,
            branch_ratio_labels,
            normalization_mode,
        )
    end
    return nothing
end
