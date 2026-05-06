# ------------------------------------------------------------------------------------------
# Sweep logging
# ------------------------------------------------------------------------------------------
# Workers can be noisy; default is quiet unless EK_SWEEP_VERBOSE is truthy.

"""Return whether sweep scripts and contact callbacks emit verbose progress logs."""
function sweep_log_verbose()
    return parse(Bool, get(ENV, "EK_SWEEP_VERBOSE", "false"))
end
