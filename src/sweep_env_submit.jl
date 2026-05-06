# ------------------------------------------------------------------------------------------
# Sweep utilities: env parsing, indexing, SLURM submission
# ------------------------------------------------------------------------------------------

flush_logs() = (flush(stdout); flush(stderr))

function parse_env(T, key, default)
    raw = get(ENV, key, nothing)
    return isnothing(raw) ? default : parse(T, raw)
end

function parse_env_float_list(key, default)
    raw = get(ENV, key, nothing)
    isnothing(raw) && return default

    parts = split(raw, ",")
    return [parse(Float64, strip(part)) for part in parts if !isempty(strip(part))]
end

function select_case_positions(task_id, cases_per_job, total_cases)
    start_index = (task_id - 1) * cases_per_job + 1
    end_index = min(task_id * cases_per_job, total_cases)
    return start_index:end_index
end

function select_gamma_ee_chunk_positions(task_id, gamma_mr_vals, gamma_ee_vals, jobs_per_gamma_ee;
                                         order::Symbol = :ascending)
    n_mr = length(gamma_mr_vals)
    n_ee = length(gamma_ee_vals)
    1 <= task_id <= n_ee * jobs_per_gamma_ee ||
        error("task_id $(task_id) out of range 1:$(n_ee * jobs_per_gamma_ee)")

    gamma_ee_index = (task_id - 1) ÷ jobs_per_gamma_ee + 1
    chunk_index = (task_id - 1) % jobs_per_gamma_ee + 1
    effective_chunk_index = order == :descending ? jobs_per_gamma_ee - chunk_index + 1 : chunk_index

    chunk_base = n_mr ÷ jobs_per_gamma_ee
    remainder = n_mr % jobs_per_gamma_ee
    chunk_size = chunk_base + (effective_chunk_index <= remainder ? 1 : 0)
    start_local = (effective_chunk_index - 1) * chunk_base + min(effective_chunk_index - 1, remainder) + 1
    end_local = start_local + chunk_size - 1
    start_global = (gamma_ee_index - 1) * n_mr + start_local
    end_global = (gamma_ee_index - 1) * n_mr + end_local

    positions = order == :descending ? (end_global:-1:start_global) : (start_global:end_global)
    return positions, gamma_ee_index, chunk_index
end

# Fast-direction chunks within each slow slice (column-major; matches gamma_grid_lookup).
function select_slice_chunk_case_positions(task_id::Integer, n_fast::Integer, jobs_per_slice::Integer)
    slice_index = (task_id - 1) ÷ jobs_per_slice + 1
    chunk_index = (task_id - 1) % jobs_per_slice + 1
    chunk_base = n_fast ÷ jobs_per_slice
    remainder = n_fast % jobs_per_slice
    chunk_size = chunk_base + (chunk_index <= remainder ? 1 : 0)
    start_local = (chunk_index - 1) * chunk_base + min(chunk_index - 1, remainder) + 1
    end_local = start_local + chunk_size - 1
    row_off = (slice_index - 1) * n_fast
    return (row_off + start_local):(row_off + end_local)
end

function submit_sweep!(; script, n_jobs, project_dir, env, sbatch)
    export_pairs = String["ALL"]
    for (k, v) in env
        push!(export_pairs, "$(k)=$(v)")
    end

    args = String[
        "sbatch",
        "--array=1-$(n_jobs)",
        "--job-name=$(sbatch[:job_name])",
        "--time=$(sbatch[:time])",
        "--cpus-per-task=$(sbatch[:cpus_per_task])",
        "--account=$(sbatch[:account])",
        "--partition=$(sbatch[:partition])",
        "--qos=$(sbatch[:qos])",
        "--output=$(sbatch[:output])",
        "--error=$(sbatch[:error])",
        "--export=$(join(export_pairs, ","))",
        "--chdir=$(sbatch[:chdir])",
    ]
    if haskey(sbatch, :mem)
        push!(args, "--mem=$(sbatch[:mem])")
    elseif haskey(sbatch, :mem_per_cpu)
        push!(args, "--mem-per-cpu=$(sbatch[:mem_per_cpu])")
    end
    push!(args, "--wrap=julia --project=$(project_dir) --threads=$(sbatch[:cpus_per_task]) $(script)")
    run(Cmd(args))
end
