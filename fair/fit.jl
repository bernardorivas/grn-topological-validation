# Fit only the observed series, network specification and shared proposals.
using JSON3, LinearAlgebra, SHA
const SRC = joinpath(@__DIR__, "../julia/src")
include(joinpath(SRC, "RegulatoryWENDyBridge.jl"))
using .RegulatoryWENDyBridge
include(joinpath(SRC, "JointWENDy.jl"))
using .JointWENDy
include(joinpath(SRC, "FastLS.jl"))
BLAS.set_num_threads(1)

digest(file) = bytes2hex(sha256(read(file)))
clean(x::AbstractDict) = Dict(k => clean(v) for (k,v) in x)
clean(x::AbstractArray) = map(clean, x)
clean(x::AbstractFloat) = isfinite(x) ? x : nothing
clean(x) = x

function inputs(path)
    m = load_manifest(path)
    for (name, expected) in pairs(m.sha256)
        digest(joinpath(path, String(name))) == expected || error("Input checksum mismatch")
    end
    any(k -> haskey(m, k), (:truth_coordinates, :initial_conditions, :noise_seed, :epsilon)) &&
        error("Generator metadata in input")
    spec = regulatory_spec(m)
    times = trajectory_times(path, m)
    obs = [read_trajectory(path, file, length(spec.node_names)) for file in m.trajectory_files]
    starts = [Float64.(start) for start in m.starts]
    length(starts) == 8 || error("Expected eight common starts")
    spec, times, obs, starts
end

function cheaper(records)
    best, lower = select_best(records)
    isnothing(best) && return nothing
    !records[best]["converged"] && return best
    lower || return nothing
    rejected = filter(i -> records[i]["finite"] && !records[i]["converged"], eachindex(records))
    argmin(i -> records[i]["objective"], rejected)
end

function fit_weak(spec, times, obs, starts)
    problem = build_problem(spec, "hill", "lognormal", times, obs)
    Q = problem.model.quotient
    rows = Dict{String,Any}[]
    for (i, start) in enumerate(starts)
        row = JointWENDy.fit_start(problem, q_to_u(Q, start); solver=:weak_nll, max_outer=30, iterations=500)
        row["start"] = i - 1
        push!(rows, row)
    end
    index = cheaper(rows)
    if !isnothing(index)
        previous = rows[index]
        result = weak_nll(problem, previous["u"]; iterations=500)
        value = objective(problem, result.u)
        push!(rows, Dict("u"=>result.u, "objective"=>value, "converged"=>result.converged,
            "finite"=>isfinite(value), "iterations"=>result.iterations, "seconds"=>result.seconds,
            "start"=>index-1, "continuation"=>true, "message"=>result.message,
            "newton_decrement"=>result.decrement))
    end
    for row in rows
        row["q"] = row["finite"] ? u_to_q(Q, row["u"]) : nothing
    end
    rows
end

function fit_ls(spec, times, obs, starts)
    problem = FastLS.LSProblem(spec, "hill", times, obs)
    tight = FastLS.LSProblem(spec, "hill", times, obs;
        options=FastLS.IntegratorOptions(rtol=1e-10, atol=1e-12))
    works = FastLS.workspaces(tight)
    Q = problem.model.weak.quotient
    points = map(starts) do q
        u = q_to_u(Q, q)
        (u, FastLS.initial_log_states(problem, u))
    end
    # Preserve the two established damping policies. Never add a WENDy endpoint.
    if length(spec.node_names) == 6
        rows = FastLS.fit_race(problem, points)
    else
        rows = [FastLS.fit_start_passes(problem, u, z) for (u,z) in points]
    end
    function check!(row, i)
        row["start"] = i - 1
        row["q"] = u_to_q(Q, row["u"])
        row["reported_objective"] = row["objective"]
        if row["finite"]
            value = .5 * FastLS.evaluate!(works, tight, row["u"], row["Z"]; sens=false)
            row["finite"] = isfinite(value)
            row["objective"] = value
            row["score_disagreement"] = !isfinite(value) ||
                abs(value - row["reported_objective"]) > 1e-6 * max(1., abs(value))
            row["converged"] &= !row["score_disagreement"]
        end
        row
    end
    for (i, row) in enumerate(rows)
        check!(row, i)
    end
    index = cheaper(rows)
    if !isnothing(index)
        old = rows[index]
        next = FastLS.fit_start_passes(tight, old["u"], old["Z"];
            dampings=(:identity, :running_max_accelerated), works=works)
        next["continuation"] = true
        push!(rows, check!(next, index))
    end
    for row in rows
        row["log_initial_conditions"] = collect(eachcol(pop!(row, "Z")))
    end
    rows
end

function fit_bundle(path, method)
    output = joinpath(path, method * ".json")
    input = joinpath(path, "input")
    sha = digest(joinpath(input, "manifest.json"))
    if isfile(output)
        JSON3.read(read(output, String)).sha256 == sha || error("Stale output")
        return
    end
    args = inputs(input)
    started = time()
    rows = method == "LS" ? fit_ls(args...) : fit_weak(args...)
    index, lower = select_best(rows)
    record = Dict("sha256"=>sha, "method"=>method, "seconds"=>time()-started,
        "attempts"=>rows, "lower_unconverged"=>lower, "julia"=>string(VERSION),
        "selected"=>isnothing(index) ? nothing : index - 1)
    open(output * ".part", "w") do io
        JSON3.write(io, clean(record))
    end
    mv(output * ".part", output)
    println(basename(path), " ", method, " ", round(record["seconds"]; digits=1), " s")
    flush(stdout)
end

for path in ARGS, method in ("WENDy", "LS")
    fit_bundle(path, method)
end
