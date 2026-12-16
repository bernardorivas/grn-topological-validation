#!/usr/bin/env julia

# Output-error least squares (log residuals, estimated initial conditions) of one or more
# joint bundles (`pinn-dsgrn.wendy-bundle.v2` or `.v3`) with `src/FastLS.jl`.
#
#   julia --project=julia --threads=8 julia/run_fast_ls.jl BUNDLE [BUNDLE ...]
#       [--mode=fit|simulate] [--output=FILE] [--result-name=fast-ls-result.json]
#       [--observed=A,B,...] [--unobserved=A,B,...] [--starts=K] [--noise-model=lognormal|normal]
#       [--rtol=1e-7] [--atol=1e-9] [--max-iterations=500] [--time-limit=3600]
#       [--decrement-tol=1e-4] [--step-limit=2] [--z-bound=15] [--damping=both|more|identity]
#       [--select=converged|lowest] [--starts-from=RESULT] [--start-indices=I,J,...] [--truth-start]
#       [--blas-threads=1] [--no-truth] [--policy=full|race] [--passes=A,B] [--screen-iterations=100]
#       [--race-keep=4] [--polish-iterations=300] [--identifiable-tol=0.05] [--extra-starts=FILE]
#
# `fit` fits every start of the bundle (or the first K); `simulate` integrates every
# trajectory at the bundle's truth from its recorded initial conditions and writes the log
# states (a parity check against other integrators).  `--select=lowest` keeps the start with
# the lowest objective whether or not it converged. The default keeps
# converged starts first.  `--starts-from=RESULT` (a FastLS result of the same bundle, a file
# name inside the bundle or an absolute path) starts every fit at the end point, parameters
# and initial conditions, of the corresponding start of that result; with
# `--max-iterations=0` it only re-evaluates and re-selects those end points.  `--start-indices`
# (0-based) fits only the listed starts, which keep their indices.  `--truth-start` fits once,
# from the truth parameters and initial conditions of the bundle (an oracle reference, not an
# estimator; start index -1).
#
# `--passes` names the damping passes of every start (`identity`, `running_max`,
# `running_max_component`, `running_max_accelerated`; it overrides `--damping`).  `--policy=race`
# runs every (start, pass) for `--screen-iterations`, continues the `--race-keep` lowest, and
# polishes the lowest (`FastLS.fit_race`); the default, `full`, runs every pass to the end.
# `--extra-starts=FILE` (JSON, `{"starts": [q, ...]}`) appends starts to those of the bundle.  A
# start that fails numerically is recorded (`converged = false`, `message`, `error`) and leaves
# the other starts and the exit code alone.

using JSON3
using LinearAlgebra
using SHA
using Statistics: quantile

include(joinpath(@__DIR__, "src", "RegulatoryWENDyBridge.jl"))
using .RegulatoryWENDyBridge
include(joinpath(@__DIR__, "src", "JointWENDy.jl"))
using .JointWENDy
include(joinpath(@__DIR__, "src", "FastLS.jl"))
using .FastLS

const ENGINE = "pinn-dsgrn output-error least squares (julia/src/FastLS.jl)"
const SIMULATION_SCHEMA = "pinn-dsgrn.fast-ls-simulation.v1"

function usage()
    println(stderr, "usage: julia --project=julia [--threads=N] julia/run_fast_ls.jl BUNDLE [BUNDLE ...] " *
        "[--mode=fit|simulate] [--output=FILE] [--result-name=NAME] [--observed=A,B] [--unobserved=A,B] [--starts=K] " *
        "[--noise-model=lognormal|normal] [--rtol=1e-7] [--atol=1e-9] [--max-iterations=500] [--time-limit=3600] " *
        "[--decrement-tol=1e-4] [--step-limit=2] [--z-bound=15] [--damping=both|more|identity] " *
        "[--select=converged|lowest] [--starts-from=RESULT] [--start-indices=I,J] [--truth-start] [--blas-threads=1] [--no-truth] " *
        "[--policy=full|race] [--passes=A,B] [--screen-iterations=100] [--race-keep=4] [--polish-iterations=300] " *
        "[--identifiable-tol=0.05] [--extra-starts=FILE]")
end

function parse_cli(arguments)
    isempty(arguments) && (usage(); exit(2))
    bundles = [abspath(argument) for argument in arguments if !startswith(argument, "--")]
    isempty(bundles) && (usage(); exit(2))
    options = Dict{String,String}(
        "mode" => "fit", "output" => "", "result-name" => "", "observed" => "", "unobserved" => "",
        "starts" => "", "noise-model" => "", "rtol" => "1e-7", "atol" => "1e-9", "max-iterations" => "500",
        "time-limit" => "3600", "decrement-tol" => "1e-4", "step-limit" => "2", "z-bound" => "15",
        "blas-threads" => "1", "damping" => "both", "select" => "converged", "starts-from" => "",
        "start-indices" => "", "policy" => "full", "passes" => "", "screen-iterations" => "100", "race-keep" => "4",
        "polish-iterations" => "300", "identifiable-tol" => "0.05", "extra-starts" => "",
    )
    flags = Set{String}()
    for argument in arguments
        startswith(argument, "--") || continue
        if argument in ("--no-truth", "--truth-start")
            push!(flags, argument[3:end])
            continue
        end
        pieces = split(argument[3:end], "="; limit=2)
        length(pieces) == 2 || error("options must use --name=value syntax")
        haskey(options, pieces[1]) || error("unknown option --$(pieces[1])")
        options[pieces[1]] = pieces[2]
    end
    options["mode"] in ("fit", "simulate") || error("--mode must be fit or simulate")
    options["damping"] in ("both", "more", "identity") || error("--damping must be both, more, or identity")
    options["policy"] in ("full", "race") || error("--policy must be full or race")
    options["select"] in ("converged", "lowest") || error("--select must be converged or lowest")
    isempty(options["observed"]) || isempty(options["unobserved"]) || error("give --observed or --unobserved, not both")
    isempty(options["output"]) || length(bundles) == 1 || error("--output applies to a single bundle")
    "truth-start" in flags && "no-truth" in flags && error("--truth-start needs the truth")
    "truth-start" in flags && !isempty(options["starts-from"]) && error("give --truth-start or --starts-from, not both")
    if isempty(options["result-name"])
        options["result-name"] = options["mode"] == "fit" ? "fast-ls-result.json" : "fast-ls-simulation.json"
    end
    bundles, options, flags
end

file_sha256(path::AbstractString) = bytes2hex(sha256(read(path)))

sanitize(value::AbstractFloat) = isfinite(value) ? value : nothing
sanitize(value::AbstractDict) = Dict{String,Any}(String(key) => sanitize(item) for (key, item) in value)
sanitize(value::AbstractMatrix) = [sanitize(collect(row)) for row in eachrow(value)]
sanitize(value::AbstractVector) = [sanitize(item) for item in value]
sanitize(value::Tuple) = [sanitize(item) for item in value]
sanitize(value) = value

function validate_bundle(bundle, manifest, times)
    String(manifest.schema) in JOINT_BUNDLE_SCHEMAS ||
        error("run_fast_ls.jl needs a $(join(JOINT_BUNDLE_SCHEMAS, " or ")) bundle")
    for (filename, digest) in pairs(manifest.sha256)
        path = joinpath(bundle, String(filename))
        isfile(path) || error("bundle file is missing: $filename")
        file_sha256(path) == String(digest) || error("SHA-256 mismatch for $filename")
    end
    for t in times
        length(t) >= 2 || error("each trajectory needs at least two observation times")
        all(>(0), diff(t)) || error("observation times must be strictly increasing")
    end
    nothing
end

function observed_indices(names::Vector{String}, options, manifest)
    pick(list) = begin
        wanted = [strip(item) for item in split(list, ",") if !isempty(strip(item))]
        for item in wanted
            item in names || error("unknown species $item (species: $(join(names, ", ")))")
        end
        wanted
    end
    if !isempty(options["observed"])
        wanted = pick(options["observed"])
        return [i for (i, name) in enumerate(names) if name in wanted]
    elseif !isempty(options["unobserved"])
        hidden = pick(options["unobserved"])
        return [i for (i, name) in enumerate(names) if !(name in hidden)]
    elseif haskey(manifest, :observed_species) && !isnothing(manifest.observed_species)
        wanted = String.(manifest.observed_species)
        return [i for (i, name) in enumerate(names) if name in wanted]
    end
    collect(1:length(names))
end

function load(bundle, options)
    manifest = load_manifest(bundle)
    times = trajectory_times(bundle, manifest)
    validate_bundle(bundle, manifest, times)
    spec = regulatory_spec(manifest)
    names = spec.node_names
    files = String.(manifest.trajectory_files)
    trajectories = [read_trajectory(bundle, file, length(names)) for file in files]
    for (index, values) in enumerate(trajectories)
        size(values, 1) == length(times[index]) || error("trajectory $(files[index]) does not match its times")
    end
    noise_model = isempty(options["noise-model"]) ? String(manifest.noise_model) : options["noise-model"]
    observed = observed_indices(names, options, manifest)
    integrator = FastLS.IntegratorOptions(rtol=parse(Float64, options["rtol"]), atol=parse(Float64, options["atol"]))
    problem = LSProblem(spec, String(manifest.fit_family), times, trajectories; observed=observed,
        noise_model=noise_model, z_bound=parse(Float64, options["z-bound"]), options=integrator)
    manifest, spec, problem
end

matrix_columns(Z) = [Float64.(Z[:, r]) for r in 1:size(Z, 2)]

function truth_point(manifest, problem)
    haskey(manifest, :truth_coordinates) && !isnothing(manifest.truth_coordinates) || return nothing
    haskey(manifest, :initial_conditions) && !isnothing(manifest.initial_conditions) || return nothing
    Q = problem.model.weak.quotient
    u = q_to_u(Q, Float64.(manifest.truth_coordinates))
    X0 = [Float64.(row) for row in manifest.initial_conditions]
    length(X0) == trajectory_count(problem) || return nothing
    Z = reduce(hcat, [log.(x) for x in X0])
    u, Z
end

function simulate_bundle(bundle, options)
    started = time()
    manifest, spec, problem = load(bundle, options)
    point = truth_point(manifest, problem)
    isnothing(point) && error("simulate mode needs truth_coordinates and initial_conditions in the manifest")
    u, Z = point
    states, works = FastLS.simulate(problem, u, Z)
    Dict{String,Any}(
        "schema" => SIMULATION_SCHEMA,
        "engine" => ENGINE,
        "case" => String(manifest.case),
        "state_names" => spec.node_names,
        "rtol" => problem.options.rtol,
        "atol" => problem.options.atol,
        "log_states" => [sanitize(S) for S in states],
        "steps" => [w.steps for w in works],
        "rejected" => [w.rejected for w in works],
        "ok" => [w.ok for w in works],
        "seconds" => time() - started,
    )
end

"""5% and 95%, 1% and 99% quantiles of every fitted state over all observation times."""
function state_ranges(problem, u, Z)
    states, _ = FastLS.simulate(problem, u, Z)
    names = problem.model.weak.spec.node_names
    Dict{String,Any}(name => begin
            values = exp.(reduce(vcat, [S[:, i] for S in states]))
            all(isfinite, values) ? quantile(values, [0.01, 0.05, 0.95, 0.99]) : nothing
        end for (i, name) in enumerate(names))
end

function start_record(problem, record, start)
    Q = problem.model.weak.quotient
    out = Dict{String,Any}(key => value for (key, value) in record if key != "Z")
    out["initial_coordinates"] = Float64.(start)
    out["coordinates"] = u_to_q(Q, record["u"])
    out["log_initial_conditions"] = matrix_columns(record["Z"])
    out
end

function fit_bundle(bundle, options, flags)
    started = time()
    manifest, spec, problem = load(bundle, options)
    Q = problem.model.weak.quotient
    P = problem.model.P
    E = length(spec.sources)
    names = spec.node_names
    starts = [Float64.(start) for start in manifest.starts]
    if !isempty(options["extra-starts"])
        append!(starts, [Float64.(start) for start in JSON3.read(read(options["extra-starts"], String)).starts])
    end
    all(length(start) == 3E for start in starts) || error("every start must have $(3E) coordinates")
    previous = nothing
    if !isempty(options["starts-from"])
        path = isabspath(options["starts-from"]) ? options["starts-from"] : joinpath(bundle, options["starts-from"])
        previous = JSON3.read(read(path, String))
        String(previous.schema) == FastLS.RESULT_SCHEMA || error("--starts-from needs a $(FastLS.RESULT_SCHEMA) result")
        String(previous.bundle_manifest_sha256) == file_sha256(joinpath(bundle, "manifest.json")) ||
            error("--starts-from result belongs to another bundle")
        starts = [Float64.(item.coordinates) for item in previous.starts]
    end
    labels = isnothing(previous) ? collect(0:(length(starts) - 1)) : [Int(item.start_index) for item in previous.starts]
    oracle = "truth-start" in flags ? truth_point(manifest, problem) : nothing
    if "truth-start" in flags
        isnothing(oracle) && error("--truth-start needs truth_coordinates and initial_conditions in the manifest")
        starts = [Float64.(manifest.truth_coordinates)]
        labels = [-1]
    end
    indices = collect(1:length(starts))
    if !isempty(options["starts"])
        indices = indices[1:min(parse(Int, options["starts"]), length(indices))]
    end
    if !isempty(options["start-indices"])
        wanted = [parse(Int, strip(item)) for item in split(options["start-indices"], ",") if !isempty(strip(item))]
        all(in(labels), wanted) || error("--start-indices must be among $(labels)")
        indices = [k for k in indices if labels[k] in wanted]
    end
    lm = FastLS.LMOptions(max_iterations=parse(Int, options["max-iterations"]),
        time_limit=parse(Float64, options["time-limit"]), decrement_tol=parse(Float64, options["decrement-tol"]),
        step_limit=parse(Float64, options["step-limit"]), identifiable_tol=parse(Float64, options["identifiable-tol"]))
    dampings = isempty(options["passes"]) ?
        Dict("both" => (:running_max, :identity), "more" => (:running_max,), "identity" => (:identity,))[options["damping"]] :
        Tuple(Symbol(strip(item)) for item in split(options["passes"], ","))
    all(haskey(FastLS.PASSES, pass) for pass in dampings) || error("--passes must be among $(join(keys(FastLS.PASSES), ", "))")
    sigma, sigma_diagnostics, sigma_available = noise_estimate(problem)
    parameter_names = String.(manifest.parameter_names)
    edge_names = [replace(name, r"^log_L\[(.*)\]$" => s"\1") for name in parameter_names[1:E]]
    hidden = hidden_scale_directions(problem)
    result = Dict{String,Any}(
        "schema" => FastLS.RESULT_SCHEMA,
        "engine" => ENGINE,
        "case" => String(manifest.case),
        "bundle_schema" => String(manifest.schema),
        "fit_family" => String(manifest.fit_family),
        "noise_model" => problem.lognormal ? "lognormal" : "normal",
        "state_names" => names,
        "observed_species" => names[problem.observed],
        "unobserved_species" => names[.!problem.mask],
        "parameter_names" => parameter_names,
        "quotient_parameter_names" => quotient_names(Q, spec, edge_names),
        "parameter_count_u" => P,
        "lift_jacobian" => lift_jacobian(Q),
        "hidden_scale_directions_u" => hidden,
        "trajectory_count" => trajectory_count(problem),
        "observation_count" => problem.observation_count,
        "initial_condition_parameters" => trajectory_count(problem) * problem.model.n,
        "dof" => dof(problem),
        "estimated_sigma" => Dict{String,Any}(names[i] => sigma[k] for (k, i) in enumerate(problem.observed)),
        "estimated_sigma_observed" => sigma,
        "sigma_available" => sigma_available,
        "sigma_diagnostics" => sigma_diagnostics,
        "settings" => Dict{String,Any}(
            "rtol" => problem.options.rtol, "atol" => problem.options.atol,
            "max_iterations" => lm.max_iterations, "time_limit_per_start" => lm.time_limit,
            "decrement_tol" => lm.decrement_tol, "relative_tol" => lm.relative_tol, "step_limit" => lm.step_limit,
            "damping" => String.(collect(dampings)),
            "damping_update" => String(lm.update),
            "pass_policy" => options["policy"] == "race" ?
                "race: every (start, pass) for $(options["screen-iterations"]) iterations, the $(options["race-keep"]) lowest continued, the lowest polished" :
                "every start fitted once per damping from the same point; the pass kept is converged before unconverged, then lowest objective",
            "bounds_lower" => problem.lower, "bounds_upper" => problem.upper,
            "z_bounds" => [problem.z_lower, problem.z_upper],
            "threads" => Threads.nthreads(), "blas_threads" => LinearAlgebra.BLAS.get_num_threads(),
            "integrator" => "SDIRK4 (Hairer-Wanner, L-stable, stiffly accurate), log state, staggered direct sensitivities",
            "initial_condition_policy" => "observed: first observation; unobserved: quasi-steady state at the start parameters",
            "convergence" => "identifiable decrement <= identifiable_tol * s^2, and: every species observed, Gauss-Newton decrement g' H^+ g <= decrement_tol * s^2 (or <= relative_tol * objective); some species unobserved, that or no gain left along flat directions or objective stagnant",
            "identifiable_tol" => lm.identifiable_tol, "flat_tol" => lm.flat_tol,
            "stagnation_tol" => lm.stagnation_tol, "stagnation_steps" => lm.stagnation_steps,
            "window_tol" => lm.window_tol, "window_steps" => lm.window_steps,
        ),
        "start_policy" => haskey(manifest, :start_policy) ? String(manifest.start_policy) : "",
        "extra_starts" => isempty(options["extra-starts"]) ? 0 : length(starts) - length(manifest.starts),
        "starts_from" => isnothing(previous) ? nothing : options["starts-from"],
        "truth_start" => "truth-start" in flags,
        "julia_version" => string(VERSION),
        "julia_manifest_sha256" => file_sha256(joinpath(@__DIR__, "Manifest.toml")),
        "bundle_manifest_sha256" => file_sha256(joinpath(bundle, "manifest.json")),
    )
    works = workspaces(problem)
    truth = "no-truth" in flags ? nothing : truth_point(manifest, problem)
    if !isnothing(truth)
        u_truth, Z_truth = truth
        # a failure at the truth must not cost the fits
        result["truth"] = try
            record = estimate_record(problem, u_truth, Z_truth, sigma, sigma_available; works=works)
            profiled = FastLS.guarded_pass(problem, u_truth, Z_truth, :identity; options=lm, fix_u=true, works=works)
            record["ic_profiled_rss"] = profiled["rss"]
            record["ic_profiled_objective"] = profiled["objective"]
            record["ic_profiled_converged"] = profiled["converged"]
            record
        catch error_value
            Dict{String,Any}("finite" => false, "error" => first(sprint(showerror, error_value), 300))
        end
    end
    points = Tuple{Vector{Float64},Matrix{Float64}}[]
    for index in indices
        u0 = clamp.(q_to_u(Q, starts[index]), problem.lower, problem.upper)
        Z0 = !isnothing(oracle) ? copy(oracle[2]) : isnothing(previous) ? initial_log_states(problem, u0) :
            reduce(hcat, [Float64.(column) for column in previous.starts[index].log_initial_conditions])
        push!(points, (u0, Z0))
    end
    raced = options["policy"] == "race" ? FastLS.fit_race(problem, points; options=lm, passes=dampings,
        screen=parse(Int, options["screen-iterations"]), keep=parse(Int, options["race-keep"]),
        polish=parse(Int, options["polish-iterations"]), works=works) : nothing
    records = Dict{String,Any}[]
    fitted = Tuple{Vector{Float64},Matrix{Float64}}[]
    for (position, index) in enumerate(indices)
        start = starts[index]
        u0, Z0 = points[position]
        record = isnothing(raced) ?
            FastLS.fit_start_passes(problem, u0, Z0; options=lm, dampings=dampings, works=works) : raced[position]
        push!(fitted, (record["u"], record["Z"]))
        out = start_record(problem, record, start)
        out["start_index"] = labels[index]
        if !isnothing(previous)
            before = previous.starts[index]
            out["previous"] = Dict{String,Any}(key => get(before, Symbol(key), nothing)
                for key in ("objective", "converged", "iterations", "seconds", "message", "initial_coordinates"))
        end
        push!(records, out)
        println(stderr, "start $(labels[index]): objective $(record["objective"]) converged $(record["converged"]) " *
            "iterations $(record["iterations"]) seconds $(round(record["seconds"]; digits=2))" *
            (haskey(record, "error") ? " $(record["error"])" : ""))
    end
    result["failed_starts"] = [item["start_index"] for item in records if !get(item, "finite", false)]
    result["starts"] = records
    result["local_minima"] = local_minima(records)
    best, lower_unconverged = select_best(records)
    result["best_policy"] = "lowest objective among converged starts, else among finite starts"
    if options["select"] == "lowest"
        finite = [k for (k, item) in enumerate(records) if isfinite(get(item, "objective", Inf))]
        best = isempty(finite) ? nothing : finite[argmin([records[k]["objective"] for k in finite])]
        lower_unconverged = false
        result["best_policy"] = "lowest objective among finite starts, converged or not"
    end
    if isnothing(best)
        result["best"] = nothing
    else
        u, Z = fitted[best]
        record = estimate_record(problem, u, Z, sigma, sigma_available; works=works)
        for key in ("converged", "iterations", "accepted_steps", "evaluations", "jacobian_evaluations", "message",
                "at_bounds", "ic_at_bounds", "seconds", "steps_per_trajectory", "rejected_per_trajectory", "damping",
                "sensitivity_rejections")
            haskey(records[best], key) && (record[key] = records[best][key])
        end
        record["start_index"] = records[best]["start_index"]
        record["unconverged_start_with_lower_objective"] = lower_unconverged
        record["converged_starts"] = count(item -> get(item, "converged", false) == true, records)
        record["state_quantiles"] = state_ranges(problem, u, Z)
        result["best"] = record
    end
    result["fit_seconds"] = sum((get(record, "seconds", 0.0) for record in records); init=0.0)
    result["max_rss_bytes"] = Sys.maxrss()
    result["seconds"] = time() - started
    result
end

function main(arguments=ARGS)
    bundles, options, flags = parse_cli(arguments)
    threads = parse(Int, options["blas-threads"])
    threads > 0 && LinearAlgebra.BLAS.set_num_threads(threads)
    failures = 0
    for bundle in bundles
        try
            result = options["mode"] == "fit" ? fit_bundle(bundle, options, flags) : simulate_bundle(bundle, options)
            output = isempty(options["output"]) ? joinpath(bundle, options["result-name"]) : abspath(options["output"])
            mkpath(dirname(output))
            open(output, "w") do io
                JSON3.pretty(io, sanitize(result))
                write(io, '\n')
            end
            println(output)
        catch error_value
            failures += 1
            println(stderr, "FAILED $bundle: ", sprint(showerror, error_value, catch_backtrace()))
        end
    end
    failures == 0 || exit(1)
end

main()
