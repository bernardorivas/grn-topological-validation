#!/usr/bin/env julia

# Joint shared-parameter weak-form fit of one or more bundles
# (`pinn-dsgrn.wendy-bundle.v2` or `.v3`) with the self-contained engine in
# `src/JointWENDy.jl`.  Every trajectory and every uniform segment of it is one block of
# the joint objective; nothing is concatenated.

using JSON3
using LinearAlgebra
using SHA

include(joinpath(@__DIR__, "src", "RegulatoryWENDyBridge.jl"))
using .RegulatoryWENDyBridge
include(joinpath(@__DIR__, "src", "JointWENDy.jl"))
using .JointWENDy

const ENGINE = "pinn-dsgrn native weak-form engine (julia/src/JointWENDy.jl)"
const IGNORED_OPTIONS = ("max-hessian-gib", "derivatives", "g-tol")

function usage()
    println(
        stderr,
        "usage: julia --project=julia julia/run_joint_wendy.jl BUNDLE [BUNDLE ...] " *
        "[--solver=irls|weak_nll|wls] [--d-eff-mode=none|data_estimated] [--output=FILE] " *
        "[--result-name=joint-result.json] [--kmax=20] [--radius-min=6] [--bump-power=10] " *
        "[--max-outer=30] [--iterations=500] [--time-limit=600] [--blas-threads=1] [--evaluate-only] [--bias-correction]",
    )
end

function parse_cli(arguments)
    isempty(arguments) && (usage(); exit(2))
    bundles = [abspath(argument) for argument in arguments if !startswith(argument, "--")]
    isempty(bundles) && (usage(); exit(2))
    options = Dict{String,String}(
        "output" => "",
        "result-name" => "joint-result.json",
        "solver" => "irls",
        "d-eff-mode" => "none",
        "kmax" => "20",
        "radius-min" => "6",
        "bump-power" => "10",
        "max-outer" => "30",
        "iterations" => "500",
        "time-limit" => "600",
        "blas-threads" => "1",
    )
    ignored = String[]
    flags = Set{String}()
    for argument in arguments
        startswith(argument, "--") || continue
        if argument in ("--evaluate-only", "--bias-correction")
            push!(flags, argument[3:end])
            continue
        end
        pieces = split(argument[3:end], "="; limit=2)
        length(pieces) == 2 || error("options must use --name=value syntax")
        if pieces[1] in IGNORED_OPTIONS
            push!(ignored, argument)
            continue
        end
        haskey(options, pieces[1]) || error("unknown option --$(pieces[1])")
        options[pieces[1]] = pieces[2]
    end
    options["solver"] in ("irls", "weak_nll", "wls") || error("--solver must be irls, weak_nll, or wls")
    options["d-eff-mode"] in ("none", "data_estimated") || error("--d-eff-mode must be none or data_estimated")
    isempty(options["output"]) || length(bundles) == 1 || error("--output applies to a single bundle")
    bundles, options, flags, ignored
end

file_sha256(path::AbstractString) = bytes2hex(sha256(read(path)))

# JSON has no Inf or NaN; failed evaluations are written as null.
sanitize(value::AbstractFloat) = isfinite(value) ? value : nothing
sanitize(value::AbstractDict) = Dict{String,Any}(String(key) => sanitize(item) for (key, item) in value)
sanitize(value::AbstractVector) = [sanitize(item) for item in value]
sanitize(value::Tuple) = [sanitize(item) for item in value]
sanitize(value) = value

function validate_bundle(bundle, manifest, times)
    String(manifest.schema) in JOINT_BUNDLE_SCHEMAS ||
        error("run_joint_wendy.jl needs a $(join(JOINT_BUNDLE_SCHEMAS, " or ")) bundle")
    for (filename, digest) in pairs(manifest.sha256)
        path = joinpath(bundle, String(filename))
        isfile(path) || error("bundle file is missing: $filename")
        file_sha256(path) == String(digest) || error("SHA-256 mismatch for $filename")
    end
    for t in times
        length(t) >= 3 || error("each trajectory needs at least three observation times")
        all(>(0), diff(t)) || error("observation times must be strictly increasing")
    end
    nothing
end

"""Fit record at `u`: objective parts, gradients, and covariances."""
function point_record(problem, u; solver::Symbol)
    Q = problem.model.quotient
    gradient = zeros(length(u))
    value = objective_gradient!(gradient, problem, u)
    mahalanobis, log_determinant = objective_parts(problem, u)
    record = Dict{String,Any}(
        "u" => Float64.(u),
        "coordinates" => u_to_q(Q, u),
        "objective" => value,
        "mahalanobis" => mahalanobis,
        "logdet_term" => 0.5 * log_determinant,
        "wnll_gradient_norm" => norm(gradient),
    )
    record["covariance"] = covariance_record(problem, Float64.(u); solver=solver)
    record["dispersion"] = record["covariance"]["dispersion"]
    record
end

function block_summary(problem)
    [
        Dict{String,Any}(
            "trajectory" => block.trajectory - 1,
            "segment" => block.segment - 1,
            "kind" => String(block.kind),
            "first_index" => block.first_index - 1,
            "last_index" => block.last_index - 1,
            "points" => length(block.times),
            "test_functions" => size(block.V, 1),
            "step" => block.step,
            "radii" => block.radii,
            "quadrature_defect" => block.quadrature_defect,
            "lambda" => block.lambda,
        )
        for block in problem.blocks
    ]
end

function run_bundle(bundle, options, flags, ignored)
    started = time()
    manifest = load_manifest(bundle)
    times = trajectory_times(bundle, manifest)
    validate_bundle(bundle, manifest, times)
    spec = regulatory_spec(manifest)
    family = String(manifest.fit_family)
    noise_model = String(manifest.noise_model)
    E = length(spec.sources)
    starts = [Float64.(start) for start in manifest.starts]
    all(length(start) == 3E for start in starts) || error("every start must have $(3E) coordinates")
    files = String.(manifest.trajectory_files)
    trajectories = [read_trajectory(bundle, file, length(spec.node_names)) for file in files]
    for (index, values) in enumerate(trajectories)
        size(values, 1) == length(times[index]) || error("trajectory $(files[index]) does not match its times")
    end
    solver = Symbol(options["solver"])
    mode = Symbol(options["d-eff-mode"])
    build_seconds = @elapsed problem = build_problem(
        spec, family, noise_model, times, trajectories;
        kmax=parse(Int, options["kmax"]), radius_min=parse(Int, options["radius-min"]),
        power=parse(Int, options["bump-power"]), exponent_mode=mode, bias_correction="bias-correction" in flags,
    )
    Q = problem.model.quotient
    P = parameter_count(problem.model)
    parameter_names = String.(manifest.parameter_names)
    edge_names = [replace(name, r"^log_L\[(.*)\]$" => s"\1") for name in parameter_names[1:E]]

    result = Dict{String,Any}(
        "schema" => JOINT_RESULT_SCHEMA,
        "engine" => ENGINE,
        "case" => String(manifest.case),
        "bundle_schema" => String(manifest.schema),
        "fit_family" => family,
        "noise_model" => noise_model,
        "parameter_names" => parameter_names,
        "quotient_parameter_names" => quotient_names(Q, spec, edge_names),
        "parameter_count_u" => P,
        "lift_jacobian" => matrix_rows(lift_jacobian(Q)),
        "trajectory_policy" => "joint_sum_over_trajectory_segments",
        "solver" => String(solver),
        "d_eff_mode" => String(mode),
        "hill_exponent_bundle" => Float64.(spec.hill_exponent),
        "effective_hill_exponent" => problem.model.exponent,
        "estimated_sigma" => problem.sigma,
        "sigma_diagnostics" => problem.sigma_diagnostics,
        "settings" => merge(problem.settings, Dict{String,Any}(
            "max_outer" => parse(Int, options["max-outer"]),
            "iterations" => parse(Int, options["iterations"]),
            "time_limit" => parse(Float64, options["time-limit"]),
            "bounds_lower" => problem.lower,
            "bounds_upper" => problem.upper,
            "ignored_options" => ignored,
        )),
        "start_policy" => String(manifest.start_policy),
        "julia_version" => string(VERSION),
        "julia_manifest_sha256" => file_sha256(joinpath(@__DIR__, "Manifest.toml")),
        "bundle_manifest_sha256" => file_sha256(joinpath(bundle, "manifest.json")),
        "trajectory_count" => length(files),
        "residual_count" => JointWENDy.residual_count(problem),
        "blocks" => block_summary(problem),
        "quadrature_check" => maximum(block.quadrature_defect for block in problem.blocks),
        "build_seconds" => build_seconds,
    )

    if haskey(manifest, :truth_coordinates) && !isnothing(manifest.truth_coordinates)
        truth_u = q_to_u(Q, Float64.(manifest.truth_coordinates))
        if all(problem.lower .<= truth_u .<= problem.upper) && isfinite(objective(problem, truth_u))
            result["truth"] = point_record(problem, truth_u; solver=solver)
        else
            result["truth"] = Dict{String,Any}("u" => truth_u, "message" => "outside the bounds or infeasible")
        end
    end

    if !("evaluate-only" in flags)
        records = Dict{String,Any}[]
        for start in starts
            record = fit_start(problem, q_to_u(Q, start); solver=solver,
                max_outer=parse(Int, options["max-outer"]), iterations=parse(Int, options["iterations"]),
                time_limit=parse(Float64, options["time-limit"]))
            record["initial_coordinates"] = start
            record["coordinates"] = record["u"] === nothing ? nothing : u_to_q(Q, record["u"])
            push!(records, record)
        end
        result["starts"] = records
        result["local_minima"] = local_minima(records)
        best, lower_unconverged = select_best(records)
        result["best_policy"] = "lowest weak NLL among converged starts, else among finite starts"
        if isnothing(best)
            result["best"] = nothing
        else
            record = point_record(problem, records[best]["u"]; solver=solver)
            for key in ("converged", "gradient_norm", "newton_decrement", "iterations", "outer_iterations",
                    "message", "stationarity", "irls_fixed_point", "irls_relaxation", "at_bounds")
                haskey(records[best], key) && (record[key] = records[best][key])
            end
            record["start_index"] = best - 1
            record["solver"] = String(solver)
            record["unconverged_start_with_lower_objective"] = lower_unconverged
            record["converged_starts"] = count(item -> get(item, "converged", false) == true, records)
            result["best"] = record
        end
    end
    result["workspace_bytes"] = workspace_bytes(problem)
    result["max_rss_bytes"] = Sys.maxrss()
    result["seconds"] = time() - started

    output = isempty(options["output"]) ? joinpath(bundle, options["result-name"]) : abspath(options["output"])
    mkpath(dirname(output))
    open(output, "w") do io
        JSON3.pretty(io, sanitize(result))
        write(io, '\n')
    end
    println(output)
end

function main(arguments=ARGS)
    bundles, options, flags, ignored = parse_cli(arguments)
    threads = parse(Int, options["blas-threads"])
    threads > 0 && LinearAlgebra.BLAS.set_num_threads(threads)
    isempty(ignored) || println(stderr, "ignored legacy options: ", join(ignored, " "))
    failures = 0
    for bundle in bundles
        try
            run_bundle(bundle, options, flags, ignored)
        catch error_value
            failures += 1
            println(stderr, "FAILED $bundle: ", sprint(showerror, error_value, catch_backtrace()))
        end
    end
    failures == 0 || exit(1)
end

abspath(PROGRAM_FILE) == (@__FILE__) && main()
