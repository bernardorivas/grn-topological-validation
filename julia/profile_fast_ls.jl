#!/usr/bin/env julia

# Profile likelihood-ratio roots of an output-error least-squares estimate (`src/FastLS.jl`)
# at the walls of its DSGRN region.
#
#   julia --project=julia [--threads=N] julia/profile_fast_ls.jl REQUEST.json [REQUEST.json ...]
#
# For every inequality `g_j > 0` of the region, the residual sum of squares of the log data is
# minimized over the wall `g_j = 0`, with the parameters in the quotient coordinates `u` and
# every initial condition free (`FastLS.wall_minimum`: the wall's threshold eliminated exactly, exact
# forward sensitivities, three paths, the lowest minimum kept), and the signed root
#
#     r_j = sign(g_j(u_hat)) sqrt(max(0, (RSS_wall - RSS_hat) / s^2))
#
# is reported next to the Wald root `z_j = g_j(u_hat) / SE_j` of the same inequality, with the
# same `s^2` (the residual variance at the estimate).  Both are asymptotically the same normal
# quantile when the wall lies in the region where the model is nearly linear.  `F_j = r_j^2` is
# the F statistic with 1 and `dof` degrees of freedom.  The computed wall minimum is an upper
# bound for the true one, so a computed `r_j` is an upper bound for the true root: `r_j < z`
# refuses for certain, `r_j >= z` certifies up to the optimizer.
#
# The request (written by `topological_validation.fast_ls.profile_fast_ls`) holds `bundle`,
# `estimate` in q = (log L, log(U - L), log T), `log_initial_conditions` (one list per
# trajectory), `inequalities` (the wall schema of `profile_certificate.jl`: `kind` "threshold"
# for `T_e1 = T_e2`, or "combination" for an input combination against a threshold), `output`,
# and optionally `observed_species`, `rtol`, `atol`, `max_iterations` (per inner fit), `path_limit`
# (seconds per wall and path), and `s2`.

using JSON3
using LinearAlgebra

include(joinpath(@__DIR__, "src", "RegulatoryWENDyBridge.jl"))
using .RegulatoryWENDyBridge
include(joinpath(@__DIR__, "src", "JointWENDy.jl"))
using .JointWENDy
include(joinpath(@__DIR__, "src", "FastLS.jl"))
using .FastLS
include(joinpath(@__DIR__, "src", "walls.jl"))

const SCHEMA = "pinn-dsgrn.fast-ls-profile.v1"

sanitize(value::AbstractFloat) = isfinite(value) ? value : nothing
sanitize(value::AbstractDict) = Dict{String,Any}(String(key) => sanitize(item) for (key, item) in value)
sanitize(value::AbstractVector) = [sanitize(item) for item in value]
sanitize(value) = value

option(document, key, default) = haskey(document, key) && !isnothing(document[key]) ? document[key] : default

function load_problem(document)
    bundle = String(document.bundle)
    manifest = load_manifest(bundle)
    spec = regulatory_spec(manifest)
    names = spec.node_names
    files = String.(manifest.trajectory_files)
    trajectories = [read_trajectory(bundle, file, length(names)) for file in files]
    wanted = String.(collect(option(document, :observed_species, names)))
    observed = [i for (i, name) in enumerate(names) if name in wanted]
    integrator = IntegratorOptions(rtol=Float64(option(document, :rtol, 1e-7)), atol=Float64(option(document, :atol, 1e-9)))
    LSProblem(spec, String(manifest.fit_family), trajectory_times(bundle, manifest), trajectories; observed=observed,
        noise_model=String(manifest.noise_model), options=integrator)
end

function profile(document)
    started = time()
    problem = load_problem(document)
    Q = problem.model.weak.quotient
    u = q_to_u(Q, Float64.(document.estimate))
    Z = reduce(hcat, [Float64.(column) for column in document.log_initial_conditions])
    works = workspaces(problem)
    rss = FastLS.evaluate!(works, problem, u, Z; sens=true)
    isfinite(rss) || error("the integration fails at the estimate")
    B = Blocks(works, problem.model.P, problem.model.n)
    FastLS.finite_blocks(B) || error("non-finite sensitivities at the estimate")
    H_prof = profiled_information(B)
    degrees = dof(problem)
    s2 = Float64(option(document, :s2, rss / degrees))
    options = FastLS.LMOptions(max_iterations=Int(option(document, :max_iterations, 200)))
    records = Dict{String,Any}[]
    for item in document.inequalities
        wall = parse_wall(item)
        constraint = wall_constraint(wall, Q)
        sign_value = Float64(item.sign)
        value, gradient = constraint(u)
        se = wall_standard_error(problem, gradient, H_prof, s2)
        result = wall_minimum(problem, u, Z, constraint, threshold_slot(Q, wall.threshold_edge); s2=s2,
            options=options, path_limit=Float64(option(document, :path_limit, Inf)), works=works)
        feasible = isfinite(result["rss"])
        gap = feasible ? (result["rss"] - rss) / s2 : Inf
        push!(records, Dict{String,Any}(
            "label" => String(item.label),
            "sign" => sign_value,
            "margin" => abs(value),
            "wald_se" => se,
            "wald_z" => se > 0 ? sign_value * abs(value) / se : sign_value * Inf,
            # no feasible wall point found: reported as null, never as evidence
            "signed_root" => feasible ? sign_value * sqrt(max(0.0, gap)) : NaN,
            "f_statistic" => feasible ? max(0.0, gap) : NaN,
            "chi2_drop" => gap,
            "below_estimate" => feasible && gap < 0,
            "wall_rss" => result["rss"],
            "wall_value" => result["value"],
            "converged" => result["converged"],
            "path" => result["path"],
            "paths" => [Dict{String,Any}(key => path[key] for key in ("path", "rss", "value", "on_wall", "converged", "iterations", "seconds", "message", "trace"))
                        for path in result["paths"]],
            "wall_coordinates" => u_to_q(Q, result["u"]),
            "wall_u_step" => maximum(abs, result["u"] .- u),
        ))
        println(stderr, "$(String(item.label)): wald $(round(records[end]["wald_z"]; digits=3)) profile " *
            "$(round(records[end]["signed_root"]; digits=3)) converged $(result["converged"]) ($(result["path"]))")
        flush(stderr)
    end
    Dict{String,Any}("schema" => SCHEMA, "bundle" => String(document.bundle), "estimate_rss" => rss, "s2" => s2,
        "dof" => degrees, "inequalities" => records, "seconds" => time() - started)
end

function main(arguments=ARGS)
    length(arguments) >= 1 || error("usage: profile_fast_ls.jl REQUEST.json [REQUEST.json ...]")
    LinearAlgebra.BLAS.set_num_threads(1)
    failures = 0
    for path in arguments
        try
            document = JSON3.read(read(path, String))
            result = profile(document)
            output = String(document.output)
            open(output, "w") do io
                JSON3.pretty(io, sanitize(result))
                write(io, '\n')
            end
            println(output)
        catch error_value
            failures += 1
            println(stderr, "FAILED $path: ", sprint(showerror, error_value, catch_backtrace()))
        end
    end
    failures == 0 || exit(1)
end

abspath(PROGRAM_FILE) == @__FILE__() && main()
