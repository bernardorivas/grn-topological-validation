# Reproduce the six EMT profile restarts. Run via emt_restart.py, one Julia thread per worker.
include(joinpath(@__DIR__, "../julia/profile_fast_ls.jl"))
using Statistics
BLAS.set_num_threads(1)

readjson(path) = JSON3.read(read(path, String))
function savejson(path, data)
    mkpath(dirname(path))
    tmp = path * ".tmp"
    write(tmp, JSON3.write(sanitize(data)) * "\n")
    mv(tmp, path; force=true)
end

states(x) = reduce(hcat, [Float64.(z) for z in x.log_initial_conditions])
function pack(fit)
    out = Dict{String,Any}(k => fit[k] for k in ("rss", "u", "converged", "message", "iterations", "damping", "path", "value", "on_wall", "finite", "at_bounds") if haskey(fit, k))
    out["log_initial_conditions"] = collect(eachcol(fit["Z"]))
    out
end
function release(problem, works, u, Z)
    [pack(guarded_pass(problem, copy(u), copy(Z), pass; works=works, options=LMOptions(max_iterations=500, time_limit=Inf))) for pass in (:identity, :running_max_accelerated)]
end

# The old archive contains the fitted kinetic parameters on each wall, but omits the fitted states.
# Replay the minimizing path from FastLS.wall_minimum and verify its endpoint before releasing it.
function restart(src, dst, i)
    doc = readjson(joinpath(src, "profile-request.json"))
    old = readjson(joinpath(src, "profile.json"))
    problem = load_problem((; doc..., bundle=src))
    Q = problem.model.weak.quotient
    works = workspaces(problem)
    u = q_to_u(Q, Float64.(doc.estimate))
    Z = states(doc)
    rss = FastLS.evaluate!(works, problem, u, Z; sens=true)
    @assert isapprox(rss, old.estimate_rss; atol=1e-8, rtol=0)
    item, target = doc.inequalities[i], old.inequalities[i]
    @assert item.label == target.label
    wall = parse_wall(item)
    constraint = wall_constraint(wall, Q)
    slot = threshold_slot(Q, wall.threshold_edge)
    start, gradient = constraint(u)
    options = LMOptions(max_iterations=Int(doc.max_iterations), time_limit=Inf)
    point, z = copy(u), copy(Z)
    path = String(target.path)
    @assert path in ("wald", "homotopy", "jump")
    path == "wald" && FastLS.quadratic_wall_point!(point, z, problem, u, Z, start, gradient, options.step_limit, works)
    offsets = path == "homotopy" ? [start * (1 - k / 8) for k in 1:8] : [0.0]
    fit = nothing
    for (k, offset) in enumerate(offsets)
        fit = guarded_pass(problem, point, z, :identity; works=works, s2=Float64(doc.s2),
            options=k == length(offsets) ? options : with_options(options; max_iterations=15),
            wall=WallSurface(constraint, slot, offset))
        fit["finite"] || continue
        point, z = fit["u"], fit["Z"]
    end
    @assert fit["finite"] && abs(constraint(point)[1]) <= 1e-8
    @assert in_box(problem, point, z)
    err = maximum(abs, u_to_q(Q, point) .- target.wall_coordinates)
    drss = fit["rss"] - target.wall_rss
    println("replay ", src, " ", i, " ", path, " rss difference ", drss, " q difference ", err)
    flush(stdout)
    @assert abs(drss) <= 1e-8 && err <= 1e-7
    trials = target.chi2_drop < 0 ? release(problem, works, point, z) : []
    savejson(dst, Dict("index"=>i, "label"=>item.label, "path"=>path, "replay"=>pack(fit), "delta_rss"=>drss, "max_abs_delta_q"=>err, "trials"=>trials))
end

function refine(src, dst, initial)
    doc = readjson(joinpath(src, "profile-request.json"))
    problem = load_problem((; doc..., bundle=src))
    Q = problem.model.weak.quotient
    u = isnothing(initial) ? q_to_u(Q, Float64.(doc.estimate)) : Float64.(initial.u)
    Z = isnothing(initial) ? states(doc) : states(initial)
    works = workspaces(problem)
    opts = LMOptions(max_iterations=500, time_limit=Inf, decrement_tol=1e-7,
        identifiable_tol=1e-5, flat_tol=1e-4, stagnation_tol=1e-12, window_tol=1e-5)
    result = guarded_pass(problem, u, Z, :identity; works=works, options=opts)
    @assert result["finite"]
    # Check the same stopping rule as the primary experiment at this point without taking a step.
    check = guarded_pass(problem, result["u"], result["Z"], :identity; works=works, options=LMOptions(max_iterations=0))
    out = pack(result)
    out["standard_converged"] = check["converged"]
    out["start_rss"] = result["initial_rss"]
    savejson(dst, out)
end

function in_box(problem, u, Z)
    all(problem.lower .<= u .<= problem.upper) && all(problem.z_lower .<= Z .<= problem.z_upper)
end

function estimate(job)
    doc = readjson(joinpath(job.src, "profile-request.json"))
    problem = load_problem((; doc..., bundle=job.src))
    sigma, _, available = noise_estimate(problem)
    fit = job.initial
    u, Z = Float64.(fit.u), states(fit)
    converged = fit.converged || get(fit, :standard_converged, false)
    message, source = fit.message, job.source
    if !converged
        # A zero-step check cannot use the solver's window of recent reductions.
        continued = guarded_pass(problem, u, Z, :identity; options=LMOptions(max_iterations=500, time_limit=Inf))
        if continued["finite"] && continued["rss"] <= fit.rss
            u, Z = continued["u"], continued["Z"]
            converged, message = continued["converged"], continued["message"]
            source *= "-continued"
        end
    end
    @assert in_box(problem, u, Z)
    record = estimate_record(problem, u, Z, sigma, available)
    @assert record["finite"] && record["rss"] <= fit.rss + 1e-8
    record["converged"] = converged
    record["message"] = message
    record["source"] = source
    record["at_bounds"] = [a - 1 for a in eachindex(u) if u[a] <= problem.lower[a] + 1e-10 || u[a] >= problem.upper[a] - 1e-10]
    record["ic_at_bounds"] = count(z -> z <= problem.z_lower + 1e-10 || z >= problem.z_upper - 1e-10, Z)
    simulated, _ = FastLS.simulate(problem, u, Z)
    names = problem.model.weak.spec.node_names
    record["state_quantiles"] = Dict(name => quantile(exp.(reduce(vcat, [S[:, i] for S in simulated])),
        [0.01, 0.05, 0.95, 0.99]) for (i, name) in enumerate(names))
    savejson(job.dst, record)
end

function reprofile(job)
    doc = readjson(joinpath(job.src, "profile-request.json"))
    problem = load_problem((; doc..., bundle=job.src))
    Q = problem.model.weak.quotient
    best = readjson(job.best)
    u, Z = Float64.(best.u), states(best)
    item = doc.inequalities[job.index]
    wall = parse_wall(item)
    constraint = wall_constraint(wall, Q)
    slot = threshold_slot(Q, wall.threshold_edge)
    works = workspaces(problem)
    rss = FastLS.evaluate!(works, problem, u, Z; sens=true)
    @assert abs(rss - best.rss) < 1e-8
    options = LMOptions(max_iterations=Int(doc.max_iterations), time_limit=Inf)
    if haskey(job, :incumbent)
        prior = job.incumbent
        point = Float64.(prior.u)
        @assert abs(constraint(point)[1]) <= 1e-8
        p = guarded_pass(problem, point, states(prior), :identity; works=works, s2=best.s2,
            options=options, wall=WallSurface(constraint, slot, 0.0))
        p["path"] = "continue"
        p["value"] = constraint(p["u"])[1]
        p["on_wall"] = p["finite"] && abs(p["value"]) <= 1e-8
        paths = [p]
    else
        paths = wall_minimum(problem, u, Z, constraint, slot; s2=best.s2, works=works,
            options=options, path_limit=Inf)["paths"]
    end
    reached = [p for p in paths if p["on_wall"] && in_box(problem, p["u"], p["Z"])]
    out = Dict{String,Any}("rss"=>nothing, "converged"=>false, "path"=>"none", "delta"=>nothing)
    if !isempty(reached)
        winner = argmin(p -> p["rss"], reached)
        out = pack(winner)
        out["coordinates"] = u_to_q(Q, winner["u"])
        out["delta"] = (winner["rss"] - rss) / best.s2
    end
    out["index"] = job.index
    out["label"] = item.label
    out["estimate_rss"] = rss
    out["s2"] = best.s2
    out["paths"] = [merge(Dict(k => p[k] for k in ("path", "rss", "iterations", "on_wall", "value", "converged", "message")),
        Dict("in_box"=>in_box(problem, p["u"], p["Z"]))) for p in paths]
    savejson(job.dst, out)
end

function verify_points(job)
    doc = readjson(joinpath(job.src, "profile-request.json"))
    problem = load_problem((; doc..., bundle=job.src))
    tighter = load_problem((; doc..., bundle=job.src, rtol=1e-9, atol=1e-11))
    works, strict = workspaces(problem), workspaces(tighter)
    Q = problem.model.weak.quotient
    data = job.points
    baseline = q_to_u(Q, Float64.(doc.estimate))
    old = FastLS.evaluate!(strict, tighter, baseline, states(doc); sens=true)
    function check(point)
        u, Z = Float64.(point.u), states(point)
        @assert in_box(problem, u, Z)
        rss = FastLS.evaluate!(works, problem, u, Z; sens=true)
        @assert abs(rss - point.rss) < 1e-8
        precise = FastLS.evaluate!(strict, tighter, u, Z; sens=true)
        @assert isfinite(precise)
        precise
    end
    best = check(data.best)
    costs = []
    @assert length(data.walls) == length(doc.inequalities)
    for (i, point) in enumerate(data.walls)
        item = doc.inequalities[i]
        @assert point.index == i && point.label == item.label
        value = wall_constraint(parse_wall(item), Q)(Float64.(point.u))[1]
        @assert abs(value) <= 1e-8
        wall = check(point)
        push!(costs, Dict("label"=>point.label, "wall_error"=>abs(value), "rss"=>wall,
            "delta"=>(wall - best) * dof(tighter) / best))
    end
    savejson(job.dst, Dict("old_rss"=>old, "best_rss"=>best, "walls"=>costs))
end

function continue_wall(job)
    doc = readjson(joinpath(job.src, "profile-request.json"))
    ordinary = load_problem((; doc..., bundle=job.src))
    tight = load_problem((; doc..., bundle=job.src, rtol=1e-9, atol=1e-11))
    point, base = job.point, job.best
    item = doc.inequalities[point.index]
    @assert item.label == point.label
    wall = parse_wall(item)
    Q = tight.model.weak.quotient
    c = wall_constraint(wall, Q)
    slot = threshold_slot(Q, wall.threshold_edge)
    works = workspaces(tight)
    rss = FastLS.evaluate!(works, tight, Float64.(base.u), states(base); sens=true)
    s2 = rss / dof(tight)
    fit = guarded_pass(tight, Float64.(point.u), states(point), :identity; works=works, s2=s2,
        options=LMOptions(max_iterations=300, time_limit=Inf), wall=WallSurface(c, slot, 0.0))
    @assert fit["finite"] && abs(c(fit["u"])[1]) <= 1e-8
    out = pack(fit)
    out["label"] = item.label
    out["in_box"] = in_box(tight, fit["u"], fit["Z"])
    out["initial_rss"] = fit["initial_rss"]
    out["delta"] = (fit["rss"] - rss) / s2
    check = FastLS.evaluate!(workspaces(ordinary), ordinary, fit["u"], fit["Z"]; sens=true)
    out["ordinary_delta"] = (check - base.rss) * dof(ordinary) / base.rss
    savejson(job.dst, out)
end

function run_batch(args)
    action, jobs = args
    for job in readjson(jobs)
        isfile(job.dst) && continue
        if action in ("restart", "prior")
            restart(job.src, job.dst, job.index)
        elseif action == "release"
            doc = readjson(joinpath(job.src, "profile-request.json"))
            problem = load_problem((; doc..., bundle=job.src))
            fit = readjson(job.wall)
            @assert fit.delta < 0 && fit.on_wall
            trials = release(problem, workspaces(problem), Float64.(fit.u), states(fit))
            savejson(job.dst, Dict("index"=>fit.index, "label"=>fit.label, "trials"=>trials))
        elseif action in ("original", "refine")
            refine(job.src, job.dst, job.initial)
        elseif action == "estimate"
            estimate(job)
        elseif action == "profile"
            reprofile(job)
        elseif action == "verify"
            verify_points(job)
        elseif action == "continue"
            continue_wall(job)
        else
            error("unknown action: " * action)
        end
        println("wrote ", job.dst)
        flush(stdout)
    end
end
run_batch(ARGS)
