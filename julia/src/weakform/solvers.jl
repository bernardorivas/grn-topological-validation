# Solvers in quotient coordinates.
#
# irls:     outer loop freezing S_b(u_k), inner damped Levenberg-Marquardt on the frozen
#           weighted least squares; the first outer pass uses the data-only covariance
#           (dF/dy = 0), so a poor start does not set the first weights.
# weak_nll: IRLS warm start, then L-BFGS on the full weak negative log-likelihood with its
#           exact gradient, preconditioned by the weak Fisher information at the warm start.
#
# Convergence is judged in the statistical metric: the Newton decrement
# g' F^-1 g (squared Mahalanobis length of the remaining Gauss-Newton step, in standard
# errors) must be at most `decrement_tol`.

function floored_inverse(A::AbstractMatrix; rtol::Float64=1e-12)
    values, vectors = eigen(Symmetric(Matrix(A)))
    top = maximum(abs, values; init=0.0)
    top > 0 || return zeros(size(A))
    floor = rtol * top
    clipped = max.(values, floor)
    Symmetric(vectors * Diagonal(1 ./ clipped) * vectors') |> Matrix
end

"""Newton decrement `g' A^-1 g` over the coordinates not held at an active bound."""
function newton_decrement(A::AbstractMatrix, g::AbstractVector, u, lower, upper)
    free = [!((u[i] <= lower[i] + 1e-12 && g[i] > 0) || (u[i] >= upper[i] - 1e-12 && g[i] < 0)) for i in eachindex(u)]
    any(free) || return 0.0
    gf = g[free]
    max(dot(gf, floored_inverse(A[free, free]) * gf), 0.0)
end

"""
Damped Gauss-Newton (Levenberg-Marquardt with Marquardt scaling and gain-ratio
acceptance) on `evaluate(u, derivatives) -> (f, g, A)`, projected onto the box.
"""
function levenberg_marquardt(evaluate, u0::AbstractVector{Float64}, lower, upper;
        max_iterations::Int=100, step_limit::Float64=2.0, decrement_tol::Float64=1e-10,
        x_tol::Float64=1e-12, time_limit::Float64=Inf)
    started = time()
    u = clamp.(u0, lower, upper)
    f, g, A = evaluate(u, true)
    isfinite(f) || return (u=u, f=f, g=g, A=A, converged=false, iterations=0, message="non-finite objective at the start")
    # Marquardt scaling: the damping term is mu diag(A), so mu is dimensionless.
    mu = 1e-3
    nu = 2.0
    converged = false
    message = ""
    iterations = 0
    tiny_steps = 0
    for iteration in 1:max_iterations
        iterations = iteration
        if newton_decrement(A, g, u, lower, upper) <= decrement_tol * max(1.0, f)
            converged = true
            message = "decrement"
            break
        end
        if time() - started > time_limit
            message = "time limit"
            break
        end
        scale = max.(diag(A), 1e-12 * max(maximum(diag(A)), 1e-300))
        accepted = false
        small_step = false
        for _ in 1:40
            factor = cholesky(Symmetric(A + mu * Diagonal(scale)); check=false)
            if !issuccess(factor)
                mu *= nu
                nu *= 2
                continue
            end
            step = -(factor \ g)
            largest = norm(step, Inf)
            largest > step_limit && (step .*= step_limit / largest)
            trial = clamp.(u .+ step, lower, upper)
            step = trial .- u
            predicted = -(dot(g, step) + 0.5 * dot(step, A * step))
            f_trial, _, _ = evaluate(trial, false)
            ratio = (isfinite(f_trial) && predicted > 0) ? (f - f_trial) / predicted : -Inf
            if ratio > 1e-4
                tiny_steps = norm(step, Inf) <= x_tol * (1 + norm(u, Inf)) ? tiny_steps + 1 : 0
                u = trial
                f, g, A = evaluate(u, true)
                mu = max(mu * max(1 / 3, 1 - (2ratio - 1)^3), 1e-12)
                nu = 2.0
                accepted = true
                break
            end
            if norm(step, Inf) <= x_tol * (1 + norm(u, Inf))
                # no representable progress: the floating-point floor of f is reached
                small_step = true
                break
            end
            mu *= nu
            nu *= 2
        end
        if small_step || tiny_steps >= 3
            converged = newton_decrement(A, g, u, lower, upper) <= 1e-6 * max(1.0, f)
            message = "step below tolerance"
            break
        end
        if !accepted
            message = "no acceptable step"
            break
        end
    end
    iterations == max_iterations && !converged && isempty(message) && (message = "iteration limit")
    (u=u, f=f, g=g, A=A, converged=converged, iterations=iterations, message=message)
end

"""GLS score `sum G' S(u)^-1 r` and weak Fisher information `sum G' S(u)^-1 G` at `u`."""
function score_and_information(problem::WeakProblem, u::AbstractVector{Float64})
    factors = covariance_factors(problem, u)
    isnothing(factors) && return nothing, nothing, Inf
    f, g, A = frozen_system(problem, factors, u)
    g, A, f
end

"""
IRLS from `u0`.  Returns a named tuple with the estimate, convergence flags, and the
number of outer and inner iterations.  The outer loop stops when the IRLS update
`T(u) - u` is below 1e-4 standard errors in the Fisher metric (a relative tolerance is
not scale-free: at low noise 1e-6 relative can be hundreds of standard errors) or below
the relative floor `tol`; `converged` also requires the final GLS Newton decrement to
be at most `decrement_tol`.
"""
function irls(problem::WeakProblem, u0::AbstractVector{Float64}; max_outer::Int=30, tol::Float64=1e-12,
        max_inner::Int=100, decrement_tol::Float64=1e-4, time_limit::Float64=600.0)
    started = time()
    lower, upper = problem.lower, problem.upper
    u = clamp.(Float64.(u0), lower, upper)
    inner_iterations = 0
    fixed_point = false
    inner_converged = false
    message = ""
    outer = 0
    # The plain IRLS map T can have a repelling fixed point (a period-2 cycle).  The
    # iterates are accelerated by Anderson mixing of depth `depth` on the residual
    # f = T(u) - u; when the residual grows, the history is cleared and a step
    # u + omega f with halved omega is taken.  Fixed points are those of T.
    omega = 1.0
    previous_change = Inf
    history_u = Vector{Vector{Float64}}()
    history_f = Vector{Vector{Float64}}()
    depth = 5
    for pass in 0:max_outer
        outer = pass
        factors = covariance_factors(problem, u; constant_only=(pass == 0))
        if isnothing(factors)
            message = "weak-residual covariance not positive definite"
            break
        end
        remaining = time_limit - (time() - started)
        if remaining <= 0
            message = "time limit"
            break
        end
        solution = levenberg_marquardt((v, d) -> frozen_system(problem, factors, v; derivatives=d), u, lower, upper;
            max_iterations=max_inner, time_limit=remaining)
        inner_iterations += solution.iterations
        inner_converged = solution.converged
        message = solution.message
        if !isfinite(solution.f)
            message = "non-finite weighted residual"
            break
        end
        step = solution.u .- u
        change = norm(step, Inf) / (1 + norm(u, Inf))
        metric_change = dot(step, solution.A * step)
        # fixed point: the update is below 1e-4 standard errors (Fisher metric of the frozen
        # problem), or below the relative floating-point floor `tol`
        if pass >= 1 && (metric_change <= 1e-8 || change <= tol)
            u = solution.u
            fixed_point = true
            break
        end
        if pass == 0
            u = solution.u
            continue
        end
        if change > 2 * previous_change
            # diverging: drop the history and damp
            empty!(history_u)
            empty!(history_f)
            omega = max(omega / 2, 1 / 64)
        end
        previous_change = min(change, previous_change * 2)
        push!(history_u, copy(u))
        push!(history_f, copy(step))
        if length(history_u) > depth + 1
            popfirst!(history_u)
            popfirst!(history_f)
        end
        next = u .+ omega .* step
        if length(history_u) >= 2
            dU = reduce(hcat, [history_u[k + 1] .- history_u[k] for k in 1:(length(history_u) - 1)])
            dF = reduce(hcat, [history_f[k + 1] .- history_f[k] for k in 1:(length(history_f) - 1)])
            coefficients = try
                dF \ step
            catch
                nothing
            end
            if !isnothing(coefficients) && all(isfinite, coefficients)
                candidate = u .+ omega .* step .- (dU .+ omega .* dF) * coefficients
                # keep the accelerated step within a few undamped steps of the plain one
                if norm(candidate .- next, Inf) <= 5 * max(norm(step, Inf), 1e-8)
                    next = candidate
                end
            end
        end
        u = clamp.(next, lower, upper)
    end
    g, A, half_mahalanobis = score_and_information(problem, u)
    decrement = isnothing(g) ? Inf : newton_decrement(A, g, u, lower, upper)
    converged = fixed_point && inner_converged && decrement <= decrement_tol
    (u=u, converged=converged, fixed_point=fixed_point, inner_converged=inner_converged,
        outer_iterations=outer, iterations=inner_iterations, relaxation=omega, score=g, information=A,
        decrement=decrement, message=fixed_point ? message : (isempty(message) ? "outer iteration limit" : message),
        seconds=time() - started)
end

"""L-BFGS polish of the weak negative log-likelihood from `u0`."""
function weak_nll(problem::WeakProblem, u0::AbstractVector{Float64}; iterations::Int=500,
        decrement_tol::Float64=1e-4, time_limit::Float64=600.0, information=nothing)
    started = time()
    P = parameter_count(problem.model)
    if isnothing(information)
        _, information, _ = score_and_information(problem, u0)
    end
    preconditioner = nothing
    if !isnothing(information) && all(isfinite, information)
        H = Symmetric(Matrix(information))
        ridge = 1e-10 * max(maximum(abs, diag(H)), 1e-300)
        factor = cholesky(H + ridge * I; check=false)
        issuccess(factor) && (preconditioner = factor)
    end
    fg! = Optim.only_fg!() do F, G, u
        if G !== nothing
            value = objective_gradient!(G, problem, u)
            isfinite(value) || fill!(G, 0.0)
            return F === nothing ? nothing : value
        end
        F === nothing ? nothing : objective(problem, u)
    end
    method = isnothing(preconditioner) ?
        LBFGS(m=20, linesearch=Optim.LineSearches.BackTracking(order=3)) :
        LBFGS(m=20, P=preconditioner, linesearch=Optim.LineSearches.BackTracking(order=3))
    options = Optim.Options(iterations=iterations, g_tol=1e-10, f_reltol=1e-14, x_abstol=0.0,
        time_limit=time_limit, allow_f_increases=false)
    message = ""
    u = Float64.(u0)
    optim_iterations = 0
    try
        result = optimize(fg!, u, method, options)
        candidate = Optim.minimizer(result)
        if objective(problem, candidate) <= objective(problem, u)
            u = Float64.(candidate)
        end
        optim_iterations = Optim.iterations(result)
        message = Optim.converged(result) ? "optim converged" :
            (Optim.iteration_limit_reached(result) ? "iteration limit" : "optim stopped")
    catch error_value
        error_value isa InterruptException && rethrow()
        message = "optim error: " * sprint(showerror, error_value)
    end
    gradient = zeros(P)
    value = objective_gradient!(gradient, problem, u)
    _, information_end, _ = score_and_information(problem, u)
    decrement = (isfinite(value) && !isnothing(information_end)) ?
        newton_decrement(information_end, gradient, u, problem.lower, problem.upper) : Inf
    (u=u, converged=isfinite(value) && decrement <= decrement_tol, iterations=optim_iterations,
        gradient=gradient, decrement=decrement, message=message, seconds=time() - started)
end

"""Fit from one start; `solver` is `:irls`, `:weak_nll`, or `:wls` (one frozen pass, S from data only)."""
function fit_start(problem::WeakProblem, u0::AbstractVector{<:Real}; solver::Symbol=:irls,
        max_outer::Int=30, iterations::Int=500, time_limit::Float64=600.0)
    started = time()
    P = parameter_count(problem.model)
    record = Dict{String,Any}("solver" => String(solver))
    start = clamp.(Float64.(u0), problem.lower, problem.upper)
    record["initial_u"] = start
    record["initial_objective"] = objective(problem, start)
    try
        if solver === :wls
            factors = covariance_factors(problem, start; constant_only=true)
            isnothing(factors) && error("data-only covariance is not positive definite")
            solution = levenberg_marquardt((v, d) -> frozen_system(problem, factors, v; derivatives=d), start,
                problem.lower, problem.upper; max_iterations=iterations, time_limit=time_limit)
            u = solution.u
            record["converged"] = solution.converged
            record["iterations"] = solution.iterations
            record["outer_iterations"] = 0
            record["message"] = solution.message
            record["stationarity"] = "frozen data-only weighted least squares"
            record["newton_decrement"] = newton_decrement(solution.A, solution.g, u, problem.lower, problem.upper)
            record["gradient_norm"] = norm(solution.g)
        else
            first = irls(problem, start; max_outer=max_outer, time_limit=time_limit)
            record["irls_converged"] = first.converged
            record["irls_fixed_point"] = first.fixed_point
            record["irls_relaxation"] = first.relaxation
            record["outer_iterations"] = first.outer_iterations
            record["iterations"] = first.iterations
            record["irls_message"] = first.message
            u = first.u
            if solver === :irls
                record["converged"] = first.converged
                record["message"] = first.message
                record["stationarity"] = "GLS score sum G' S(u)^-1 r at the IRLS fixed point"
                record["newton_decrement"] = first.decrement
                record["gradient_norm"] = isnothing(first.score) ? nothing : norm(first.score)
            else
                polish = weak_nll(problem, u; iterations=iterations, information=first.information,
                    time_limit=max(time_limit - first.seconds, 1.0))
                u = polish.u
                record["converged"] = polish.converged
                record["message"] = polish.message
                record["iterations"] = first.iterations + polish.iterations
                record["optim_iterations"] = polish.iterations
                record["stationarity"] = "weak negative log-likelihood gradient"
                record["newton_decrement"] = polish.decrement
                record["gradient_norm"] = norm(polish.gradient)
            end
        end
        gradient = zeros(P)
        value = objective_gradient!(gradient, problem, u)
        mahalanobis, log_determinant = isfinite(value) ? objective_parts(problem, u) : (Inf, Inf)
        record["u"] = u
        record["objective"] = value
        record["mahalanobis"] = mahalanobis
        record["logdet_term"] = 0.5 * log_determinant
        record["wnll_gradient_norm"] = all(isfinite, gradient) ? norm(gradient) : nothing
        record["finite"] = isfinite(value) && all(isfinite, u)
        record["at_bounds"] = count(i -> u[i] <= problem.lower[i] + 1e-9 || u[i] >= problem.upper[i] - 1e-9, eachindex(u))
    catch error_value
        error_value isa InterruptException && rethrow()
        record["u"] = nothing
        record["objective"] = nothing
        record["finite"] = false
        record["converged"] = false
        record["message"] = sprint(showerror, error_value)
    end
    record["seconds"] = time() - started
    record
end
