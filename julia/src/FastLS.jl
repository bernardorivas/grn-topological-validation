"""
Output-error nonlinear least squares for regulatory networks, in the gauge quotient.

Unknowns: the quotient coordinates `u` (shared by all trajectories, `P_u = n_active + 2E`)
and one initial log-state `z_r = log x_r(t_{r,1})` per trajectory.  The state is integrated
in `y = log x`, where `dy_i/dt = -gamma_i + e^{-y_i} Lambda_i(e^y)`, so positivity is
automatic.  The objective is

    f(u, z) = (1/2) sum_r sum_m sum_{i observed} (y_{r,i}(t_{r,m}) - log U_{r,m,i})^2

(log-normal noise; `normal` noise replaces the residual by `e^{y_i} - U_i`).  Unobserved
species enter only through the dynamics.

Integrator: the L-stable, stiffly accurate SDIRK method of order 4 with an embedded
order-3 solution (Hairer and Wanner, Solving ODEs II, Table 6.5), full Newton on each
stage with the analytic Jacobian, steps forced to land on every observation time.  The
sensitivities `S = d y / d(u, z)` are the exact derivative of the discrete map (staggered
direct method): after each stage has converged,

    (I - h g J_y(Z_i)) S_i = S_n + h sum_{j<i} a_ij K^S_j + h g [J_u(Z_i) 0],
    K^S_i = J_y(Z_i) S_i + [J_u(Z_i) 0],     S_{n+1} = S_n + h sum_i b_i K^S_i,

with one `n x n` LU per stage shared by all `P_u + n` columns.  Normal equations are
accumulated per trajectory while the solution passes each observation, so no Jacobian is
stored.

Optimizer: Levenberg-Marquardt on the box with gain-ratio acceptance and Nielsen's damping
update, where each `n x n` initial-condition block is eliminated by a Schur complement
(arrowhead structure).  Damping `mu D` with `D` the running maximum of `diag H` (More) or
`D = I` (every unknown is a logarithm); `fit_start_passes` runs several damping passes from
each start and keeps the best, because on EMT the More scaling stalls in curved valleys that
`mu I` follows and on Mixed-2 `mu I` ends in local minima that the More scaling avoids.  Steps
are scaled, or clipped coordinate by coordinate, to at most 2 log units.  Optional geodesic
acceleration (Transtrum and Sethna) adds the second-order correction of the step.  A numerical
failure (non-finite sensitivities) rejects the step, and any error ends only its own pass.
With unobserved species, convergence is judged on the identifiable directions
(`identifiable_decrement`).  At the estimate, the covariance of `u` is `s^2 H_prof^+` with
`H_prof = H_uu - sum_r H_uz_r H_zz_r^+ H_uz_r'` (initial conditions profiled out).
"""
module FastLS

using LinearAlgebra
using Statistics: mean

using ..RegulatoryWENDyBridge: RegulatorySpec
using ..JointWENDy: GaugeQuotient, RegulatoryWeakModel, edge_fraction, q_to_u, u_to_q, lift_jacobian,
    quotient_jacobian, estimate_noise, uniform_segments, default_bounds, gap_slot, threshold_slot,
    floored_inverse

const RESULT_SCHEMA = "pinn-dsgrn.fast-ls-result.v1"

# ------------------------------------------------------------------ SDIRK4 tableau
const SDIRK_GAMMA = 0.25
const SDIRK_STAGES = 5
const SDIRK_A = [
    1/4 0 0 0 0
    1/2 1/4 0 0 0
    17/50 -1/25 1/4 0 0
    371/1360 -137/2720 15/544 1/4 0
    25/24 -49/48 125/16 -85/12 1/4
]
const SDIRK_B = [25/24, -49/48, 125/16, -85/12, 1/4]
const SDIRK_BHAT = [59/48, -17/96, 225/32, -85/12, 0.0]
const SDIRK_C = [1/4, 3/4, 11/20, 1/2, 1.0]

# ------------------------------------------------------------------ model in log state
struct LogModel
    weak::RegulatoryWeakModel
    n::Int
    P::Int
    E::Int
    sources::Vector{Int}
    gamma::Vector{Float64}
    edge_position::Vector{Int}
    factor_count::Vector{Int}
    node_slot::Vector{Int}
    incoming::Vector{Vector{Int}}
    max_factors::Int
end

function LogModel(spec::RegulatorySpec, family::AbstractString="hill";
        exponent::AbstractVector{<:Real}=spec.hill_exponent)
    weak = RegulatoryWeakModel(spec, family, "lognormal"; exponent=exponent)
    Q = weak.quotient
    n = length(spec.node_names)
    E = length(spec.sources)
    position = zeros(Int, E)
    for node in 1:n, (p, factor) in enumerate(Q.node_factors[node]), edge in Q.factor_edges[factor]
        position[edge] = p
    end
    counts = length.(Q.node_factors)
    LogModel(weak, n, Q.parameter_count, E, copy(spec.sources), Float64.(spec.gamma), position, counts,
        copy(Q.node_slot), weak.incoming, max(1, maximum(counts)))
end

"""Per-parameter quantities that do not depend on the state."""
struct ParamCache
    gap::Vector{Float64}
    threshold::Vector{Float64}
    scale::Vector{Float64}
end

function ParamCache(L::LogModel, u::AbstractVector{Float64})
    Q = L.weak.quotient
    ParamCache([exp(u[gap_slot(Q, e)]) for e in 1:L.E], [u[threshold_slot(Q, e)] for e in 1:L.E],
        [L.node_slot[i] > 0 ? u[L.node_slot[i]] : 0.0 for i in 1:L.n])
end

struct RHSWork
    s::Vector{Float64}
    sy::Vector{Float64}
    st::Vector{Float64}
    phi::Vector{Float64}
end
RHSWork(L::LogModel) = RHSWork(zeros(L.E), zeros(L.E), zeros(L.E), zeros(L.max_factors))

"""
`F = dy/dt` at the log state `y`; with `jac`, also `Jy = dF/dy` (`n x n`) and
`Ju = dF/du` (`n x P_u`), both overwritten.
"""
function rhs!(F::AbstractVector{Float64}, Jy::AbstractMatrix{Float64}, Ju::AbstractMatrix{Float64}, L::LogModel,
        w::RHSWork, pc::ParamCache, y::AbstractVector{Float64}, jac::Bool)
    model = L.weak
    Q = model.quotient
    @inbounds for e in 1:L.E
        s, sy, st, _ = edge_fraction(model, e, y[L.sources[e]], pc.threshold[e])
        w.s[e] = s
        w.sy[e] = sy
        w.st[e] = st
    end
    if jac
        fill!(Jy, 0.0)
        fill!(Ju, 0.0)
    end
    @inbounds for i in 1:L.n
        nf = L.factor_count[i]
        for f in 1:nf
            w.phi[f] = 1.0
        end
        for e in L.incoming[i]
            w.phi[L.edge_position[e]] += pc.gap[e] * w.s[e]
        end
        product = 1.0
        for f in 1:nf
            product *= w.phi[f]
        end
        scaled = exp(pc.scale[i] - y[i]) * product
        F[i] = -L.gamma[i] + scaled
        jac || continue
        Jy[i, i] -= scaled
        slot = L.node_slot[i]
        slot > 0 && (Ju[i, slot] = scaled)
        for e in L.incoming[i]
            ratio = scaled / w.phi[L.edge_position[e]] * pc.gap[e]
            Ju[i, gap_slot(Q, e)] = ratio * w.s[e]
            Ju[i, threshold_slot(Q, e)] = ratio * w.st[e]
            Jy[i, L.sources[e]] += ratio * w.sy[e]
        end
    end
    nothing
end

# ------------------------------------------------------------------ small dense LU
function lu_small!(A::AbstractMatrix{Float64}, piv::Vector{Int}, n::Int)
    @inbounds for k in 1:n
        p = k
        amax = abs(A[k, k])
        for i in (k + 1):n
            if abs(A[i, k]) > amax
                amax = abs(A[i, k])
                p = i
            end
        end
        piv[k] = p
        (amax > 0 && isfinite(amax)) || return false
        if p != k
            for j in 1:n
                A[k, j], A[p, j] = A[p, j], A[k, j]
            end
        end
        pivot = 1.0 / A[k, k]
        for i in (k + 1):n
            A[i, k] *= pivot
            l = A[i, k]
            l == 0 && continue
            for j in (k + 1):n
                A[i, j] -= l * A[k, j]
            end
        end
    end
    true
end

"""Solve in place for column `col` of `B` (`col = 0`: `B` is a vector)."""
function lu_solve!(A::AbstractMatrix{Float64}, piv::Vector{Int}, B::AbstractVecOrMat{Float64}, col::Int, n::Int)
    offset = col == 0 ? 0 : (col - 1) * n
    @inbounds begin
        for k in 1:n
            p = piv[k]
            if p != k
                B[offset + k], B[offset + p] = B[offset + p], B[offset + k]
            end
        end
        for i in 2:n
            s = B[offset + i]
            for j in 1:(i - 1)
                s -= A[i, j] * B[offset + j]
            end
            B[offset + i] = s
        end
        for i in n:-1:1
            s = B[offset + i]
            for j in (i + 1):n
                s -= A[i, j] * B[offset + j]
            end
            B[offset + i] = s / A[i, i]
        end
    end
    nothing
end

# ------------------------------------------------------------------ data
struct TrajectoryData
    times::Vector{Float64}
    target::Matrix{Float64}     # M x n: log U (log-normal) or U (normal); NaN where not observed
    first_log::Vector{Float64}  # log of the first finite observation of each species (NaN if none)
end

struct IntegratorOptions
    rtol::Float64
    atol::Float64
    max_steps::Int
    newton_iterations::Int
end
IntegratorOptions(; rtol=1e-7, atol=1e-9, max_steps=200_000, newton_iterations=10) =
    IntegratorOptions(rtol, atol, max_steps, newton_iterations)

struct LSProblem
    model::LogModel
    data::Vector{TrajectoryData}
    observed::Vector{Int}
    mask::Vector{Bool}
    lognormal::Bool
    lower::Vector{Float64}
    upper::Vector{Float64}
    z_lower::Float64
    z_upper::Float64
    options::IntegratorOptions
    observation_count::Int
    species_counts::Vector{Int}
end

trajectory_count(problem::LSProblem) = length(problem.data)
dof(problem::LSProblem) = max(1, problem.observation_count - problem.model.P - trajectory_count(problem) * problem.model.n)

"""
Build the problem.  `observations[r]` is `M_r x n` in the natural scale; columns of
unobserved species are ignored (they may hold anything, NaN included).
"""
function LSProblem(spec::RegulatorySpec, family::AbstractString, times::AbstractVector{<:AbstractVector{<:Real}},
        observations::AbstractVector{<:AbstractMatrix{<:Real}}; observed::AbstractVector{<:Integer}=1:length(spec.node_names),
        noise_model::AbstractString="lognormal", lower=nothing, upper=nothing, z_bound::Real=15.0,
        options::IntegratorOptions=IntegratorOptions(), exponent=spec.hill_exponent)
    noise_model in ("lognormal", "normal") || error("noise_model must be lognormal or normal")
    length(times) == length(observations) || error("one time vector per trajectory is required")
    model = LogModel(spec, family; exponent=exponent)
    n = model.n
    observed_list = sort(unique(Int.(collect(observed))))
    all(1 <= i <= n for i in observed_list) || error("observed species out of range")
    isempty(observed_list) && error("at least one species must be observed")
    mask = [i in observed_list for i in 1:n]
    lognormal = noise_model == "lognormal"
    data = TrajectoryData[]
    counts = zeros(Int, n)
    total = 0
    for (r, (t, X)) in enumerate(zip(times, observations))
        tt = Float64.(collect(t))
        length(tt) >= 2 || error("trajectory $r needs at least two observation times")
        all(>(0), diff(tt)) || error("trajectory $r: observation times must be strictly increasing")
        size(X, 1) == length(tt) || error("trajectory $r: $(size(X, 1)) rows for $(length(tt)) times")
        size(X, 2) == n || error("trajectory $r has $(size(X, 2)) species, expected $n")
        target = fill(NaN, length(tt), n)
        first_log = fill(NaN, n)
        for i in observed_list, m in eachindex(tt)
            value = Float64(X[m, i])
            (isfinite(value) && (!lognormal || value > 0)) || continue
            target[m, i] = lognormal ? log(value) : value
            counts[i] += 1
            total += 1
        end
        for i in observed_list
            for m in eachindex(tt)
                value = Float64(X[m, i])
                if isfinite(value) && value > 0
                    first_log[i] = log(value)
                    break
                end
            end
        end
        push!(data, TrajectoryData(tt, target, first_log))
    end
    default_lower, default_upper = default_bounds(model.weak.quotient)
    LSProblem(model, data, observed_list, mask, lognormal,
        isnothing(lower) ? default_lower : Float64.(lower), isnothing(upper) ? default_upper : Float64.(upper),
        -Float64(z_bound), Float64(z_bound), options, total, counts)
end

# ------------------------------------------------------------------ per-trajectory workspace
mutable struct TrajectoryWork
    rhs::RHSWork
    y::Vector{Float64}
    fy::Vector{Float64}
    ynew::Vector{Float64}
    yhat::Vector{Float64}
    base::Vector{Float64}
    Z::Matrix{Float64}
    K::Matrix{Float64}
    Fz::Vector{Float64}
    dZ::Vector{Float64}
    Jy::Matrix{Float64}
    Ju::Matrix{Float64}
    W::Matrix{Float64}
    piv::Vector{Int}
    S::Matrix{Float64}
    Snew::Matrix{Float64}
    KS::Array{Float64,3}
    RS::Matrix{Float64}
    H::Matrix{Float64}
    g::Vector{Float64}
    rss::Float64
    rss_species::Vector{Float64}
    ok::Bool
    steps::Int
    rejected::Int
    newton_failures::Int
    h_initial::Float64
    message::String
    collect::Bool
    residuals::Vector{Float64}
    rows::Vector{Vector{Float64}}
    states::Matrix{Float64}
    record_steps::Bool
    step_log::Vector{Tuple{Float64,Bool}}
    replay::Union{Nothing,Vector{Tuple{Float64,Bool}}}
    store_rows::Bool
    jacobian_rows::Array{Float64,3}   # (P + n) x n x M: residual sensitivities (acceleration only)
end

function TrajectoryWork(L::LogModel, M::Int)
    n, P = L.n, L.P
    C = P + n
    TrajectoryWork(RHSWork(L), zeros(n), zeros(n), zeros(n), zeros(n), zeros(n), zeros(n, SDIRK_STAGES),
        zeros(n, SDIRK_STAGES), zeros(n), zeros(n), zeros(n, n), zeros(n, P), zeros(n, n), zeros(Int, n),
        zeros(n, C), zeros(n, C), zeros(n, C, SDIRK_STAGES), zeros(n, C), zeros(C, C), zeros(C), 0.0, zeros(n),
        true, 0, 0, 0, NaN, "", false, Float64[], Vector{Float64}[], zeros(M, n), false,
        Tuple{Float64,Bool}[], nothing, false, zeros(0, 0, 0))
end

workspaces(problem::LSProblem) = [TrajectoryWork(problem.model, length(d.times)) for d in problem.data]

@inline function error_scale(options::IntegratorOptions, a::Float64, b::Float64)
    options.atol + options.rtol * max(abs(a), abs(b))
end

"""
Solve the stage equations of one SDIRK step of size `h` from `w.y`; with `sens`, also the
stage sensitivities.  Returns `(ok, err)`, `err` the scaled RMS of the embedded error.
"""
function sdirk_step!(w::TrajectoryWork, L::LogModel, pc::ParamCache, h::Float64, options::IntegratorOptions, sens::Bool)
    n, P = L.n, L.P
    C = P + n
    hg = h * SDIRK_GAMMA
    @inbounds for i in 1:SDIRK_STAGES
        for k in 1:n
            acc = w.y[k]
            for j in 1:(i - 1)
                acc += h * SDIRK_A[i, j] * w.K[k, j]
            end
            w.base[k] = acc
            w.Z[k, i] = acc + hg * (i == 1 ? w.fy[k] : w.K[k, i - 1])
        end
        converged = false
        previous = Inf
        for iteration in 1:options.newton_iterations
            Zi = view(w.Z, :, i)
            rhs!(w.Fz, w.Jy, w.Ju, L, w.rhs, pc, Zi, true)
            for a in 1:n, b in 1:n
                w.W[a, b] = (a == b ? 1.0 : 0.0) - hg * w.Jy[a, b]
            end
            lu_small!(w.W, w.piv, n) || return false, Inf
            for k in 1:n
                w.dZ[k] = -(w.Z[k, i] - w.base[k] - hg * w.Fz[k])
            end
            lu_solve!(w.W, w.piv, w.dZ, 0, n)
            scaled = 0.0
            tiny = true
            for k in 1:n
                w.Z[k, i] += w.dZ[k]
                isfinite(w.Z[k, i]) || return false, Inf
                scaled = max(scaled, abs(w.dZ[k]) / error_scale(options, w.Z[k, i], w.y[k]))
                abs(w.dZ[k]) <= 8 * eps(Float64) * max(1.0, abs(w.Z[k, i])) || (tiny = false)
            end
            if scaled <= 1e-3 || tiny
                converged = true
                break
            end
            iteration > 2 && scaled > previous && return false, Inf
            previous = scaled
        end
        converged || return false, Inf
        Zi = view(w.Z, :, i)
        rhs!(w.Fz, w.Jy, w.Ju, L, w.rhs, pc, Zi, sens)
        for k in 1:n
            w.K[k, i] = w.Fz[k]
            isfinite(w.Fz[k]) || return false, Inf
        end
        sens || continue
        for a in 1:n, b in 1:n
            w.W[a, b] = (a == b ? 1.0 : 0.0) - hg * w.Jy[a, b]
        end
        lu_small!(w.W, w.piv, n) || return false, Inf
        for c in 1:C, k in 1:n
            acc = w.S[k, c]
            for j in 1:(i - 1)
                acc += h * SDIRK_A[i, j] * w.KS[k, c, j]
            end
            c <= P && (acc += hg * w.Ju[k, c])
            w.RS[k, c] = acc
        end
        for c in 1:C
            lu_solve!(w.W, w.piv, w.RS, c, n)
        end
        for c in 1:C, k in 1:n
            acc = c <= P ? w.Ju[k, c] : 0.0
            for j in 1:n
                acc += w.Jy[k, j] * w.RS[j, c]
            end
            w.KS[k, c, i] = acc
        end
    end
    err = 0.0
    @inbounds for k in 1:n
        acc = 0.0
        acc_hat = 0.0
        for i in 1:SDIRK_STAGES
            acc += SDIRK_B[i] * w.K[k, i]
            acc_hat += SDIRK_BHAT[i] * w.K[k, i]
        end
        w.ynew[k] = w.y[k] + h * acc
        w.yhat[k] = w.y[k] + h * acc_hat
        isfinite(w.ynew[k]) || return false, Inf
        err += ((w.ynew[k] - w.yhat[k]) / error_scale(options, w.y[k], w.ynew[k]))^2
    end
    if sens
        @inbounds for c in 1:C, k in 1:n
            acc = 0.0
            for i in 1:SDIRK_STAGES
                acc += SDIRK_B[i] * w.KS[k, c, i]
            end
            w.Snew[k, c] = w.S[k, c] + h * acc
        end
    end
    true, sqrt(err / n)
end

"""Hairer-Wanner starting step from `w.y` (with `w.fy = F(y)` set)."""
function initial_step(w::TrajectoryWork, L::LogModel, pc::ParamCache, span::Float64, options::IntegratorOptions)
    n = L.n
    d0 = sqrt(sum((w.y[k] / error_scale(options, w.y[k], w.y[k]))^2 for k in 1:n) / n)
    d1 = sqrt(sum((w.fy[k] / error_scale(options, w.y[k], w.y[k]))^2 for k in 1:n) / n)
    h0 = (d0 < 1e-5 || d1 < 1e-5) ? 1e-6 : 0.01 * d0 / d1
    h0 = min(h0, span)
    probe = w.y .+ h0 .* w.fy
    f1 = similar(w.fy)
    rhs!(f1, w.Jy, w.Ju, L, w.rhs, pc, probe, false)
    d2 = sqrt(sum(((f1[k] - w.fy[k]) / error_scale(options, w.y[k], w.y[k]))^2 for k in 1:n) / n) / h0
    h1 = max(d1, d2) <= 1e-15 ? max(1e-6, 1e-3 * h0) : (0.01 / max(d1, d2))^(1 / 5)
    min(100 * h0, h1, span)
end

"""Record the observation at row `m` (residuals, normal equations, stored rows)."""
function observe!(w::TrajectoryWork, problem::LSProblem, data::TrajectoryData, m::Int, sens::Bool)
    n, P = problem.model.n, problem.model.P
    C = P + n
    S, H, g = w.S, w.H, w.g
    @inbounds for k in 1:n
        w.states[m, k] = w.y[k]
    end
    @inbounds for i in problem.observed
        target = data.target[m, i]
        isfinite(target) || continue
        scale = problem.lognormal ? 1.0 : exp(w.y[i])
        e = problem.lognormal ? w.y[i] - target : scale - target
        w.rss += e * e
        w.rss_species[i] += e * e
        if w.collect
            push!(w.residuals, e)
            push!(w.rows, scale .* view(S, i, :))
        end
        sens || continue
        if w.store_rows
            for c in 1:C
                w.jacobian_rows[c, i, m] = scale * S[i, c]
            end
        end
        for b in 1:C
            sb = scale * S[i, b]
            sb == 0 && continue
            g[b] += sb * e
            sb *= scale
            for a in 1:b
                H[a, b] += S[i, a] * sb
            end
        end
    end
    nothing
end

"""
Integrate trajectory `data` from the log state `z` with parameters `pc`.  Sets `w.rss`
(and, with `sens`, `w.H`, `w.g`); `w.ok = false` on failure.
"""
function integrate!(w::TrajectoryWork, problem::LSProblem, pc::ParamCache, data::TrajectoryData,
        z::AbstractVector{Float64}, sens::Bool)
    L = problem.model
    options = problem.options
    n, P = L.n, L.P
    C = P + n
    w.ok = true
    w.message = ""
    w.rss = 0.0
    fill!(w.rss_species, 0.0)
    w.steps = 0
    w.rejected = 0
    w.newton_failures = 0
    if w.collect
        empty!(w.residuals)
        empty!(w.rows)
    end
    w.record_steps && empty!(w.step_log)
    replay = w.replay
    replayed = 0
    copyto!(w.y, z)
    if sens
        fill!(w.H, 0.0)
        fill!(w.g, 0.0)
        fill!(w.S, 0.0)
        for k in 1:n
            w.S[k, P + k] = 1.0
        end
    end
    times = data.times
    observe!(w, problem, data, 1, sens)
    rhs!(w.fy, w.Jy, w.Ju, L, w.rhs, pc, w.y, false)
    if !all(isfinite, w.fy)
        w.ok = false
        w.message = "non-finite right-hand side at the initial state"
        return w
    end
    span = times[end] - times[1]
    h = initial_step(w, L, pc, span, options)
    w.h_initial = h
    t = times[1]
    for m in 2:length(times)
        target = times[m]
        while t < target
            if replay !== nothing
                replayed += 1
                if replayed > length(replay)
                    w.ok = false
                    w.message = "replayed step sequence is too short"
                    return w
                end
                hstep, clipped = replay[replayed]
                ok, _ = sdirk_step!(w, L, pc, hstep, options, sens)
                if !ok
                    w.ok = false
                    w.message = "Newton failure in a replayed step"
                    return w
                end
                w.steps += 1
                t = clipped ? target : t + hstep
                copyto!(w.y, w.ynew)
                @inbounds for k in 1:n
                    w.fy[k] = w.K[k, SDIRK_STAGES]
                end
                sens && copyto!(w.S, w.Snew)
                continue
            end
            remaining = target - t
            clipped = h * 1.05 >= remaining
            hstep = clipped ? remaining : h
            if hstep <= 1e-13 * max(1.0, abs(target)) || w.steps + w.rejected >= options.max_steps
                w.ok = false
                w.message = hstep <= 1e-13 * max(1.0, abs(target)) ? "step size underflow at t = $t" :
                    "more than $(options.max_steps) steps"
                return w
            end
            ok, err = sdirk_step!(w, L, pc, hstep, options, sens)
            if !ok
                w.newton_failures += 1
                w.rejected += 1
                h = hstep / 4
                continue
            end
            factor = err == 0 ? 5.0 : min(5.0, max(0.2, 0.9 * err^(-1 / 4)))
            if err <= 1.0
                w.steps += 1
                w.record_steps && push!(w.step_log, (hstep, clipped))
                t = clipped ? target : t + hstep
                copyto!(w.y, w.ynew)
                @inbounds for k in 1:n
                    w.fy[k] = w.K[k, SDIRK_STAGES]
                end
                sens && copyto!(w.S, w.Snew)
                h = clipped ? max(factor * hstep, h) : factor * hstep
            else
                w.rejected += 1
                h = min(factor, 1.0) * hstep
            end
        end
        observe!(w, problem, data, m, sens)
    end
    if sens
        @inbounds for b in 1:C, a in 1:(b - 1)
            w.H[b, a] = w.H[a, b]
        end
    end
    w
end

"""
Evaluate the objective at `(u, Z)` (`Z` is `n x R`); with `sens`, the per-trajectory normal
equations are left in `works`.  Returns `rss` (`Inf` if any trajectory failed).
"""
function evaluate!(works::Vector{TrajectoryWork}, problem::LSProblem, u::AbstractVector{Float64},
        Z::AbstractMatrix{Float64}; sens::Bool, threaded::Bool=true)
    pc = ParamCache(problem.model, u)
    R = trajectory_count(problem)
    if threaded && Threads.nthreads() > 1 && R > 1
        Threads.@threads for r in 1:R
            integrate!(works[r], problem, pc, problem.data[r], view(Z, :, r), sens)
        end
    else
        for r in 1:R
            integrate!(works[r], problem, pc, problem.data[r], view(Z, :, r), sens)
        end
    end
    all(w -> w.ok, works) || return Inf
    rss = sum(w.rss for w in works)
    isfinite(rss) ? rss : Inf
end

"""Simulated log states at the observation times of every trajectory (rows: times)."""
function simulate(problem::LSProblem, u::AbstractVector{Float64}, Z::AbstractMatrix{Float64}; sens::Bool=false)
    works = workspaces(problem)
    evaluate!(works, problem, u, Z; sens=sens)
    [w.ok ? copy(w.states) : fill(NaN, size(w.states)) for w in works], works
end

# ------------------------------------------------------------------ arrowhead normal equations
struct Blocks
    Huu::Matrix{Float64}
    gu::Vector{Float64}
    Huz::Vector{Matrix{Float64}}
    Hzz::Vector{Matrix{Float64}}
    gz::Vector{Vector{Float64}}
end

function Blocks(works::Vector{TrajectoryWork}, P::Int, n::Int)
    Huu = zeros(P, P)
    gu = zeros(P)
    Huz = Matrix{Float64}[]
    Hzz = Matrix{Float64}[]
    gz = Vector{Float64}[]
    for w in works
        Huu .+= view(w.H, 1:P, 1:P)
        gu .+= view(w.g, 1:P)
        push!(Huz, w.H[1:P, (P + 1):(P + n)])
        push!(Hzz, w.H[(P + 1):(P + n), (P + 1):(P + n)])
        push!(gz, w.g[(P + 1):(P + n)])
    end
    Blocks(Symmetric(Huu) |> Matrix, gu, Huz, Hzz, gz)
end

"""Whether every entry of the normal equations is finite."""
function finite_blocks(B::Blocks)
    all(isfinite, B.Huu) && all(isfinite, B.gu) && all(M -> all(isfinite, M), B.Huz) &&
        all(M -> all(isfinite, M), B.Hzz) && all(v -> all(isfinite, v), B.gz)
end

"""Pseudo-inverse of a symmetric matrix with eigenvalues below `rtol * max` set to zero."""
function pinv_symmetric(A::AbstractMatrix; rtol::Float64=1e-12)
    values, vectors = eigen(Symmetric(Matrix(A)))
    top = maximum(abs, values; init=0.0)
    top > 0 || return zeros(size(A))
    inverse = [abs(v) > rtol * top ? 1 / v : 0.0 for v in values]
    Symmetric(vectors * Diagonal(inverse) * vectors') |> Matrix
end

"""Inverse of an SPD matrix by Cholesky, or its pseudo-inverse when not positive definite."""
function spd_or_pinv(A::AbstractMatrix)
    F = cholesky(Symmetric(A); check=false)
    issuccess(F) ? inv(F) : pinv_symmetric(A)
end

"""
Solve `(H + mu D) delta = -g` for the arrowhead matrix `H`, with the coordinates in
`frozen_u` / `frozen_z` held fixed.  `pseudo = true` uses pseudo-inverses (for `mu = 0`).
Returns `(delta_u, delta_z)`.
"""
function schur_solve(B::Blocks, Du::Vector{Float64}, Dz::Matrix{Float64}, mu::Float64,
        frozen_u::AbstractVector{Bool}, frozen_z::AbstractMatrix{Bool}; pseudo::Bool=false)
    P = length(B.gu)
    R = length(B.Hzz)
    n = R == 0 ? 0 : size(B.Hzz[1], 1)
    S = copy(B.Huu)
    b = copy(B.gu)
    for a in 1:P
        S[a, a] += mu * Du[a]
    end
    inverses = Vector{Matrix{Float64}}(undef, R)
    couplings = Vector{Matrix{Float64}}(undef, R)
    gradients = Vector{Vector{Float64}}(undef, R)
    for r in 1:R
        A = copy(B.Hzz[r])
        Huz = copy(B.Huz[r])
        gz = copy(B.gz[r])
        for k in 1:n
            A[k, k] += mu * Dz[k, r]
        end
        for k in 1:n
            frozen_z[k, r] || continue
            A[k, :] .= 0
            A[:, k] .= 0
            A[k, k] = 1
            Huz[:, k] .= 0
            gz[k] = 0
        end
        for a in 1:P
            frozen_u[a] && (Huz[a, :] .= 0)
        end
        inverse = pseudo ? pinv_symmetric(A) : spd_or_pinv(A)
        T = Huz * inverse
        S .-= T * Huz'
        b .-= T * gz
        inverses[r] = inverse
        couplings[r] = Huz
        gradients[r] = gz
    end
    for a in 1:P
        frozen_u[a] || continue
        S[a, :] .= 0
        S[:, a] .= 0
        S[a, a] = 1
        b[a] = 0
    end
    S = Symmetric(0.5 .* (S .+ S')) |> Matrix
    delta_u = -(pseudo ? pinv_symmetric(S) : spd_or_pinv(S)) * b
    delta_z = zeros(n, R)
    for r in 1:R
        delta_z[:, r] = -inverses[r] * (gradients[r] + couplings[r]' * delta_u)
    end
    delta_u, delta_z
end

"""`g' delta` and `delta' H delta` for the arrowhead blocks."""
function quadratic_terms(B::Blocks, du::AbstractVector, dz::AbstractMatrix)
    linear = dot(B.gu, du)
    quadratic = dot(du, B.Huu * du)
    for r in eachindex(B.Hzz)
        z = view(dz, :, r)
        linear += dot(B.gz[r], z)
        quadratic += 2 * dot(du, B.Huz[r] * z) + dot(z, B.Hzz[r] * z)
    end
    linear, quadratic
end

"""IC-profiled Gauss-Newton matrix `H_uu - sum_r H_uz H_zz^+ H_uz'`."""
function profiled_information(B::Blocks)
    H = copy(B.Huu)
    for r in eachindex(B.Hzz)
        H .-= B.Huz[r] * pinv_symmetric(B.Hzz[r]) * B.Huz[r]'
    end
    Symmetric(0.5 .* (H .+ H')) |> Matrix
end

"""Dense `(P + R n)` Gauss-Newton matrix and gradient (tests only)."""
function dense_system(B::Blocks)
    P = length(B.gu)
    R = length(B.Hzz)
    n = R == 0 ? 0 : size(B.Hzz[1], 1)
    N = P + R * n
    H = zeros(N, N)
    g = zeros(N)
    H[1:P, 1:P] .= B.Huu
    g[1:P] .= B.gu
    for r in 1:R
        range = (P + (r - 1) * n + 1):(P + r * n)
        H[1:P, range] .= B.Huz[r]
        H[range, 1:P] .= B.Huz[r]'
        H[range, range] .= B.Hzz[r]
        g[range] .= B.gz[r]
    end
    H, g
end

# ------------------------------------------------------------------ initial conditions
"""
Initial log states for `u`: observed species at their first observation; each unobserved
species at the quasi-steady state of its own equation with the other species held at
their first observations (bisection on `[z_lower, z_upper]`, three Gauss-Seidel sweeps).
"""
function initial_log_states(problem::LSProblem, u::AbstractVector{Float64})
    L = problem.model
    n = L.n
    pc = ParamCache(L, u)
    w = RHSWork(L)
    F = zeros(n)
    Jy = zeros(n, n)
    Ju = zeros(n, L.P)
    Z = zeros(n, trajectory_count(problem))
    for (r, data) in enumerate(problem.data)
        z = zeros(n)
        for i in 1:n
            if problem.mask[i]
                value = data.first_log[i]
                if !isfinite(value)
                    column = [x for x in data.target[:, i] if isfinite(x)]
                    value = isempty(column) ? 0.0 : (problem.lognormal ? sort(column)[cld(length(column), 2)] :
                        log(max(sort(column)[cld(length(column), 2)], 1e-12)))
                end
                z[i] = clamp(value, problem.z_lower, problem.z_upper)
            else
                z[i] = log(max(exp(pc.scale[i]) / L.gamma[i], 1e-6))
                z[i] = clamp(z[i], problem.z_lower, problem.z_upper)
            end
        end
        for _ in 1:3, j in 1:n
            problem.mask[j] && continue
            lo, hi = problem.z_lower, problem.z_upper
            z[j] = lo
            rhs!(F, Jy, Ju, L, w, pc, z, false)
            f_lo = F[j]
            z[j] = hi
            rhs!(F, Jy, Ju, L, w, pc, z, false)
            f_hi = F[j]
            if f_lo <= 0
                z[j] = lo
            elseif f_hi >= 0
                z[j] = hi
            else
                for _ in 1:80
                    mid = 0.5 * (lo + hi)
                    z[j] = mid
                    rhs!(F, Jy, Ju, L, w, pc, z, false)
                    F[j] > 0 ? (lo = mid) : (hi = mid)
                end
                z[j] = 0.5 * (lo + hi)
            end
        end
        Z[:, r] = z
    end
    Z
end

# ------------------------------------------------------------------ Levenberg-Marquardt
struct LMOptions
    max_iterations::Int
    time_limit::Float64
    decrement_tol::Float64
    relative_tol::Float64
    step_limit::Float64
    mu0::Float64
    scaling::Symbol      # :running_max (More), :current (diag of H), :identity
    update::Symbol       # :nielsen, :delayed (up 2, down 3)
    clip::Symbol         # :scale (whole step), :component
    accelerate::Bool     # geodesic acceleration of the step
    identifiable_tol::Float64   # identifiable decrement over s^2 (every convergence claim)
    flat_tol::Float64           # unobserved species: bound on the gain along flat directions over s^2
    stagnation_tol::Float64     # unobserved species: relative objective decrease of an accepted step ...
    stagnation_steps::Int       # ... over this many consecutive accepted steps
    window_tol::Float64         # unobserved species: objective decrease over s^2 ...
    window_steps::Int           # ... summed over this many accepted steps
end
LMOptions(; max_iterations=500, time_limit=3600.0, decrement_tol=1e-4, relative_tol=1e-12, step_limit=2.0, mu0=1e-3,
    scaling=:identity, update=:nielsen, clip=:scale, accelerate=false, identifiable_tol=5e-2, flat_tol=0.5,
    stagnation_tol=1e-9, stagnation_steps=5, window_tol=0.1, window_steps=25) =
    LMOptions(max_iterations, time_limit, decrement_tol, relative_tol, step_limit, mu0, scaling, update, clip,
        accelerate, identifiable_tol, flat_tol, stagnation_tol, stagnation_steps, window_tol, window_steps)

"""Copy of `options` with some fields replaced."""
function with_options(options::LMOptions; kwargs...)
    values = Dict{Symbol,Any}(name => getfield(options, name) for name in fieldnames(LMOptions))
    merge!(values, Dict{Symbol,Any}(kwargs))
    LMOptions(; values...)
end

function active_sets(problem::LSProblem, u, Z, B::Blocks; fix_u::Bool=false)
    P = length(u)
    R = size(Z, 2)
    n = size(Z, 1)
    frozen_u = [fix_u || (u[a] <= problem.lower[a] + 1e-10 && B.gu[a] > 0) ||
        (u[a] >= problem.upper[a] - 1e-10 && B.gu[a] < 0) for a in 1:P]
    frozen_z = falses(n, R)
    for r in 1:R, k in 1:n
        frozen_z[k, r] = (Z[k, r] <= problem.z_lower + 1e-10 && B.gz[r][k] > 0) ||
            (Z[k, r] >= problem.z_upper - 1e-10 && B.gz[r][k] < 0)
    end
    frozen_u, frozen_z
end

"""Gauss-Newton decrement `g' H^+ g` over the free coordinates, and the free gradient norm."""
function decrement(B::Blocks, frozen_u, frozen_z)
    P = length(B.gu)
    du, dz = schur_solve(B, zeros(P), zeros(size(frozen_z)), 0.0, frozen_u, frozen_z; pseudo=true)
    linear, _ = quadratic_terms(B, du, dz)
    gnorm = 0.0
    for a in 1:P
        frozen_u[a] || (gnorm += B.gu[a]^2)
    end
    for r in eachindex(B.gz), k in eachindex(B.gz[r])
        frozen_z[k, r] || (gnorm += B.gz[r][k]^2)
    end
    max(-linear, 0.0), sqrt(gnorm)
end

"""
Gauss-Newton decrement over the identifiable directions, for data with unobserved species.

A direction is identifiable when its Gauss-Newton information exceeds `s2 / reach^2`, that is,
when the data determine it to a standard error below `reach` log units (`reach` is the longest
step the optimizer takes, and beyond it the quadratic model means nothing: along a direction
with a standard error of 100 log units the decrement `g^2 / lambda` predicts a reduction that
no admissible step attains).  The initial conditions are eliminated first, trajectory by
trajectory, on their identifiable eigenvectors; the Schur complement in `u` is then split the
same way.  Returns `(decrement, flat_gain)`: the decrement on the identifiable directions and
`reach sum |g_k|` over the remaining ones, a first-order bound on what moving `reach` log units
along each of them could still gain.
"""
function identifiable_decrement(B::Blocks, frozen_u, frozen_z, s2::Float64; reach::Float64=2.0)
    P = length(B.gu)
    floor_value = s2 / reach^2
    S = copy(B.Huu)
    b = copy(B.gu)
    total = 0.0
    flat = 0.0
    for r in eachindex(B.Hzz)
        free = [k for k in eachindex(B.gz[r]) if !frozen_z[k, r]]
        isempty(free) && continue
        values, vectors = eigen(Symmetric(B.Hzz[r][free, free]))
        for k in eachindex(values)
            v = view(vectors, :, k)
            slope = dot(v, view(B.gz[r], free))
            if values[k] >= floor_value
                coupling = B.Huz[r][:, free] * v
                S .-= (coupling ./ values[k]) .* coupling'
                b .-= coupling .* (slope / values[k])
                total += slope^2 / values[k]
            else
                flat += reach * abs(slope)
            end
        end
    end
    free_u = findall(!, frozen_u)
    if !isempty(free_u)
        values, vectors = eigen(Symmetric(0.5 .* (S .+ S')[free_u, free_u]))
        for k in eachindex(values)
            slope = dot(view(vectors, :, k), view(b, free_u))
            values[k] >= floor_value ? (total += slope^2 / values[k]) : (flat += reach * abs(slope))
        end
    end
    total, flat
end

"""
Second-order correction of the step `(du, dz)` by geodesic acceleration: `a` solves
`(H + mu D) a = -J' r_vv`, with `r_vv` the second directional derivative of the residuals
along the step (central differences of two integrations).  `base` holds the log states at the
current point.  Returns `(au, az)`, or `nothing` when an integration fails.
"""
function acceleration(problem::LSProblem, works, B::Blocks, base, u, Z, du, dz, Du, Dz, mu, frozen_u, frozen_z; h=0.1)
    P, n = problem.model.P, problem.model.n
    sides = Vector{Matrix{Float64}}[]
    for sign in (1.0, -1.0)
        isfinite(evaluate!(works, problem, u .+ sign * h .* du, Z .+ sign * h .* dz; sens=false)) || return nothing
        push!(sides, [copy(w.states) for w in works])
    end
    shape = problem.lognormal ? identity : exp
    gu = zeros(P)
    gz = [zeros(n) for _ in works]
    @inbounds for (r, w) in enumerate(works)
        target = problem.data[r].target
        for m in axes(target, 1), i in problem.observed
            isfinite(target[m, i]) || continue
            rvv = (shape(sides[1][r][m, i]) - 2 * shape(base[r][m, i]) + shape(sides[2][r][m, i])) / h^2
            for c in 1:P
                gu[c] += w.jacobian_rows[c, i, m] * rvv
            end
            for k in 1:n
                gz[r][k] += w.jacobian_rows[P + k, i, m] * rvv
            end
        end
    end
    (all(isfinite, gu) && all(v -> all(isfinite, v), gz)) || return nothing
    schur_solve(Blocks(B.Huu, gu, B.Huz, B.Hzz, gz), Du, Dz, mu, frozen_u, frozen_z)
end

"""
The surface `c(u) = offset` as a graph over the other coordinates: `constraint(u)` returns
`(c, gradient)`, and `c` is `u[index]` minus a function of the rest, so that `gradient[index] = 1`.
A fit on the surface eliminates `u[index]`.
"""
struct WallSurface{F}
    constraint::F
    index::Int
    offset::Float64
end

onto(::Nothing, u) = u
function onto(wall::WallSurface, u)
    v = copy(u)
    v[wall.index] -= wall.constraint(v)[1] - wall.offset
    v
end

"""Normal equations in the remaining coordinates of the surface (row and column `index` become zero)."""
tangent(B::Blocks, ::Nothing, u) = B
function tangent(B::Blocks, wall::WallSurface, u)
    _, gradient = wall.constraint(u)
    T = Matrix{Float64}(I, length(u), length(u))
    T[wall.index, :] .= .-gradient
    T[wall.index, wall.index] = 0.0
    Blocks(T' * B.Huu * T, T' * B.gu, [T' * M for M in B.Huz], B.Hzz, B.gz)
end

"""
Fit from `(u0, Z0)`.  With `fix_u`, only the initial conditions are fitted (profile at a
fixed `u`); with `wall` (a `WallSurface`), the fit stays on that surface.  `s2` fixes the variance
that scales the convergence tests (default: the residual variance of the current point).
Returns a record.

Convergence: Gauss-Newton decrement `g' H^+ g <= decrement_tol s^2`, identifiable decrement at
most `identifiable_tol s^2`, and nothing left to gain along the other directions (`flat_tol
s^2`).  The last two guard the first: next to a separatrix one
sensitivity can reach 1e16, the relative cutoff of the pseudo-inverse then discards every other
direction, and the first test alone passes far from a minimum.  With unobserved species the
first test is replaced, because it never passes when initial conditions of an unobserved fast
species are not determined: the identifiable decrement must be small, and either nothing is
left to gain along the remaining directions (`flat_tol`), or the objective is stagnant
(`stagnation_tol` per step, or `window_tol s^2` over `window_steps` accepted steps).  The raw
gradient norm and the full decrement are recorded in every case.
"""
function fit_start(problem::LSProblem, u0::AbstractVector{Float64}, Z0::AbstractMatrix{Float64};
        options::LMOptions=LMOptions(), fix_u::Bool=false, works=workspaces(problem), trace::Bool=false,
        wall::Union{Nothing,WallSurface}=nothing, s2::Union{Nothing,Float64}=nothing)
    started = time()
    isnothing(wall) || !options.accelerate || throw(ArgumentError("geodesic acceleration is not available on a wall"))
    L = problem.model
    P, n = L.P, L.n
    R = trajectory_count(problem)
    u = onto(wall, clamp.(Float64.(u0), problem.lower, problem.upper))
    Z = clamp.(Float64.(Z0), problem.z_lower, problem.z_upper)
    hidden = !all(problem.mask)
    for (w, data) in zip(works, problem.data)
        w.store_rows = options.accelerate
        if options.accelerate && size(w.jacobian_rows) != (P + n, n, length(data.times))
            w.jacobian_rows = zeros(P + n, n, length(data.times))
        end
    end
    rss = evaluate!(works, problem, u, Z; sens=true)
    evaluations = 1
    jacobians = 1
    record = Dict{String,Any}("initial_rss" => rss)
    B = tangent(Blocks(works, P, n), wall, u)
    if !isfinite(rss) || !finite_blocks(B)
        failed = [w.message for w in works if !w.ok]
        return failed_record(u, Z, isempty(failed) ? "non-finite sensitivities at the start" :
            "integration failed at the start: " * first(failed), time() - started)
    end
    base = options.accelerate ? [copy(w.states) for w in works] : Matrix{Float64}[]
    Du = [max(B.Huu[a, a], 1e-30) for a in 1:P]
    Dz = zeros(n, R)
    for r in 1:R, k in 1:n
        Dz[k, r] = max(B.Hzz[r][k, k], 1e-30)
    end
    floor_value = 1e-10 * max(maximum(Du), maximum(Dz))
    mu = options.mu0
    nu = 2.0
    iterations = 0
    accepted = 0
    converged = false
    message = "maximum iterations"
    delta = Inf
    gnorm = Inf
    last_reduction = Inf
    identifiable, flat_gain = NaN, NaN
    stagnant = 0
    reductions = Float64[]
    sensitivity_rejections = 0
    accelerated = 0
    history = Dict{String,Any}[]
    while true
        frozen_u, frozen_z = active_sets(problem, u, Z, B; fix_u=fix_u)
        isnothing(wall) || (frozen_u[wall.index] = true)
        delta, gnorm = decrement(B, frozen_u, frozen_z)
        variance = isnothing(s2) ? rss / dof(problem) : s2
        small = delta <= options.decrement_tol * variance || delta <= options.relative_tol * max(0.5 * rss, 1e-300)
        if small || hidden
            identifiable, flat_gain = identifiable_decrement(B, frozen_u, frozen_z, variance; reach=options.step_limit)
            settled = identifiable <= max(options.identifiable_tol * variance, options.relative_tol * 0.5 * rss)
            if small && settled && flat_gain <= options.flat_tol * max(variance, options.relative_tol * 0.5 * rss)
                converged = true
                message = "Gauss-Newton decrement below tolerance"
                break
            elseif hidden && settled
                reason = flat_gain <= options.flat_tol * variance ? "flat directions exhausted" :
                    stagnant >= options.stagnation_steps ? "objective stagnant" :
                    (length(reductions) >= options.window_steps &&
                     sum(last(reductions, options.window_steps)) <= options.window_tol * variance) ? "objective stagnant over a window" : ""
                if !isempty(reason)
                    converged = true
                    message = "identifiable decrement below tolerance (unobserved species), " * reason
                    break
                end
            end
        end
        if iterations >= options.max_iterations
            message = "maximum iterations"
            break
        end
        if time() - started > options.time_limit
            message = "time limit"
            break
        end
        if mu > 1e20
            message = "damping diverged (no acceptable step)"
            break
        end
        iterations += 1
        for a in 1:P
            Du[a] = options.scaling === :identity ? 1.0 : options.scaling === :current ?
                max(B.Huu[a, a], floor_value) : max(Du[a], B.Huu[a, a], floor_value)
        end
        for r in 1:R, k in 1:n
            Dz[k, r] = options.scaling === :identity ? 1.0 : options.scaling === :current ?
                max(B.Hzz[r][k, k], floor_value) : max(Dz[k, r], B.Hzz[r][k, k], floor_value)
        end
        du, dz = schur_solve(B, Du, Dz, mu, frozen_u, frozen_z)
        largest = max(maximum(abs, du; init=0.0), maximum(abs, dz; init=0.0))
        if largest > options.step_limit
            if options.clip === :component
                clamp!(du, -options.step_limit, options.step_limit)
                clamp!(dz, -options.step_limit, options.step_limit)
            else
                du .*= options.step_limit / largest
                dz .*= options.step_limit / largest
            end
        end
        u_trial = clamp.(u .+ du, problem.lower, problem.upper)
        Z_trial = clamp.(Z .+ dz, problem.z_lower, problem.z_upper)
        du_eff = u_trial .- u
        isnothing(wall) || (du_eff[wall.index] = 0.0)
        dz_eff = Z_trial .- Z
        linear, quadratic = quadratic_terms(B, du_eff, dz_eff)
        predicted = -(linear + 0.5 * quadratic)
        u_trial = onto(wall, u_trial)
        if options.accelerate
            correction = acceleration(problem, works, B, base, u, Z, du_eff, dz_eff, Du, Dz, mu, frozen_u, frozen_z)
            evaluations += 2
            if !isnothing(correction)
                au, az = correction
                size_step = sqrt(sum(abs2, du_eff) + sum(abs2, dz_eff))
                size_correction = sqrt(sum(abs2, au) + sum(abs2, az))
                if size_correction <= 0.75 * size_step
                    u_trial = clamp.(u .+ du_eff .+ 0.5 .* au, problem.lower, problem.upper)
                    Z_trial = clamp.(Z .+ dz_eff .+ 0.5 .* az, problem.z_lower, problem.z_upper)
                    accelerated += 1
                end
            end
        end
        rss_trial = evaluate!(works, problem, u_trial, Z_trial; sens=false)
        evaluations += 1
        actual = 0.5 * (rss - rss_trial)
        rho = (isfinite(rss_trial) && predicted > 0) ? actual / predicted : -Inf
        if trace
            P_free = count(!, frozen_u)
            largest_index = argmax(abs.(vcat(du_eff, vec(dz_eff))))
            push!(history, Dict{String,Any}("iteration" => iterations, "rss" => rss, "rss_trial" => rss_trial,
                "predicted" => predicted, "rho" => rho, "mu" => mu, "decrement" => delta,
                "step_inf" => maximum(abs, vcat(du_eff, vec(dz_eff))), "largest_index" => largest_index,
                "step_u_inf" => maximum(abs, du_eff; init=0.0), "free_u" => P_free))
        end
        acceptable = rho > 1e-4
        if acceptable
            rss_new = evaluate!(works, problem, u_trial, Z_trial; sens=true)
            jacobians += 1
            evaluations += 1
            B_new = tangent(Blocks(works, P, n), wall, u_trial)
            if isfinite(rss_new) && finite_blocks(B_new)
                last_reduction = 0.5 * (rss - rss_new)
                push!(reductions, last_reduction)
                stagnant = last_reduction <= options.stagnation_tol * max(0.5 * rss, 1e-300) ? stagnant + 1 : 0
                u, Z, rss, B = u_trial, Z_trial, rss_new, B_new
                options.accelerate && (base = [copy(w.states) for w in works])
                accepted += 1
                mu *= options.update === :delayed ? 1 / 3 : max(1 / 3, 1 - (2rho - 1)^3)
                nu = 2.0
            else
                # sensitivities overflow at the trial point (an initial condition on a separatrix):
                # treat it as a rejected step and stay at the last point with usable derivatives
                acceptable = false
                sensitivity_rejections += 1
                options.accelerate && evaluate!(works, problem, u, Z; sens=true)  # restore the Jacobian rows
            end
        end
        if !acceptable
            mu *= options.update === :delayed ? 2.0 : nu
            nu *= 2
        end
    end
    record["finite"] = true
    record["converged"] = converged
    record["message"] = message
    record["u"] = u
    record["Z"] = Z
    record["rss"] = rss
    record["objective"] = 0.5 * rss
    record["decrement"] = delta
    record["decrement_over_s2"] = delta / (rss / dof(problem))
    record["gradient_norm"] = gnorm
    record["identifiable_decrement_over_s2"] = identifiable / (rss / dof(problem))
    record["flat_gain_over_s2"] = flat_gain / (rss / dof(problem))
    record["stagnant_steps"] = stagnant
    record["sensitivity_rejections"] = sensitivity_rejections
    record["accelerated_steps"] = accelerated
    record["iterations"] = iterations
    record["accepted_steps"] = accepted
    record["evaluations"] = evaluations
    record["jacobian_evaluations"] = jacobians
    record["final_mu"] = mu
    record["last_reduction"] = last_reduction
    record["at_bounds"] = [a - 1 for a in 1:P if u[a] <= problem.lower[a] + 1e-10 || u[a] >= problem.upper[a] - 1e-10]
    record["ic_at_bounds"] = count(z -> z <= problem.z_lower + 1e-10 || z >= problem.z_upper - 1e-10, Z)
    record["steps_per_trajectory"] = [w.steps for w in works]
    record["rejected_per_trajectory"] = [w.rejected for w in works]
    trace && (record["trace"] = history)
    record["seconds"] = time() - started
    record
end

"""Record of a pass that produced no estimate; `message` says why."""
function failed_record(u, Z, message::AbstractString, seconds::Real)
    Dict{String,Any}("finite" => false, "converged" => false, "message" => String(message), "u" => Float64.(u),
        "Z" => Float64.(Z), "objective" => Inf, "rss" => Inf, "seconds" => Float64(seconds), "iterations" => 0)
end

"""Damping passes by name: `(scaling, clip, accelerate)`."""
const PASSES = Dict{Symbol,Tuple{Symbol,Symbol,Bool}}(
    :running_max => (:running_max, :scale, false),
    :running_max_component => (:running_max, :component, false),
    :running_max_accelerated => (:running_max, :component, true),
    :identity => (:identity, :scale, false),
)

"""
Fit one start once per pass in `dampings` (names of `PASSES`, each from the same `(u0, Z0)`)
and keep the best: converged before unconverged, then the lowest objective.  No damping
dominates: on EMT the More scaling stalls in curved valleys that `mu I` follows, and on
Mixed-2 `mu I` ends in local minima that the More scaling avoids; with the step clipped
coordinate by coordinate the More scaling reaches minima on EMT that the other two miss.  An
error inside a pass (for instance a linear algebra failure) is recorded as that pass's
failure and does not stop the others.  The returned record is the chosen pass, with
`passes` summarizing all of them and `seconds` their total.
"""
function fit_start_passes(problem::LSProblem, u0::AbstractVector{Float64}, Z0::AbstractMatrix{Float64};
        options::LMOptions=LMOptions(), dampings=(:running_max, :identity), works=workspaces(problem))
    records = Dict{String,Any}[]
    for damping in dampings
        push!(records, guarded_pass(problem, u0, Z0, damping; options=options, works=works))
    end
    rank(record) = (get(record, "finite", false) ? 0 : 2) + (get(record, "converged", false) ? 0 : 1)
    best = argmin([(rank(record), get(record, "objective", Inf)) for record in records])
    chosen = copy(records[best])
    chosen["passes"] = [Dict{String,Any}("damping" => record["damping"], "objective" => record["objective"],
        "converged" => record["converged"], "iterations" => record["iterations"], "message" => record["message"],
        "seconds" => record["seconds"]) for record in records]
    chosen["seconds"] = sum(record["seconds"] for record in records)
    chosen
end

"""`fit_start` for one pass of `PASSES`; an error becomes a failed record."""
function guarded_pass(problem::LSProblem, u0, Z0, pass::Symbol; options::LMOptions=LMOptions(),
        works=workspaces(problem), kwargs...)
    scaling, clip, accelerate = PASSES[pass]
    started = time()
    record = try
        fit_start(problem, u0, Z0; options=with_options(options; scaling=scaling, clip=clip, accelerate=accelerate),
            works=works, kwargs...)
    catch error_value
        error_value isa InterruptException && rethrow()
        failure = failed_record(u0, Z0, "error: " * first(sprint(showerror, error_value), 300), time() - started)
        failure["error"] = failure["message"]
        failure
    end
    record["damping"] = String(pass)
    record
end

"""
Race of several starts.  Every `(start, pass)` runs `screen` iterations; the `keep` lowest
objectives (one per distinct end point) continue with their own pass to
`options.max_iterations`; the lowest of these is then polished with the other passes for
`polish` iterations each.  Returns one record per start (its lowest end point), each with the
list of its passes, and the total number of iterations.  Nothing here uses the truth.
"""
function fit_race(problem::LSProblem, points; options::LMOptions=LMOptions(), passes=(:identity, :running_max_accelerated),
        screen::Int=100, keep::Int=4, polish::Int=300, works=workspaces(problem))
    runs = Dict{String,Any}[]
    note(record, stage) = Dict{String,Any}("stage" => stage, "damping" => record["damping"], "objective" => record["objective"],
        "converged" => record["converged"], "iterations" => record["iterations"], "message" => record["message"],
        "seconds" => record["seconds"])
    for (k, (u0, Z0)) in enumerate(points), pass in passes
        record = guarded_pass(problem, u0, Z0, pass; options=with_options(options; max_iterations=screen), works=works)
        push!(runs, Dict{String,Any}("start" => k, "pass" => pass, "record" => record, "log" => [note(record, "screen")]))
    end
    function advance!(run, pass, iterations, stage)
        previous = run["record"]
        record = guarded_pass(problem, previous["u"], previous["Z"], pass;
            options=with_options(options; max_iterations=iterations), works=works)
        push!(run["log"], note(record, stage))
        better = record["objective"] < previous["objective"] ||
            (record["converged"] && !previous["converged"] && record["objective"] <= previous["objective"] * (1 + 1e-9))
        better && (run["record"] = record)
        nothing
    end
    finite = sort([run for run in runs if isfinite(run["record"]["objective"])]; by=run -> run["record"]["objective"])
    kept = Dict{String,Any}[]
    for run in finite
        length(kept) >= keep && break
        any(abs(run["record"]["objective"] - other["record"]["objective"]) <= 1e-7 * other["record"]["objective"]
            for other in kept if other["record"]["converged"]) && continue
        push!(kept, run)
    end
    for run in kept
        run["record"]["converged"] || advance!(run, run["pass"], max(options.max_iterations - screen, 0), "continue")
    end
    if !isempty(kept)
        best = kept[argmin([run["record"]["objective"] for run in kept])]
        for pass in passes
            (best["record"]["converged"] && Symbol(best["record"]["damping"]) == pass) && continue
            advance!(best, pass, polish, "polish")
        end
    end
    records = Dict{String,Any}[]
    for k in eachindex(points)
        mine = [run for run in runs if run["start"] == k]
        chosen = mine[argmin([(isfinite(run["record"]["objective"]) ? 0 : 1, run["record"]["objective"]) for run in mine])]
        record = copy(chosen["record"])
        record["passes"] = reduce(vcat, [run["log"] for run in mine])
        record["seconds"] = sum(item["seconds"] for item in record["passes"])
        record["iterations"] = sum(item["iterations"] for item in record["passes"])
        record["raced_to_end"] = any(run in kept for run in mine)
        push!(records, record)
    end
    records
end

# ------------------------------------------------------------------ profile at a wall
"""
Constrained minimum of the residual sum of squares on the wall `c(u) = 0`, with the initial
conditions free.  `constraint(u)` returns `(c, gradient)`; `c` is the logarithm of a threshold
minus a function of the other coordinates (`walls.jl`), so the wall is a graph and the fit
eliminates the threshold `u[index]` (`WallSurface`): every iterate is on the wall.  Three paths
are run and the lowest is kept:

- `wald`: one fit from the minimizer on the wall of the quadratic model at the estimate (initial
  conditions included), steps cut at `options.step_limit` per coordinate;
- `homotopy`: the fits on `c(u) = c(u_hat) (1 - k / steps)`, `k = 1..steps`, each from the last one
  (`stage` iterations each, the last `options.max_iterations`);
- `jump`: one fit from the estimate with the threshold moved onto the wall.

`path_limit` bounds the seconds of each path.  Returns a record with `rss`, `value` (`c` at the
end point), `u`, `Z`, `converged`, and the path records.
"""
function wall_minimum(problem::LSProblem, u::AbstractVector{Float64}, Z::AbstractMatrix{Float64}, constraint, index::Int;
        s2::Float64, options::LMOptions=LMOptions(max_iterations=200), steps::Int=8, stage::Int=15,
        path_limit::Float64=Inf, works=workspaces(problem))
    start, gradient = constraint(u)
    paths = Dict{String,Any}[]
    for (name, offsets) in (("wald", [0.0]), ("homotopy", [start * (1 - k / steps) for k in 1:steps]), ("jump", [0.0]))
        started = time()
        point, states = copy(u), copy(Z)
        name == "wald" && quadratic_wall_point!(point, states, problem, u, Z, start, gradient, options.step_limit, works)
        record = failed_record(point, states, "not run", 0.0)
        trace = Dict{String,Any}[]
        iterations = 0
        for (k, offset) in enumerate(offsets)
            final = k == length(offsets)
            remaining = path_limit - (time() - started)
            # out of time on the way: the last fit is still evaluated on the wall
            limit = final ? max(remaining, 1.0) : remaining / (length(offsets) - k + 1)
            limit <= 0 && continue
            record = guarded_pass(problem, point, states, :identity; works=works, s2=s2,
                options=with_options(options; time_limit=min(options.time_limit, limit),
                    max_iterations=final ? options.max_iterations : stage),
                wall=WallSurface(constraint, index, offset))
            iterations += record["iterations"]
            push!(trace, Dict{String,Any}("offset" => offset, "rss" => record["rss"], "converged" => record["converged"]))
            record["finite"] || continue        # keep the last usable point and try the next surface from there
            point, states = record["u"], record["Z"]
        end
        push!(paths, Dict{String,Any}("path" => name, "rss" => record["rss"], "value" => constraint(record["u"])[1],
            "on_wall" => record["finite"] && abs(constraint(record["u"])[1]) <= 1e-8,
            "converged" => record["finite"] && record["converged"], "iterations" => iterations,
            "message" => record["message"], "seconds" => time() - started, "u" => record["u"], "Z" => record["Z"],
            "trace" => trace))
    end
    reached = [path for path in paths if path["on_wall"] && isfinite(path["rss"])]
    isempty(reached) && return Dict{String,Any}("rss" => Inf, "value" => start, "converged" => false, "path" => "none",
        "paths" => paths, "u" => copy(u), "Z" => copy(Z))
    best = copy(reached[argmin([path["rss"] for path in reached])])
    best["paths"] = paths
    best
end

"""Move `(point, states)` from the estimate to the minimizer of the quadratic model on `c + gradient' du = 0`."""
function quadratic_wall_point!(point, states, problem::LSProblem, u, Z, value, gradient, limit, works)
    isfinite(evaluate!(works, problem, u, Z; sens=true)) || return nothing
    B = Blocks(works, problem.model.P, problem.model.n)
    finite_blocks(B) || return nothing
    C = restricted_inverse(profiled_information(B), hidden_scale_directions(problem))
    direction = C * gradient
    scale = dot(gradient, direction)
    scale > 0 || return nothing
    du = clamp.(-(value / scale) .* direction, -limit, limit)
    point .+= du
    for r in axes(Z, 2)
        states[:, r] .-= clamp.(pinv_symmetric(B.Hzz[r]) * (B.Huz[r]' * du), -limit, limit)
    end
    nothing
end

"""Wald standard error of the constraint at `u` (profiled Gauss-Newton covariance, hidden scales removed)."""
function wall_standard_error(problem::LSProblem, gradient::AbstractVector{Float64}, H_prof::AbstractMatrix{Float64}, s2::Float64)
    C = s2 .* restricted_inverse(H_prof, hidden_scale_directions(problem))
    sqrt(max(dot(gradient, C * gradient), 0.0))
end

# ------------------------------------------------------------------ diagnostics at an estimate
"""
Directions of `u` that rescale an unobserved species `j` (with incoming edges): `x_j -> c x_j`
leaves every observed trajectory unchanged when `log A_j` and the thresholds `log T_e` of
the edges out of `j` all move by `log c` (and every `z_{r,j}` with them).  DSGRN regions
compare the production values of `j` only with the thresholds of the edges out of `j`, so
they are constant along these directions.  Returns `P_u`-vectors.
"""
function hidden_scale_directions(problem::LSProblem)
    L = problem.model
    Q = L.weak.quotient
    directions = Vector{Vector{Float64}}()
    for j in 1:L.n
        (problem.mask[j] || L.node_slot[j] == 0) && continue
        v = zeros(L.P)
        v[L.node_slot[j]] = 1.0
        for e in 1:L.E
            L.sources[e] == j && (v[threshold_slot(Q, e)] = 1.0)
        end
        push!(directions, v)
    end
    directions
end

"""Floored inverse of `H` on the orthogonal complement of `directions` (zero along them)."""
function restricted_inverse(H::AbstractMatrix, directions::AbstractVector)
    isempty(directions) && return floored_inverse(H)
    C = nullspace(Matrix(reduce(hcat, directions)'))
    Symmetric(C * floored_inverse(C' * H * C) * C') |> Matrix
end

restricted_eigenvalues(H::AbstractMatrix, directions::AbstractVector) =
    isempty(directions) ? eigvals(Symmetric(H)) : begin
        C = nullspace(Matrix(reduce(hcat, directions)'))
        eigvals(Symmetric(C' * H * C))
    end

"""
Data-estimated noise scale of each observed species (finite differences, `noise.jl`).
Unavailable (`NaN` scales, `false`) when no uniform segment has 12 points.
"""
function noise_estimate(problem::LSProblem)
    observed = problem.observed
    segments = Tuple{Vector{Float64},Matrix{Float64}}[]
    longest = 0
    for data in problem.data
        Y = data.target[:, observed]
        for range in uniform_segments(data.times)
            longest = max(longest, length(range))
            rows = [m for m in range if all(isfinite, Y[m, :])]
            length(rows) == length(range) || continue
            push!(segments, (data.times[range], Y[range, :]))
        end
    end
    isempty(segments) && return fill(NaN, length(observed)), Dict{String,Any}[], false
    sigma, diagnostics = estimate_noise(segments, problem.model.gamma[observed])
    available = longest >= 12
    available || fill!(sigma, NaN)
    sigma, diagnostics, available
end

"""
Residual variance, per-species variance, profiled Gauss-Newton matrix and covariances at
`(u, Z)`.  `sigma_hat` holds the data-estimated noise of the observed species.
"""
function estimate_record(problem::LSProblem, u::AbstractVector{Float64}, Z::AbstractMatrix{Float64},
        sigma_hat::AbstractVector{Float64}, sigma_available::Bool; works=workspaces(problem))
    L = problem.model
    Q = L.weak.quotient
    P, n = L.P, L.n
    rss = evaluate!(works, problem, u, Z; sens=true)
    isfinite(rss) || return Dict{String,Any}("finite" => false)
    B = Blocks(works, P, n)
    finite_blocks(B) || return Dict{String,Any}("finite" => false, "u" => Float64.(u), "coordinates" => u_to_q(Q, u),
        "rss" => rss, "objective" => 0.5 * rss, "message" => "non-finite sensitivities at the estimate")
    H_prof = profiled_information(B)
    N = problem.observation_count
    degrees = dof(problem)
    s2 = rss / degrees
    rss_species = sum(w.rss_species for w in works)
    s2_species = Dict{String,Any}()
    ratios = Float64[]
    for (position, i) in enumerate(problem.observed)
        count = problem.species_counts[i]
        value = count > 0 ? rss_species[i] / (count * degrees / N) : NaN
        s2_species[L.weak.spec.node_names[i]] = value
        if sigma_available && isfinite(sigma_hat[position]) && sigma_hat[position] > 0
            push!(ratios, value / sigma_hat[position]^2)
        end
    end
    variance_hat = sigma_available ? mean(abs2, sigma_hat) : NaN
    ratio = sigma_available ? s2 / variance_hat : NaN
    hidden = hidden_scale_directions(problem)
    H_inverse = restricted_inverse(H_prof, hidden)
    J = lift_jacobian(Q)
    q = u_to_q(Q, u)
    Ju = quotient_jacobian(Q, q)
    push(X) = Symmetric(J * X * J') |> Matrix
    pull(X) = Symmetric(Ju' * X * Ju) |> Matrix
    gauss_newton_u = s2 .* H_inverse
    covariance = Dict{String,Any}(
        "gauss_newton" => push(gauss_newton_u),
        "fisher" => push(gauss_newton_u),
        "eq8" => push(gauss_newton_u),
        "fisher_information" => pull(H_prof ./ s2),
        "gram" => pull(H_prof ./ s2),
        "sandwich_middle" => pull(H_prof ./ s2),
        "hessian" => pull(H_prof),
        "sandwich_valid" => false,
        "residual_variance" => s2,
        "profiled_information_eigenvalues" => restricted_eigenvalues(H_prof, hidden),
        "hidden_scale_directions_u" => hidden,
        "hidden_scale_directions_q" => [J * v for v in hidden],
        "u_space" => Dict{String,Any}(
            "profiled_information" => H_prof,
            "gauss_newton" => gauss_newton_u,
        ),
    )
    if sigma_available
        sigma_covariance = variance_hat .* H_inverse
        covariance["fisher_sigma_hat"] = push(sigma_covariance)
        covariance["dispersion_fisher"] = push(max(1.0, ratio) .* sigma_covariance)
        covariance["u_space"]["fisher_sigma_hat"] = sigma_covariance
        covariance["u_space"]["dispersion_fisher"] = max(1.0, ratio) .* sigma_covariance
    else
        covariance["fisher_sigma_hat"] = nothing
        covariance["dispersion_fisher"] = push(gauss_newton_u)
    end
    frozen_u, frozen_z = active_sets(problem, u, Z, B)
    delta, gnorm = decrement(B, frozen_u, frozen_z)
    identifiable, flat_gain = identifiable_decrement(B, frozen_u, frozen_z, s2)
    Dict{String,Any}(
        "finite" => true,
        "u" => Float64.(u),
        "coordinates" => q,
        "log_initial_conditions" => [Z[:, r] for r in 1:size(Z, 2)],
        "initial_conditions" => [exp.(Z[:, r]) for r in 1:size(Z, 2)],
        "rss" => rss,
        "objective" => 0.5 * rss,
        "observation_count" => N,
        "dof" => degrees,
        "s2" => s2,
        "s2_by_species" => s2_species,
        "fit_gate_ratio" => ratio,
        "fit_gate_ratio_by_species" => isempty(ratios) ? nothing : mean(ratios),
        "decrement" => delta,
        "identifiable_decrement_over_s2" => identifiable / s2,
        "flat_gain_over_s2" => flat_gain / s2,
        "gradient_norm" => gnorm,
        "covariance" => covariance,
    )
end

export LogModel, ParamCache, RHSWork, rhs!, LSProblem, IntegratorOptions, LMOptions, TrajectoryData,
    TrajectoryWork, workspaces, integrate!, evaluate!, simulate, Blocks, schur_solve, profiled_information,
    dense_system, quadratic_terms, pinv_symmetric, initial_log_states, fit_start, fit_start_passes, noise_estimate, estimate_record,
    failed_record, guarded_pass, fit_race, WallSurface, wall_minimum, wall_standard_error, PASSES, identifiable_decrement, finite_blocks, with_options, trajectory_count, dof, hidden_scale_directions, restricted_inverse, RESULT_SCHEMA, SDIRK_A, SDIRK_B, SDIRK_BHAT, SDIRK_C, SDIRK_GAMMA

end
