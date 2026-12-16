# Joint weak-form problem: blocks, streaming weak negative log-likelihood with its exact
# gradient, and the frozen-covariance least-squares system used by IRLS.
#
# Block b (one uniform segment of one trajectory, or one whole trajectory on a
# non-uniform grid) has observations Y_b (M x n, state variable of the noise model) and
# test functions V_b, V'_b (K x M).  With F = F(Y_b, u) evaluated row by row,
#
#     r_b(u) = vec(V_b F + V'_b Y_b)                            (K n residuals, column-major),
#     L_b(u) = (L_0 + L_1(u)) diag(sigma),  L[(k,i),(m,j)] = V'[k,m] delta_ij + V[k,m] dF_i/dy_j(y_m),
#     S_b(u) = (1 - lambda_b) L_b L_b' + lambda_b I,
#     l_b(u) = (r_b' S_b^-1 r_b + log det S_b) / 2.
#
# lambda_b = 1e-10 max(mean diag(L_0 diag(sigma)^2 L_0'), 1) depends on the data only, so
# it has no u-derivative.  The gradient never forms dS/du_a:
#
#     d l_b / d u_a = r_a' alpha + (1 - lambda) tr(M' L_a),   alpha = S^-1 r, beta = L' alpha,
#     M = S^-1 L - alpha beta',
#
# and L_a is nonzero only on the (target i, source j) blocks of the parameters of node i.

struct WeakBlock
    trajectory::Int
    segment::Int
    kind::Symbol
    first_index::Int
    last_index::Int
    times::Vector{Float64}
    Y::Matrix{Float64}
    V::Matrix{Float64}
    Vp::Matrix{Float64}
    step::Float64
    radii::Vector{Float64}
    quadrature_defect::Float64
    lambda::Float64
end

struct BlockWork
    point::PointwiseBuffers
    R::Matrix{Float64}
    L::Matrix{Float64}
    S::Matrix{Float64}
    W::Matrix{Float64}
    alpha::Vector{Float64}
    beta::Vector{Float64}
    G::Matrix{Float64}
    VFu::Vector{Float64}
    C::Vector{Float64}
end

function BlockWork(model::RegulatoryWeakModel, K::Int, M::Int)
    n = state_count(model)
    P = parameter_count(model)
    BlockWork(PointwiseBuffers(model, M), zeros(K, n), zeros(K * n, M * n), zeros(K * n, K * n),
        zeros(K * n, M * n), zeros(K * n), zeros(M * n), zeros(K * n, P), zeros(K), zeros(M))
end

struct WeakProblem
    model::RegulatoryWeakModel
    blocks::Vector{WeakBlock}
    sigma::Vector{Float64}
    sigma_diagnostics::Vector{Dict{String,Any}}
    trajectory_count::Int
    lower::Vector{Float64}
    upper::Vector{Float64}
    work::Dict{Tuple{Int,Int},BlockWork}
    settings::Dict{String,Any}
end

function block_work(problem::WeakProblem, block::WeakBlock)
    key = size(block.V)
    get!(() -> BlockWork(problem.model, key...), problem.work, key)
end

residual_count(problem::WeakProblem) = sum(size(block.V, 1) for block in problem.blocks) * state_count(problem.model)

"""Bytes held by the scratch workspaces (one per distinct block shape)."""
function workspace_bytes(problem::WeakProblem)
    total = 0
    for work in values(problem.work), name in fieldnames(BlockWork)
        value = getfield(work, name)
        if value isa PointwiseBuffers
            total += sum(sizeof(getfield(value, field)) for field in fieldnames(PointwiseBuffers))
        else
            total += sizeof(value)
        end
    end
    total
end

"""Observations in the state variable of the noise model (log x for log-normal noise)."""
function state_variable(observations::AbstractMatrix{<:Real}, lognormal::Bool)
    X = Float64.(observations)
    all(isfinite, X) || error("observations contain non-finite values")
    if lognormal
        all(>(0), X) || error("log-normal noise needs positive observations")
        return log.(X)
    end
    X
end

"""
Blocks of one trajectory: its uniform segments when each has at least
`minimum_segment` points, otherwise the whole trajectory with composite trapezoidal
weights.
"""
function trajectory_blocks(times::AbstractVector{<:Real}, Y::AbstractMatrix{Float64}, trajectory::Int;
        kmax::Int=20, radius_min::Int=6, power::Int=10, minimum_segment::Int=9)
    t = Float64.(times)
    length(t) == size(Y, 1) || error("trajectory $trajectory: $(size(Y, 1)) rows for $(length(t)) times")
    segments = uniform_segments(t)
    blocks = Tuple{Symbol,UnitRange{Int},Matrix{Float64},Matrix{Float64},Float64,Vector{Float64}}[]
    if all(length(segment) >= minimum_segment for segment in segments)
        for segment in segments
            M = length(segment)
            dt = (t[segment[end]] - t[segment[1]]) / (M - 1)
            Vraw, Vpraw, radii = raw_uniform_test_functions(M, dt; radius_min=radius_min, power=power)
            V, Vp = orthonormal_test_functions(Vraw, Vpraw; kmax=kmax)
            size(V, 1) > 0 && push!(blocks, (:uniform, segment, V, Vp, dt, Float64.(radii) .* dt))
        end
    else
        Vraw, Vpraw, widths = raw_nonuniform_test_functions(t; power=power)
        V, Vp = orthonormal_test_functions(Vraw, Vpraw; kmax=min(kmax, max(length(t) - 2, 1)))
        size(V, 1) > 0 && push!(blocks, (:nonuniform, 1:length(t), V, Vp, NaN, widths))
    end
    blocks
end

function block_lambda(Vp::AbstractMatrix, sigma::AbstractVector)
    # mean of diag(L_0 diag(sigma)^2 L_0') over (k, i): mean_i sigma_i^2 * mean_k |V'_k|^2
    scale = mean(abs2, sigma) * mean(sum(abs2, Vp; dims=2))
    1e-10 * max(scale, 1.0)
end

"""
Build the joint problem.  `times` holds one time vector per trajectory (a common grid is
repeated by the caller).  `exponent_mode` is `:none` (fit with the bundle's exponents) or
`:data_estimated` (`d_eff` from the data-estimated noise of each edge's source).
For Hill models with lognormal errors, bias_correction uses a shifted Gaussian
average in both the weak residual and its linearization at fixed noise scales.
It requires the original exponents and distinct sources within each target.
"""
function build_problem(spec::RegulatorySpec, family::AbstractString, noise_model::AbstractString,
        times::AbstractVector{<:AbstractVector{<:Real}}, trajectories::AbstractVector{<:AbstractMatrix{<:Real}};
        kmax::Int=20, radius_min::Int=6, power::Int=10, exponent_mode::Symbol=:none, bias_correction::Bool=false,
        sigma::Union{Nothing,AbstractVector{<:Real}}=nothing,
        lower::Union{Nothing,AbstractVector{<:Real}}=nothing, upper::Union{Nothing,AbstractVector{<:Real}}=nothing)
    radius_min >= 1 || error("radius_min must be positive")
    isempty(trajectories) && error("at least one trajectory is required")
    length(times) == length(trajectories) || error("one time vector per trajectory is required")
    exponent_mode in (:none, :data_estimated) || error("exponent mode must be none or data_estimated")
    lognormal = noise_model == "lognormal"
    n = length(spec.node_names)
    raw = Vector{Tuple{Int,Int,Symbol,UnitRange{Int},Vector{Float64},Matrix{Float64},Matrix{Float64},Matrix{Float64},Float64,Vector{Float64}}}()
    noise_segments = Tuple{Vector{Float64},Matrix{Float64}}[]
    for (index, observations) in enumerate(trajectories)
        size(observations, 2) == n || error("trajectory $index has $(size(observations, 2)) states, expected $n")
        Y = state_variable(observations, lognormal)
        t = Float64.(collect(times[index]))
        pieces = trajectory_blocks(t, Y, index; kmax=kmax, radius_min=radius_min, power=power)
        for (segment_index, (kind, range, V, Vp, dt, radii)) in enumerate(pieces)
            push!(raw, (index, segment_index, kind, range, t[range], Y[range, :], V, Vp, dt, radii))
        end
        for range in uniform_segments(t)
            push!(noise_segments, (t[range], Y[range, :]))
        end
    end
    isempty(raw) && error("no trajectory is long enough for a test function")
    estimated, diagnostics = estimate_noise(noise_segments, spec.gamma)
    sigma_used = isnothing(sigma) ? estimated : Float64.(sigma)
    length(sigma_used) == n || error("one noise scale per state is required")
    blocks = WeakBlock[
        WeakBlock(trajectory, segment, kind, range[1], range[end], t, Y, V, Vp, dt, radii,
            quadrature_defect(V, Vp, t), block_lambda(Vp, sigma_used))
        for (trajectory, segment, kind, range, t, Y, V, Vp, dt, radii) in raw
    ]
    exponent = copy(spec.hill_exponent)
    if exponent_mode === :data_estimated
        for edge in eachindex(exponent)
            source = spec.sources[edge]
            relative = lognormal ? estimated[source] :
                estimated[source] / max(median_value(abs.(reduce(vcat, [Float64.(X[:, source]) for X in trajectories]))), eps())
            exponent[edge] = effective_exponent(exponent[edge], relative)
        end
    end
    bias_correction && exponent_mode != :none && error("use the original exponents with bias correction")
    model = RegulatoryWeakModel(spec, family, noise_model; exponent=exponent,
        correction_sigma=bias_correction ? sigma_used : nothing)
    P = parameter_count(model)
    default_lower, default_upper = default_bounds(model.quotient)
    problem = WeakProblem(
        model, blocks, sigma_used, diagnostics, length(trajectories),
        isnothing(lower) ? default_lower : Float64.(lower), isnothing(upper) ? default_upper : Float64.(upper),
        Dict{Tuple{Int,Int},BlockWork}(),
        Dict{String,Any}("kmax" => kmax, "radius_min" => radius_min, "bump_power" => power,
            "bias_correction" => bias_correction, "exponent_mode" => String(exponent_mode), "sigma_source" => isnothing(sigma) ? "data_estimated" : "given"),
    )
    length(problem.lower) == P == length(problem.upper) || error("bounds must have $P entries")
    problem
end

"""Wide finite bounds on u: log A in [-30, 30], log Gtilde and log T in [-20, 20]."""
function default_bounds(Q::GaugeQuotient)
    lower = fill(-20.0, Q.parameter_count)
    upper = fill(20.0, Q.parameter_count)
    lower[1:Q.active_count] .= -30.0
    upper[1:Q.active_count] .= 30.0
    lower, upper
end

function fill_noise_matrix!(L::AbstractMatrix{Float64}, model::RegulatoryWeakModel, block::WeakBlock,
        point::PointwiseBuffers, sigma::AbstractVector{Float64})
    K, M = size(block.V)
    n = state_count(model)
    fill!(L, 0.0)
    V, Vp = block.V, block.Vp
    for i in 1:n
        rows = ((i - 1) * K + 1):(i * K)
        for (jj, j) in enumerate(model.neighbors[i])
            columns = ((j - 1) * M + 1):(j * M)
            s = sigma[j]
            for m in 1:M
                c = columns[m]
                slope = s * point.Jy[m, i, jj]
                if j == i
                    base = s
                    @inbounds for k in 1:K
                        L[rows[k], c] = base * Vp[k, m] + slope * V[k, m]
                    end
                else
                    @inbounds for k in 1:K
                        L[rows[k], c] += slope * V[k, m]
                    end
                end
            end
        end
    end
    L
end

"""Weak residual `R = V F + V' Y` (K x n) from filled pointwise buffers."""
function fill_residual!(R::AbstractMatrix{Float64}, block::WeakBlock, point::PointwiseBuffers)
    mul!(R, block.V, point.F)
    mul!(R, block.Vp, block.Y, 1.0, 1.0)
    R
end

"""Parameter Jacobian `G = dr/du` (K n x P) from filled pointwise buffers."""
function fill_jacobian!(G::AbstractMatrix{Float64}, work::BlockWork, model::RegulatoryWeakModel, block::WeakBlock)
    K, M = size(block.V)
    fill!(G, 0.0)
    for i in 1:state_count(model)
        rows = ((i - 1) * K + 1):(i * K)
        for (aa, a) in enumerate(model.parameters[i])
            mul!(work.VFu, block.V, view(work.point.Fu, :, i, aa))
            @views G[rows, a] .+= work.VFu
        end
    end
    G
end

"""Covariance S_b(u) and its Cholesky factor, in the work buffer (overwritten)."""
function covariance_factor!(work::BlockWork, block::WeakBlock)
    S = work.S
    mul!(S, work.L, work.L')
    lambda = block.lambda
    S .*= (1 - lambda)
    @inbounds for d in 1:size(S, 1)
        S[d, d] += lambda
    end
    cholesky!(Symmetric(S, :U); check=false)
end

"""
Weak negative log-likelihood of one block; adds its gradient to `gradient` when given.
Returns `(value, mahalanobis, logdet)`; `Inf` when S is not positive definite.
"""
function block_objective!(problem::WeakProblem, block::WeakBlock, u::AbstractVector{Float64};
        gradient::Union{Nothing,AbstractVector{Float64}}=nothing)
    model = problem.model
    work = block_work(problem, block)
    K, M = size(block.V)
    n = state_count(model)
    pointwise!(work.point, model, block.Y, u; first_state=true, second=!isnothing(gradient))
    fill_residual!(work.R, block, work.point)
    all(isfinite, work.R) || return Inf, Inf, Inf
    fill_noise_matrix!(work.L, model, block, work.point, problem.sigma)
    all(isfinite, work.L) || return Inf, Inf, Inf
    factor = covariance_factor!(work, block)
    issuccess(factor) || return Inf, Inf, Inf
    r = vec(work.R)
    alpha = work.alpha
    copyto!(alpha, r)
    ldiv!(factor, alpha)
    mahalanobis = dot(r, alpha)
    log_determinant = logdet(factor)
    value = 0.5 * (mahalanobis + log_determinant)
    isfinite(value) || return Inf, Inf, Inf
    if !isnothing(gradient)
        lambda = block.lambda
        # residual part r_a' alpha, from the sparse columns of G
        for i in 1:n
            rows = ((i - 1) * K + 1):(i * K)
            for (aa, a) in enumerate(model.parameters[i])
                mul!(work.VFu, block.V, view(work.point.Fu, :, i, aa))
                gradient[a] += dot(work.VFu, view(alpha, rows))
            end
        end
        # covariance part (1 - lambda) tr(M' L_a), M = S^-1 L - alpha beta'
        W = work.W
        copyto!(W, work.L)
        ldiv!(factor, W)
        mul!(work.beta, work.L', alpha)
        BLAS.ger!(-1.0, alpha, work.beta, W)
        V = block.V
        C = work.C
        for i in 1:n
            rows = ((i - 1) * K + 1):(i * K)
            for (jj, j) in enumerate(model.neighbors[i])
                columns = ((j - 1) * M + 1):(j * M)
                @inbounds for m in 1:M
                    total = 0.0
                    column = columns[m]
                    for k in 1:K
                        total += W[rows[k], column] * V[k, m]
                    end
                    C[m] = total
                end
                scale = (1 - lambda) * problem.sigma[j]
                for (aa, a) in enumerate(model.parameters[i])
                    acc = 0.0
                    @inbounds for m in 1:M
                        acc += C[m] * work.point.Jyu[m, i, jj, aa]
                    end
                    gradient[a] += scale * acc
                end
            end
        end
    end
    value, mahalanobis, log_determinant
end

inside_bounds(problem::WeakProblem, u) = all(problem.lower .<= u .<= problem.upper)

"""Joint weak negative log-likelihood; `Inf` outside the box or where S fails."""
function objective(problem::WeakProblem, u::AbstractVector{<:Real})
    v = Float64.(u)
    (all(isfinite, v) && inside_bounds(problem, v)) || return Inf
    total = 0.0
    for block in problem.blocks
        value, _, _ = block_objective!(problem, block, v)
        isfinite(value) || return Inf
        total += value
    end
    total
end

"""Objective and exact gradient; the gradient is NaN where the objective is infinite."""
function objective_gradient!(gradient::AbstractVector{Float64}, problem::WeakProblem, u::AbstractVector{<:Real})
    v = Float64.(u)
    fill!(gradient, 0.0)
    if !(all(isfinite, v) && inside_bounds(problem, v))
        fill!(gradient, NaN)
        return Inf
    end
    total = 0.0
    for block in problem.blocks
        value, _, _ = block_objective!(problem, block, v; gradient=gradient)
        if !isfinite(value)
            fill!(gradient, NaN)
            return Inf
        end
        total += value
    end
    total
end

function gradient!(gradient::AbstractVector{Float64}, problem::WeakProblem, u::AbstractVector{<:Real})
    objective_gradient!(gradient, problem, u)
    gradient
end

"""Mahalanobis and log-determinant parts of the objective at `u`."""
function objective_parts(problem::WeakProblem, u::AbstractVector{Float64})
    mahalanobis = 0.0
    log_determinant = 0.0
    for block in problem.blocks
        _, a, b = block_objective!(problem, block, u)
        mahalanobis += a
        log_determinant += b
    end
    mahalanobis, log_determinant
end

"""Cholesky factors of S_b(u) for every block (frozen covariances for IRLS)."""
function covariance_factors(problem::WeakProblem, u::AbstractVector{Float64}; constant_only::Bool=false)
    factors = Cholesky{Float64,Matrix{Float64}}[]
    model = problem.model
    for block in problem.blocks
        work = block_work(problem, block)
        if constant_only
            fill!(work.point.Jy, 0.0)
        else
            pointwise!(work.point, model, block.Y, u; first_state=true, second=false)
        end
        fill_noise_matrix!(work.L, model, block, work.point, problem.sigma)
        all(isfinite, work.L) || return nothing
        factor = covariance_factor!(work, block)
        issuccess(factor) || return nothing
        push!(factors, Cholesky(copy(factor.factors), 'U', 0))
    end
    factors
end

"""
Frozen-covariance weighted least squares `f = sum_b r_b' S_b^-1 r_b / 2` with gradient
`g = sum G' S^-1 r` and Gauss-Newton matrix `A = sum G' S^-1 G`.
"""
function frozen_system(problem::WeakProblem, factors, u::AbstractVector{Float64}; derivatives::Bool=true)
    P = parameter_count(problem.model)
    f = 0.0
    g = zeros(P)
    A = zeros(P, P)
    inside_bounds(problem, u) || return Inf, g, A
    for (block, factor) in zip(problem.blocks, factors)
        work = block_work(problem, block)
        pointwise!(work.point, problem.model, block.Y, u; first_state=false, second=false)
        fill_residual!(work.R, block, work.point)
        r = vec(work.R)
        all(isfinite, r) || return Inf, g, A
        z = factor.U' \ r
        f += 0.5 * dot(z, z)
        if derivatives
            fill_jacobian!(work.G, work, problem.model, block)
            J = factor.U' \ work.G
            mul!(g, J', z, 1.0, 1.0)
            mul!(A, J', J, 1.0, 1.0)
        end
    end
    f, g, Symmetric(A) |> Matrix
end

"""Per-block residuals, Jacobians, and covariances at `u` (for covariances and scores)."""
function block_quantities(problem::WeakProblem, u::AbstractVector{Float64})
    records = NamedTuple[]
    for block in problem.blocks
        work = block_work(problem, block)
        pointwise!(work.point, problem.model, block.Y, u; first_state=true, second=false)
        fill_residual!(work.R, block, work.point)
        fill_noise_matrix!(work.L, problem.model, block, work.point, problem.sigma)
        fill_jacobian!(work.G, work, problem.model, block)
        factor = covariance_factor!(work, block)
        issuccess(factor) || error("weak-residual covariance is not positive definite at the estimate")
        S = (1 - block.lambda) .* (work.L * work.L')
        S[diagind(S)] .+= block.lambda
        push!(records, (trajectory=block.trajectory, r=copy(vec(work.R)), G=copy(work.G), S=S,
            factor=Cholesky(copy(factor.factors), 'U', 0)))
    end
    records
end
