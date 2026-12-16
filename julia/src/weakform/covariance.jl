# Covariances at an estimate, computed in quotient coordinates u and pushed forward to
# q = (log L, log(U - L), log T) through the canonical lift.
#
# For a gauge-invariant function h(q) = h~(u(q)) and the lift q* = u_to_q(u*), the variance
# grad h' J_lift Sigma_u J_lift' grad h equals grad h~' Sigma_u grad h~, so DSGRN wall
# functions get the same variance as in u.  Information-type matrices are also written in
# q as X_q = J_u' X_u J_u with J_u = du/dq at q*; their gauge-aware inverses (Python
# `identifiability.gauge_aware_covariances`) agree with the pushed-forward covariances on
# every gauge-invariant function.

matrix_rows(M) = M === nothing ? nothing : [Float64.(collect(row)) for row in eachrow(Matrix(M))]
push_forward(J::AbstractMatrix, Sigma) = Sigma === nothing ? nothing : Symmetric(J * Matrix(Sigma) * J') |> Matrix
pull_back(Ju::AbstractMatrix, X) = X === nothing ? nothing : Symmetric(Ju' * Matrix(X) * Ju) |> Matrix

function spd_inverse(M::AbstractMatrix)
    values = eigvals(Symmetric(Matrix(M)))
    all(>(0), values) || return nothing, values
    Symmetric(inv(Symmetric(Matrix(M)))) |> Matrix, values
end

"""Central-difference Hessian of the exact gradient (2P gradient evaluations), symmetrized."""
function numerical_hessian(problem::WeakProblem, u::AbstractVector{Float64}; relative_step::Float64=1e-5)
    P = length(u)
    H = zeros(P, P)
    plus = zeros(P)
    minus = zeros(P)
    for a in 1:P
        h = relative_step * max(1.0, abs(u[a]))
        up = copy(u)
        um = copy(u)
        up[a] += h
        um[a] -= h
        vp = objective_gradient!(plus, problem, up)
        vm = objective_gradient!(minus, problem, um)
        (isfinite(vp) && isfinite(vm)) || return nothing
        H[:, a] .= (plus .- minus) ./ (2h)
    end
    Symmetric(0.5 .* (H .+ H')) |> Matrix
end

"""
Covariances at `u` for `solver` (`:irls`, `:weak_nll`, or `:wls`): Fisher, dispersion-scaled
Fisher, Eq. 8 linearization, inverse Hessian, and the trajectory-clustered sandwich when the
number of trajectories exceeds the number of quotient parameters.
"""
function covariance_record(problem::WeakProblem, u::AbstractVector{Float64}; solver::Symbol=:irls)
    model = problem.model
    Q = model.quotient
    P = parameter_count(model)
    blocks = block_quantities(problem, u)
    F = zeros(P, P)
    A = zeros(P, P)
    B = zeros(P, P)
    mahalanobis = 0.0
    residuals = 0
    scores = Dict{Int,Vector{Float64}}()
    for item in blocks
        SinvG = item.factor \ item.G
        F .+= item.G' * SinvG
        A .+= item.G' * item.G
        B .+= item.G' * item.S * item.G
        alpha = item.factor \ item.r
        mahalanobis += dot(item.r, alpha)
        residuals += length(item.r)
        score = get!(() -> zeros(P), scores, item.trajectory)
        score .+= item.G' * alpha
    end
    F = Symmetric(F) |> Matrix
    dispersion_raw = mahalanobis / max(1, residuals - P)
    dispersion = max(1.0, dispersion_raw)
    fisher = floored_inverse(F)
    A_inverse = floored_inverse(A)
    eq8 = Symmetric(A_inverse * B * A_inverse) |> Matrix
    H = numerical_hessian(problem, u)
    hessian_inverse, hessian_eigenvalues = H === nothing ? (nothing, Float64[]) : spd_inverse(H)

    R = problem.trajectory_count
    sandwich = nothing
    sandwich_valid = R > P
    if sandwich_valid
        if solver === :weak_nll
            # cluster scores of the weak likelihood: per-trajectory gradients
            cluster = Dict{Int,Vector{Float64}}()
            for block in problem.blocks
                g = get!(() -> zeros(P), cluster, block.trajectory)
                block_objective!(problem, block, u; gradient=g)
            end
            bread = hessian_inverse === nothing ? fisher : hessian_inverse
            meat = sum(v * v' for v in values(cluster))
        else
            bread = fisher
            meat = sum(v * v' for v in values(scores))
        end
        sandwich = Symmetric(bread * meat * bread .* (R / (R - 1))) |> Matrix
    end

    q = u_to_q(Q, u)
    J = lift_jacobian(Q)
    Ju = quotient_jacobian(Q, q)
    u_space = Dict{String,Any}(
        "fisher_information" => matrix_rows(F),
        "fisher" => matrix_rows(fisher),
        "dispersion_fisher" => matrix_rows(dispersion .* fisher),
        "eq8" => matrix_rows(eq8),
        "gram" => matrix_rows(A),
        "sandwich_middle" => matrix_rows(B),
        "hessian" => matrix_rows(H),
        "hessian_inverse" => matrix_rows(hessian_inverse),
        "sandwich" => matrix_rows(sandwich),
    )
    Dict{String,Any}(
        "eq8" => matrix_rows(push_forward(J, eq8)),
        "fisher" => matrix_rows(push_forward(J, fisher)),
        "dispersion_fisher" => matrix_rows(push_forward(J, dispersion .* fisher)),
        "hessian_inverse" => matrix_rows(push_forward(J, hessian_inverse)),
        "sandwich" => matrix_rows(push_forward(J, sandwich)),
        "sandwich_valid" => sandwich_valid,
        "fisher_information" => matrix_rows(pull_back(Ju, F)),
        "gram" => matrix_rows(pull_back(Ju, A)),
        "sandwich_middle" => matrix_rows(pull_back(Ju, B)),
        "hessian" => matrix_rows(pull_back(Ju, H)),
        "dispersion" => dispersion,
        "dispersion_raw" => dispersion_raw,
        "residual_mahalanobis" => mahalanobis,
        "residual_count" => residuals,
        "parameter_count_u" => P,
        "trajectory_count" => R,
        "fisher_information_eigenvalues" => eigvals(Symmetric(F)),
        "gram_eigenvalues" => eigvals(Symmetric(A)),
        "hessian_eigenvalues" => hessian_eigenvalues,
        "u_space" => u_space,
    )
end
