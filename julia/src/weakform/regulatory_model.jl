# Analytic right-hand side of a regulatory network in quotient coordinates.
#
# State variable y: y = log x for log-normal noise (F = f(e^y) / e^y), y = x for normal
# noise (F = f(y)).  For node i with factors f,
#
#     P_i = exp(a_i) prod_f Phi_f,   Phi_f = 1 + sum_{e in f} exp(g_e) s_e,
#
# with s_e the activating fraction of edge e (or one minus it for a repressing edge).
# F_i = -gamma_i + e^{-y_i} P_i (log-normal) or -gamma_i y_i + P_i (normal).
#
# Everything is evaluated pointwise with exact first derivatives in y and u and the
# mixed derivative d^2 F / dy du; F_i depends only on the parameters of the edges into i
# (and a_i), and on y_i and the sources of those edges.

struct RegulatoryWeakModel
    spec::RegulatorySpec
    quotient::GaugeQuotient
    family::Symbol
    lognormal::Bool
    exponent::Vector{Float64}
    log_gamma_source::Vector{Float64}
    ramp_width::Vector{Float64}
    activating::Vector{Bool}
    gamma::Vector{Float64}
    incoming::Vector{Vector{Int}}
    neighbors::Vector{Vector{Int}}
    parameters::Vector{Vector{Int}}
    edge_neighbor::Vector{Int}
    edge_gap_local::Vector{Int}
    edge_threshold_local::Vector{Int}
    node_local::Vector{Int}
    max_neighbors::Int
    max_parameters::Int
end

function RegulatoryWeakModel(spec::RegulatorySpec, family::AbstractString, noise_model::AbstractString;
        exponent::AbstractVector{<:Real}=spec.hill_exponent)
    family in ("hill", "ramp") || error("family must be hill or ramp")
    noise_model in ("normal", "lognormal") || error("noise_model must be normal or lognormal")
    Q = GaugeQuotient(spec)
    n = length(spec.node_names)
    E = length(spec.sources)
    length(exponent) == E || error("one Hill exponent per edge is required")
    incoming = [[edge for edge in 1:E if spec.targets[edge] == node] for node in 1:n]
    neighbors = Vector{Vector{Int}}(undef, n)
    parameters = Vector{Vector{Int}}(undef, n)
    edge_neighbor = zeros(Int, E)
    edge_gap_local = zeros(Int, E)
    edge_threshold_local = zeros(Int, E)
    node_local = zeros(Int, n)
    for node in 1:n
        list = [node]
        for edge in incoming[node]
            spec.sources[edge] in list || push!(list, spec.sources[edge])
        end
        neighbors[node] = list
        local_parameters = Int[]
        if Q.node_slot[node] > 0
            push!(local_parameters, Q.node_slot[node])
            node_local[node] = 1
        end
        for edge in incoming[node]
            push!(local_parameters, gap_slot(Q, edge))
            edge_gap_local[edge] = length(local_parameters)
        end
        for edge in incoming[node]
            push!(local_parameters, threshold_slot(Q, edge))
            edge_threshold_local[edge] = length(local_parameters)
        end
        parameters[node] = local_parameters
        for edge in incoming[node]
            edge_neighbor[edge] = findfirst(==(spec.sources[edge]), list)
        end
    end
    RegulatoryWeakModel(
        spec, Q, Symbol(family), noise_model == "lognormal", Float64.(exponent),
        [log(spec.gamma[spec.sources[edge]]) for edge in 1:E], Float64.(spec.ramp_width),
        copy(spec.activating), Float64.(spec.gamma), incoming, neighbors, parameters,
        edge_neighbor, edge_gap_local, edge_threshold_local, node_local,
        maximum(length, neighbors), maximum(length, parameters),
    )
end

with_exponent(model::RegulatoryWeakModel, exponent::AbstractVector{<:Real}) = RegulatoryWeakModel(
    model.spec, String(model.family), model.lognormal ? "lognormal" : "normal"; exponent=exponent)

state_count(model::RegulatoryWeakModel) = length(model.spec.node_names)
parameter_count(model::RegulatoryWeakModel) = model.quotient.parameter_count

"""Numerically stable logistic function and its complement."""
@inline function logistic_pair(z::Float64)
    if z >= 0
        e = exp(-z)
        1.0 / (1.0 + e), e / (1.0 + e)
    else
        e = exp(z)
        e / (1.0 + e), 1.0 / (1.0 + e)
    end
end

"""
Fraction `s` of edge `e` at state value `y` (log of the source for log-normal noise,
the source itself for normal noise) and threshold coordinate `t = log T_e`, with
`ds/dy`, `ds/dt`, and `d^2 s / dy dt`.
"""
@inline function edge_fraction(model::RegulatoryWeakModel, edge::Int, y::Float64, t::Float64)
    sign = model.activating[edge] ? 1.0 : -1.0
    if model.family === :hill
        if model.lognormal
            log_state = y
            inverse_state = 1.0
        else
            if y <= 0
                return (sign > 0 ? 0.0 : 1.0), 0.0, 0.0, 0.0
            end
            log_state = log(y)
            inverse_state = 1.0 / y
        end
        d = model.exponent[edge]
        z = d * (log_state - t + model.log_gamma_source[edge])
        s, complement = logistic_pair(sign * z)
        v = s * complement
        ds_dlog = sign * d * v
        ds_dt = -sign * d * v
        mixed = -d * d * (complement - s) * v
        return s, ds_dlog * inverse_state, ds_dt, mixed * inverse_state
    else
        state = model.lognormal ? exp(y) : y
        theta = exp(t - model.log_gamma_source[edge])
        width = model.ramp_width[edge]
        argument = (state - theta + width) / (2width)
        if argument <= 0
            active, d_state, d_t = 0.0, 0.0, 0.0
        elseif argument >= 1
            active, d_state, d_t = 1.0, 0.0, 0.0
        else
            active, d_state, d_t = argument, 1.0 / (2width), -theta / (2width)
        end
        s = sign > 0 ? active : 1.0 - active
        ds_dstate = sign * d_state
        ds_dy = model.lognormal ? state * ds_dstate : ds_dstate
        return s, ds_dy, sign * d_t, 0.0
    end
end

"""Pointwise values and derivatives at the `M` rows of `Y` (state in columns)."""
struct PointwiseBuffers
    F::Matrix{Float64}            # M x n
    Jy::Array{Float64,3}          # M x n x max_neighbors: dF_i / dy_{neighbors[i][jj]}
    Fu::Array{Float64,3}          # M x n x max_parameters: dF_i / du_{parameters[i][aa]}
    Jyu::Array{Float64,4}         # M x n x max_neighbors x max_parameters
end

function PointwiseBuffers(model::RegulatoryWeakModel, M::Int)
    n = state_count(model)
    PointwiseBuffers(zeros(M, n), zeros(M, n, model.max_neighbors), zeros(M, n, model.max_parameters),
        zeros(M, n, model.max_neighbors, model.max_parameters))
end

"""
Fill `buffers` at the rows `1:M` of `Y` for parameters `u`.  With `second = false`
only `F` and `Fu` are computed (all that a frozen-covariance step needs).
"""
function pointwise!(buffers::PointwiseBuffers, model::RegulatoryWeakModel, Y::AbstractMatrix{Float64},
        u::AbstractVector{Float64}; first_state::Bool=true, second::Bool=true)
    Q = model.quotient
    M = size(Y, 1)
    n = state_count(model)
    E = Q.edge_count
    F, Jy, Fu, Jyu = buffers.F, buffers.Jy, buffers.Fu, buffers.Jyu
    gap = [exp(u[gap_slot(Q, edge)]) for edge in 1:E]
    s = zeros(E)
    s_y = zeros(E)
    s_t = zeros(E)
    s_yt = zeros(E)
    for node in 1:n
        nfactors = length(Q.node_factors[node])
        phi = zeros(nfactors)
        edges = model.incoming[node]
        factor_position = Dict{Int,Int}()
        for (position, factor) in enumerate(Q.node_factors[node])
            factor_position[factor] = position
        end
        log_scale = Q.node_slot[node] > 0 ? u[Q.node_slot[node]] : 0.0
        for m in 1:M
            for edge in edges
                s[edge], s_y[edge], s_t[edge], s_yt[edge] =
                    edge_fraction(model, edge, Y[m, model.spec.sources[edge]], u[threshold_slot(Q, edge)])
            end
            fill!(phi, 1.0)
            for edge in edges
                phi[factor_position[Q.edge_factor[edge]]] += gap[edge] * s[edge]
            end
            production = exp(log_scale) * prod(phi)
            omega = model.lognormal ? exp(-Y[m, node]) : 1.0
            scaled = omega * production
            F[m, node] = model.lognormal ? -model.gamma[node] + scaled : -model.gamma[node] * Y[m, node] + production

            # parameter derivatives
            for aa in 1:model.max_parameters
                Fu[m, node, aa] = 0.0
            end
            model.node_local[node] > 0 && (Fu[m, node, model.node_local[node]] = scaled)
            for edge in edges
                ratio = scaled / phi[factor_position[Q.edge_factor[edge]]] * gap[edge]
                Fu[m, node, model.edge_gap_local[edge]] = ratio * s[edge]
                Fu[m, node, model.edge_threshold_local[edge]] = ratio * s_t[edge]
            end
            first_state || continue

            # state derivatives; base[jj] is the part not proportional to P_i
            for jj in 1:model.max_neighbors
                Jy[m, node, jj] = 0.0
            end
            Jy[m, node, 1] = model.lognormal ? -scaled : -model.gamma[node]
            for edge in edges
                ratio = scaled / phi[factor_position[Q.edge_factor[edge]]] * gap[edge]
                Jy[m, node, model.edge_neighbor[edge]] += ratio * s_y[edge]
            end
            second || continue

            for jj in 1:model.max_neighbors, aa in 1:model.max_parameters
                Jyu[m, node, jj, aa] = 0.0
            end
            # d/da_i: every term of Jy except -gamma_i (normal noise) is proportional to P_i
            if model.node_local[node] > 0
                aa = model.node_local[node]
                for jj in 1:length(model.neighbors[node])
                    Jyu[m, node, jj, aa] = Jy[m, node, jj]
                end
                model.lognormal || (Jyu[m, node, 1, aa] += model.gamma[node])
            end
            for edge in edges
                f = factor_position[Q.edge_factor[edge]]
                base = scaled / phi[f] * gap[edge]       # omega (P / Phi_f) exp(g_e)
                ga = model.edge_gap_local[edge]
                ta = model.edge_threshold_local[edge]
                if model.lognormal
                    Jyu[m, node, 1, ga] -= base * s[edge]
                    Jyu[m, node, 1, ta] -= base * s_t[edge]
                end
                jj = model.edge_neighbor[edge]
                Jyu[m, node, jj, ga] += base * s_y[edge]
                Jyu[m, node, jj, ta] += base * s_yt[edge]
                for other in edges
                    g = factor_position[Q.edge_factor[other]]
                    g == f && continue
                    cross = base / phi[g] * gap[other] * s_y[other]
                    kk = model.edge_neighbor[other]
                    Jyu[m, node, kk, ga] += cross * s[edge]
                    Jyu[m, node, kk, ta] += cross * s_t[edge]
                end
            end
        end
    end
    buffers
end

"""
Reference right-hand side `F(y, u)` for any number type, through the canonical lift
and the bridge's `build_rhs` in `(log L, log(U - L), log T)` coordinates.  Used only
to check the analytic derivatives with ForwardDiff.
"""
function reference_rhs(model::RegulatoryWeakModel)
    spec = model.spec
    reference_spec = RegulatorySpec(spec.node_names, spec.sources, spec.targets, spec.activating, spec.logic,
        spec.gamma, model.exponent, spec.ramp_width)
    rhs! = build_rhs(reference_spec, String(model.family))
    n = state_count(model)
    function F(y::AbstractVector, u::AbstractVector)
        T = promote_type(eltype(y), eltype(u))
        q = u_to_q(model.quotient, T.(u))
        state = model.lognormal ? exp.(T.(y)) : T.(y)
        du = zeros(T, n)
        rhs!(du, state, q, 0.0)
        model.lognormal ? du ./ state : du
    end
    F
end
