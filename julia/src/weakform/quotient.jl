# Gauge quotient of the (L, U - L, T) coordinates.
#
# Node i has production prod_{f in logic[i]} (A_f + sum_{e in f} G_e s_e) with
# A_f = sum_{e in f} L_e and G_e = U_e - L_e.  With A_i = prod_f A_f and
# Gt_e = G_e / A_f this is A_i prod_f (1 + sum_{e in f} Gt_e s_e), so the right-hand side
# depends on q = (log L, log G, log T) in R^{3E} only through
#
#     u = (log A_i for nodes with m_i >= 1 factors, log Gt_e, log T_e),
#
# a point of R^{2E + n'} (n' nodes with at least one factor).  The fibres of q -> u are
# exactly the gauge orbits of `topological_validation.identifiability`.  The canonical
# section u -> q puts log L_e = log A_i / m_i - log |f| and log G_e = log A_i / m_i + log Gt_e;
# it is affine with a constant Jacobian.

struct GaugeQuotient
    node_count::Int
    edge_count::Int
    targets::Vector{Int}
    edge_factor::Vector{Int}
    factor_edges::Vector{Vector{Int}}
    factor_node::Vector{Int}
    node_factors::Vector{Vector{Int}}
    factor_count::Vector{Int}
    node_slot::Vector{Int}
    active_count::Int
    parameter_count::Int
end

function GaugeQuotient(spec::RegulatorySpec)
    n = length(spec.node_names)
    E = length(spec.sources)
    edge_factor = zeros(Int, E)
    factor_edges = Vector{Vector{Int}}()
    factor_node = Int[]
    node_factors = [Int[] for _ in 1:n]
    for node in 1:n, factor in spec.logic[node]
        isempty(factor) && error("node $node has an empty factor")
        push!(factor_edges, collect(Int, factor))
        push!(factor_node, node)
        push!(node_factors[node], length(factor_edges))
        for edge in factor
            spec.targets[edge] == node || error("the logic of node $node uses edge $edge, which does not target it")
            edge_factor[edge] == 0 || error("edge $edge occurs in more than one factor")
            edge_factor[edge] = length(factor_edges)
        end
    end
    all(>(0), edge_factor) || error("every edge must occur in exactly one factor")
    counts = length.(node_factors)
    slots = zeros(Int, n)
    active = 0
    for node in 1:n
        counts[node] > 0 || continue
        active += 1
        slots[node] = active
    end
    GaugeQuotient(n, E, copy(spec.targets), edge_factor, factor_edges, factor_node, node_factors,
        counts, slots, active, active + 2E)
end

gap_slot(Q::GaugeQuotient, edge::Int) = Q.active_count + edge
threshold_slot(Q::GaugeQuotient, edge::Int) = Q.active_count + Q.edge_count + edge

function logsumexp_values(values)
    top = maximum(values)
    isfinite(top) || return top
    top + log(sum(exp(value - top) for value in values))
end

"""Quotient coordinates `u` of `q = (log L, log(U - L), log T)`."""
function q_to_u(Q::GaugeQuotient, q::AbstractVector{T}) where {T<:Real}
    E = Q.edge_count
    length(q) == 3E || error("expected $(3E) coordinates, got $(length(q))")
    u = zeros(T, Q.parameter_count)
    log_factor = [logsumexp_values([q[edge] for edge in edges]) for edges in Q.factor_edges]
    for node in 1:Q.node_count
        Q.node_slot[node] == 0 && continue
        u[Q.node_slot[node]] = sum(log_factor[factor] for factor in Q.node_factors[node])
    end
    for edge in 1:E
        u[gap_slot(Q, edge)] = q[E + edge] - log_factor[Q.edge_factor[edge]]
        u[threshold_slot(Q, edge)] = q[2E + edge]
    end
    u
end

"""Canonical lift of quotient coordinates `u` to `q` (equal factor sums, equal basal levels)."""
function u_to_q(Q::GaugeQuotient, u::AbstractVector{T}) where {T<:Real}
    E = Q.edge_count
    length(u) == Q.parameter_count || error("expected $(Q.parameter_count) quotient coordinates")
    q = zeros(T, 3E)
    for edge in 1:E
        node = Q.targets[edge]
        factor = Q.edge_factor[edge]
        share = u[Q.node_slot[node]] / Q.factor_count[node]
        q[edge] = share - log(length(Q.factor_edges[factor]))
        q[E + edge] = share + u[gap_slot(Q, edge)]
        q[2E + edge] = u[threshold_slot(Q, edge)]
    end
    q
end

"""Constant Jacobian `dq/du` of the canonical lift, shape `3E x P`."""
function lift_jacobian(Q::GaugeQuotient)
    E = Q.edge_count
    J = zeros(3E, Q.parameter_count)
    for edge in 1:E
        node = Q.targets[edge]
        share = 1.0 / Q.factor_count[node]
        J[edge, Q.node_slot[node]] = share
        J[E + edge, Q.node_slot[node]] = share
        J[E + edge, gap_slot(Q, edge)] = 1.0
        J[2E + edge, threshold_slot(Q, edge)] = 1.0
    end
    J
end

"""Jacobian `du/dq` of the quotient map at `q`, shape `P x 3E`; its kernel is the gauge tangent space."""
function quotient_jacobian(Q::GaugeQuotient, q::AbstractVector{<:Real})
    E = Q.edge_count
    J = zeros(Q.parameter_count, 3E)
    weight = zeros(E)
    for edges in Q.factor_edges
        total = logsumexp_values([q[edge] for edge in edges])
        for edge in edges
            weight[edge] = exp(q[edge] - total)
        end
    end
    for edge in 1:E
        node = Q.targets[edge]
        J[Q.node_slot[node], edge] = weight[edge]
        J[gap_slot(Q, edge), E + edge] = 1.0
        for other in Q.factor_edges[Q.edge_factor[edge]]
            J[gap_slot(Q, edge), other] -= weight[other]
        end
        J[threshold_slot(Q, edge), 2E + edge] = 1.0
    end
    J
end

function quotient_names(Q::GaugeQuotient, spec::RegulatorySpec, edge_names::AbstractVector{<:AbstractString})
    names = String[]
    for node in 1:Q.node_count
        Q.node_slot[node] == 0 || push!(names, "log_A[$(spec.node_names[node])]")
    end
    append!(names, ["log_Gtilde[$(name)]" for name in edge_names])
    append!(names, ["log_T[$(name)]" for name in edge_names])
    names
end
