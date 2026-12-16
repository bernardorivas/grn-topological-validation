# Walls of a DSGRN region as functions of the quotient coordinates `u`.
#
# A wall is one inequality `lower < upper` with a threshold on one side: `kind = "threshold"`
# is `T_e = T_o`, `kind = "combination"` is `T_e = prod_f sum_{(e, level) in f} v` (one input
# combination of a node, `v` the low or the high value of an edge).  `wall_constraint` returns
# `u -> (log T_e - log(other side), gradient)`; the sign that makes the inequality hold is kept
# by the caller.

"""Log of an input combination prod_f sum_{(e, level)} v and its gradient in q."""
function wall_combination(q, factors, E)
    value = 0.0
    gradient = zeros(length(q))
    for factor in factors
        total = 0.0
        partial = zeros(length(q))
        for (edge, level) in factor
            low = exp(q[edge])
            total += low
            partial[edge] += low
            if level != "L"
                gap = exp(q[E + edge])
                total += gap
                partial[E + edge] += gap
            end
        end
        value += log(total)
        gradient .+= partial ./ total
    end
    value, gradient
end

"""Wall of a request (0-based edges) as a named tuple with 1-based edges."""
function parse_wall(item)
    threshold = String(item.kind) == "threshold"
    (kind=String(item.kind), threshold_edge=Int(item.threshold_edge) + 1,
        other_edge=threshold ? Int(item.other_edge) + 1 : 0,
        factors=threshold ? Vector{Tuple{Int,String}}[] :
            [[(Int(edge) + 1, String(level)) for (edge, level) in factor] for factor in item.factors])
end

function wall_constraint(wall, Q)
    J = lift_jacobian(Q)
    index = threshold_slot(Q, wall.threshold_edge)
    function (u)
        gradient = zeros(length(u))
        gradient[index] = 1.0
        if wall.kind == "threshold"
            other = threshold_slot(Q, wall.other_edge)
            gradient[other] -= 1.0
            return u[index] - u[other], gradient
        end
        value, gq = wall_combination(u_to_q(Q, u), wall.factors, Q.edge_count)
        u[index] - value, gradient .- J' * gq
    end
end
