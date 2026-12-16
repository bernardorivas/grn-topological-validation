# For a log observation Y with independent noise of variance v, evaluate
# exp(-Y_i-v_i/2) (2I-P_v) p_i(Y+v_i e_i). The smoothing P_v factors over
# independent sources. The subtraction is performed on whole production terms.
struct GaussianHill
    nodes::Vector{Float64}
    weights::Vector{Float64}
    coefficients::Vector{NTuple{6,Float64}}
end

# The 64-node rule is for a standard normal random variable.
function gaussian_rule()
    eig = eigen(SymTridiagonal(zeros(64), sqrt.(Float64.(1:63))))
    eig.values, eig.vectors[1, :].^2
end

function gaussian_moments(z, nodes, weights)
    value = slope = curvature = 0.0
    for k in eachindex(nodes)
        s, c = logistic_pair(z + nodes[k])
        value += weights[k] * s
        slope += weights[k] * s * c
        curvature += weights[k] * s * c * (c - s)
    end
    value, slope, curvature
end

# Cache the convolution as a C² quintic Hermite interpolant on the negative
# half-axis. Use reflection for positive logits and direct quadrature in the tail.
const LOGIT_STEP = 1 / 32
function GaussianHill(width, rule)
    nodes = rule[1] .* width
    weights = rule[2]
    h = LOGIT_STEP
    table = NTuple{6,Float64}[]
    a, b, c = gaussian_moments(0.0, nodes, weights)
    for j in 1:2048
        u, v, w = gaussian_moments(-j*h, nodes, weights)
        b0, c0 = -h*b, h*h*c/2
        r, s, t = u - a - b0 - c0, -h*v - b0 - 2c0, h*h*w - 2c0
        push!(table, (a, b0, c0, 10r - 4s + t/2, -15r + 7s - t, 6r - 3s + t/2))
        a, b, c = u, v, w
    end
    GaussianHill(nodes, weights, table)
end

@inline function smooth_fraction(table::GaussianHill, z, d)
    x = abs(z) / LOGIT_STEP
    if x < length(table.coefficients)
        k = floor(Int, x)
        a, b, c, e, f, g = @inbounds table.coefficients[k + 1]
        r = x - k
        value = evalpoly(r, (a,b,c,e,f,g))
        slope = -evalpoly(r, (b,2c,3e,4f,5g)) / LOGIT_STEP
        curvature = evalpoly(r, (2c,6e,12f,20g)) / LOGIT_STEP^2
        if z > 0
            value = 1 - value
            curvature = -curvature
        end
    else
        value, slope, curvature = gaussian_moments(z, table.nodes, table.weights)
    end
    value, d*slope, -d*slope, -d*d*curvature
end
