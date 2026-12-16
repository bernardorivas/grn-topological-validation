# Data-driven noise scale per species.
#
# For independent noise of variance sigma^2, the k-th forward difference has variance
# binomial(2k, k) sigma^2, so d = Delta^k y / sqrt(binomial(2k, k)) estimates sigma; a
# smooth signal contributes about h^k y^(k).  The scale is median(|d|) / 0.67448975
# (MAD of a centered normal).  Orders 4 and 6 are computed on every uniform segment of
# at least 12 points, pooled over trajectories, using only the finest segments (step at
# most 1.5 times the smallest step) when they hold enough differences; the smaller of
# the two orders is reported (a smooth signal only inflates the estimate).

const MAD_NORMAL = 0.6744897501960817

function normalized_differences(values::AbstractVector{Float64}, order::Int)
    d = copy(values)
    for _ in 1:order
        d = diff(d)
    end
    d ./ sqrt(binomial(2order, order))
end

mad_scale(values) = isempty(values) ? NaN : median_value(abs.(values)) / MAD_NORMAL

"""
Per-species noise scales from blocks of `(times, Y)` in the state variable of the noise
model.  Returns `(sigma, diagnostics)`.
"""
function estimate_noise(segments::Vector{<:Tuple{AbstractVector{<:Real},AbstractMatrix{<:Real}}},
        gamma::AbstractVector{<:Real}; minimum_points::Int=12, minimum_differences::Int=40)
    isempty(segments) && error("no data for noise estimation")
    n = size(segments[1][2], 2)
    steps = Float64[]
    for (times, _) in segments
        length(times) >= 2 && push!(steps, median_value(diff(Float64.(times))))
    end
    finest = isempty(steps) ? NaN : minimum(steps)
    sigma = zeros(n)
    diagnostics = Vector{Dict{String,Any}}(undef, n)
    for j in 1:n
        pooled = Dict(4 => Float64[], 6 => Float64[])
        pooled_all = Dict(4 => Float64[], 6 => Float64[])
        for (times, Y) in segments
            length(times) >= minimum_points || continue
            step = median_value(diff(Float64.(times)))
            column = Float64.(Y[:, j])
            for order in (4, 6)
                d = normalized_differences(column, order)
                append!(pooled_all[order], d)
                step <= 1.5 * finest && append!(pooled[order], d)
            end
        end
        source = length(pooled[6]) >= minimum_differences ? pooled : pooled_all
        used_finest = source === pooled
        estimate4 = mad_scale(source[4])
        estimate6 = mad_scale(source[6])
        candidates = filter(isfinite, [estimate4, estimate6])
        chosen = isempty(candidates) ? NaN : minimum(candidates)
        if !isfinite(chosen) || chosen <= 0
            # no usable segment (too short or noiseless): a tiny positive floor keeps S definite
            scale = maximum(abs, reduce(vcat, [Float64.(Y[:, j]) for (_, Y) in segments]); init=1.0)
            chosen = max(1e-8 * scale, 1e-12)
        end
        sigma[j] = chosen
        ratio = (isfinite(estimate4) && isfinite(estimate6) && min(estimate4, estimate6) > 0) ?
            max(estimate4, estimate6) / min(estimate4, estimate6) : NaN
        curvature = isfinite(finest) && finest * gamma[j] > 0.5
        diagnostics[j] = Dict{String,Any}(
            "order4" => estimate4,
            "order6" => estimate6,
            "chosen" => chosen,
            "order_ratio" => ratio,
            "finest_step" => finest,
            "gamma_times_finest_step" => finest * gamma[j],
            "used_finest_segments_only" => used_finest,
            "differences" => length(source[6]),
            "flag_curvature_step" => curvature,
            "flag_orders_disagree" => isfinite(ratio) && ratio > 2.0,
        )
    end
    sigma, diagnostics
end

"""
Effective Hill exponent `d / sqrt(1 + pi (d sigma)^2 / 8)` per edge, with `sigma` the
log-scale noise of the edge's source (probit approximation of the logistic averaged over
normal noise in log x).
"""
effective_exponent(d::Real, sigma::Real) = d / sqrt(1 + pi * (d * sigma)^2 / 8)
