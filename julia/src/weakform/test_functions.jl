# Test functions and quadrature for the weak form.
#
# A trajectory is split into strictly disjoint uniform segments; every test
# function is supported inside one segment and vanishes, with its derivative,
# at the ends of its support.  For a uniform segment the trapezoidal rule then
# has no endpoint corrections up to the order at which phi vanishes: by the
# Euler-Maclaurin formula its error for the integrand (phi x)' is of order h^p for
# phi = (1 - s^2)^p with p even, with h the step relative to the half-width.  At
# the minimum half-width of 6 steps the measured integration-by-parts defect on
# smooth probes is 6e-5 for p = 6 and 8e-7 for p = 10; p = 10 is the default.

"""Bump `(1 - s^2)^p` on `[-1, 1]` and its derivative in `s`."""
@inline function bump(s::Float64, p::Int)
    abs(s) >= 1 && return 0.0, 0.0
    base = 1.0 - s * s
    value = base^p
    value, -2.0 * p * s * base^(p - 1)
end

"""
Split `times` into maximal runs of equal steps.  Consecutive runs share no
observation: the step that joins two runs belongs to neither, so segment noise
is independent.  Returns a vector of index ranges.
"""
function uniform_segments(times::AbstractVector{<:Real}; rtol::Float64=1e-6)
    M = length(times)
    M >= 2 || return [1:M]
    steps = diff(Float64.(times))
    all(>(0), steps) || error("observation times must be strictly increasing")
    tolerance = rtol * median_value(steps)
    segments = UnitRange{Int}[]
    start = 1
    while start <= M
        stop = start
        while stop < M && abs(steps[stop] - steps[start]) <= tolerance
            stop += 1
        end
        push!(segments, start:stop)
        start = stop + 1
    end
    segments
end

function median_value(values)
    sorted = sort(collect(Float64, values))
    count = length(sorted)
    isodd(count) ? sorted[(count + 1) ÷ 2] : 0.5 * (sorted[count ÷ 2] + sorted[count ÷ 2 + 1])
end

"""Smallest half-width (in grid steps) for a uniform segment of `M` points."""
minimum_radius(M::Int; radius_min::Int=6) = M >= 15 ? radius_min : min(radius_min, max(2, fld(M - 1, 4)))

"""
Raw test functions on a uniform segment of `M` points with step `dt`: bumps of
dyadic half-widths `rmin, 2 rmin, ...` up to `fld(M - 1, 2)` steps, centered on
grid points spaced by half a radius, each supported inside the segment.  Rows
are scaled by the trapezoidal weight `dt` (the bumps vanish at the ends of
their support, so no endpoint weight is halved) and then normalized to unit
Euclidean norm, row pairs `(V, V')` together.
"""
function raw_uniform_test_functions(M::Int, dt::Float64; radius_min::Int=6, power::Int=10)
    rmin = minimum_radius(M; radius_min=radius_min)
    rmax = fld(M - 1, 2)
    rmax >= 1 || return zeros(0, M), zeros(0, M), Int[]
    rmin = min(rmin, rmax)
    radii = Int[]
    radius = rmin
    while radius <= rmax
        push!(radii, radius)
        radius *= 2
    end
    rows_V = Vector{Vector{Float64}}()
    rows_Vp = Vector{Vector{Float64}}()
    for radius in radii
        spacing = max(1, fld(radius, 2))
        first_center = radius + 1
        last_center = M - radius
        last_center >= first_center || continue
        span = last_center - first_center
        count = fld(span, spacing) + 1
        # spread the centers evenly over the admissible range
        centers = count == 1 ? [fld(first_center + last_center, 2)] :
            unique(round.(Int, range(first_center, last_center; length=count)))
        half_width = radius * dt
        for center in centers
            v = zeros(M)
            vp = zeros(M)
            for m in (center - radius):(center + radius)
                s = (m - center) / radius
                value, derivative = bump(s, power)
                v[m] = value * dt
                vp[m] = derivative / half_width * dt
            end
            scale = norm(v)
            scale > 0 || continue
            push!(rows_V, v ./ scale)
            push!(rows_Vp, vp ./ scale)
        end
    end
    isempty(rows_V) && return zeros(0, M), zeros(0, M), radii
    permutedims(reduce(hcat, rows_V)), permutedims(reduce(hcat, rows_Vp)), radii
end

"""Composite trapezoidal weights on an arbitrary increasing grid."""
function trapezoid_weights(times::AbstractVector{<:Real})
    M = length(times)
    w = zeros(M)
    M == 1 && return w
    for m in 1:(M - 1)
        h = times[m + 1] - times[m]
        w[m] += h / 2
        w[m + 1] += h / 2
    end
    w
end

"""
Raw test functions on a non-uniform grid: bumps centered at observation times
with half-widths from twice the median step up to half the span, supported
inside the grid, weighted by composite trapezoidal weights.  This is a
fallback with only first-order quadrature accuracy.
"""
function raw_nonuniform_test_functions(times::AbstractVector{<:Real}; power::Int=10)
    t = Float64.(times)
    M = length(t)
    M >= 3 || return zeros(0, M), zeros(0, M), Float64[]
    w = trapezoid_weights(t)
    span = t[end] - t[1]
    smallest = 2 * median_value(diff(t))
    largest = span / 2
    widths = Float64[]
    width = min(smallest, largest)
    while width <= largest * (1 + 1e-12)
        push!(widths, width)
        width *= 2
    end
    rows_V = Vector{Vector{Float64}}()
    rows_Vp = Vector{Vector{Float64}}()
    for width in widths, center in t
        (center - width >= t[1] - 1e-12 && center + width <= t[end] + 1e-12) || continue
        v = zeros(M)
        vp = zeros(M)
        inside = 0
        for m in 1:M
            s = (t[m] - center) / width
            abs(s) < 1 || continue
            inside += 1
            value, derivative = bump(s, power)
            v[m] = value * w[m]
            vp[m] = derivative / width * w[m]
        end
        inside >= 3 || continue
        scale = norm(v)
        scale > 0 || continue
        push!(rows_V, v ./ scale)
        push!(rows_Vp, vp ./ scale)
    end
    isempty(rows_V) && return zeros(0, M), zeros(0, M), widths
    permutedims(reduce(hcat, rows_V)), permutedims(reduce(hcat, rows_Vp)), widths
end

"""
Orthonormalize raw test functions: with `V_raw = U Σ W'`, keep the singular
values above `rtol * s_max` (at most `kmax`) and return `W_r'` and
`Σ_r^-1 U_r' V'_raw`.  Each kept row pair is a linear combination of raw pairs,
so the discrete integration-by-parts identity is preserved row by row.
"""
function orthonormal_test_functions(V::AbstractMatrix, Vp::AbstractMatrix; kmax::Int=20, rtol::Float64=1e-10)
    size(V, 1) == 0 && return zeros(0, size(V, 2)), zeros(0, size(V, 2))
    decomposition = svd(V)
    values = decomposition.S
    keep = count(>(rtol * values[1]), values)
    keep = min(keep, kmax)
    transform = Diagonal(1 ./ values[1:keep]) * decomposition.U[:, 1:keep]'
    Matrix(decomposition.Vt[1:keep, :]), transform * Vp
end

"""
Relative integration-by-parts defect `max_k |(V x' + V' x)_k| / max_k |(V x')_k|`
for smooth probes on the segment (sines with one to four periods over the
span, and a cubic); the largest value over the probes.
"""
function quadrature_defect(V::AbstractMatrix, Vp::AbstractMatrix, times::AbstractVector{<:Real})
    size(V, 1) == 0 && return 0.0
    t = Float64.(times)
    span = max(t[end] - t[1], eps())
    worst = 0.0
    probes = Tuple{Vector{Float64},Vector{Float64}}[]
    for periods in 1:4
        omega = 2pi * periods / span
        push!(probes, (sin.(omega .* (t .- t[1]) .+ 0.3), omega .* cos.(omega .* (t .- t[1]) .+ 0.3)))
    end
    s = (t .- t[1]) ./ span
    push!(probes, (s .^ 3 .- 0.5 .* s, (3 .* s .^ 2 .- 0.5) ./ span))
    for (x, xdot) in probes
        a = V * xdot
        b = Vp * x
        scale = max(maximum(abs, a), maximum(abs, b), eps())
        worst = max(worst, maximum(abs, a .+ b) / scale)
    end
    worst
end
