"""
Self-contained weak-form estimator for regulatory networks (WENDy-type weak negative
log-likelihood and IRLS), in gauge-reduced coordinates.

Several independent trajectories share one parameter vector.  Each trajectory is split
into strictly disjoint uniform segments; each segment carries its own orthonormal test
functions, and the joint objective is the sum over these blocks.  Nothing depends on the
WENDy.jl package: derivatives are analytic, evaluation streams over blocks with one small
workspace per block shape, and covariances are computed in the quotient coordinates
u in R^{2E+n} and pushed forward to q = (log L, log(U - L), log T).
"""
module JointWENDy

using LinearAlgebra
using Optim
using Statistics: mean

using ..RegulatoryWENDyBridge: RegulatorySpec, build_rhs

include(joinpath(@__DIR__, "weakform", "quotient.jl"))
include(joinpath(@__DIR__, "weakform", "gaussian.jl"))
include(joinpath(@__DIR__, "weakform", "regulatory_model.jl"))
include(joinpath(@__DIR__, "weakform", "test_functions.jl"))
include(joinpath(@__DIR__, "weakform", "noise.jl"))
include(joinpath(@__DIR__, "weakform", "problem.jl"))
include(joinpath(@__DIR__, "weakform", "solvers.jl"))
include(joinpath(@__DIR__, "weakform", "covariance.jl"))

"""Group finite start results whose quotient coordinates agree to `tolerance`."""
function local_minima(records; tolerance::Float64=1e-3)
    clusters = Vector{Dict{String,Any}}()
    for (index, record) in enumerate(records)
        get(record, "finite", false) || continue
        point = record["u"]
        placed = false
        for cluster in clusters
            if norm(point - cluster["u"], Inf) <= tolerance
                push!(cluster["start_indices"], index - 1)
                cluster["converged"] |= get(record, "converged", false) == true
                placed = true
                break
            end
        end
        placed || push!(clusters, Dict{String,Any}(
            "u" => point,
            "coordinates" => record["coordinates"],
            "objective" => record["objective"],
            "start_indices" => [index - 1],
            "converged" => get(record, "converged", false) == true,
        ))
    end
    sort!(clusters; by=cluster -> cluster["objective"])
    clusters
end

"""
Index of the reported estimate: the lowest objective among converged finite starts, or
among finite starts when none converged.  Also returns whether an unconverged start
reached a lower objective.
"""
function select_best(records)
    finite = [index for (index, record) in enumerate(records) if get(record, "finite", false)]
    isempty(finite) && return nothing, false
    converged = [index for index in finite if get(records[index], "converged", false) == true]
    pool = isempty(converged) ? finite : converged
    best = pool[argmin([records[index]["objective"] for index in pool])]
    lower_unconverged = any(records[index]["objective"] < records[best]["objective"] - 1e-8 for index in finite
        if get(records[index], "converged", false) != true)
    best, lower_unconverged
end

export GaugeQuotient, RegulatoryWeakModel, PointwiseBuffers, WeakProblem, WeakBlock,
    q_to_u, u_to_q, lift_jacobian, quotient_jacobian, quotient_names, gap_slot, threshold_slot,
    pointwise!, reference_rhs, state_count, parameter_count, edge_fraction,
    uniform_segments, raw_uniform_test_functions, raw_nonuniform_test_functions,
    orthonormal_test_functions, quadrature_defect, minimum_radius, trapezoid_weights,
    estimate_noise, effective_exponent, build_problem, objective, objective_gradient!, gradient!,
    objective_parts, block_objective!, block_work, fill_noise_matrix!, fill_residual!, fill_jacobian!,
    residual_count, workspace_bytes, covariance_factors, frozen_system, block_quantities,
    levenberg_marquardt, irls, weak_nll, fit_start, newton_decrement, floored_inverse,
    covariance_record, numerical_hessian, matrix_rows, local_minima, select_best, default_bounds

end
