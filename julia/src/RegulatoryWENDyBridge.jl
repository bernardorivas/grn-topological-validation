module RegulatoryWENDyBridge

using DelimitedFiles
using JSON3

const BUNDLE_SCHEMA = "pinn-dsgrn.wendy-bundle.v1"
const JOINT_BUNDLE_SCHEMA = "pinn-dsgrn.wendy-bundle.v2"
# v3: like v2, but times may be non-uniform (piecewise-uniform designs) and may differ
# between trajectories (`times_files`, one per trajectory, instead of `times_file`).
const JOINT_BUNDLE_SCHEMA_V3 = "pinn-dsgrn.wendy-bundle.v3"
const JOINT_BUNDLE_SCHEMAS = (JOINT_BUNDLE_SCHEMA, JOINT_BUNDLE_SCHEMA_V3)
const RESULT_SCHEMA = "pinn-dsgrn.wendy-result.v1"
const JOINT_RESULT_SCHEMA = "pinn-dsgrn.wendy-joint-result.v2"

struct RegulatorySpec
    node_names::Vector{String}
    sources::Vector{Int}
    targets::Vector{Int}
    activating::Vector{Bool}
    logic::Vector{Vector{Vector{Int}}}
    gamma::Vector{Float64}
    hill_exponent::Vector{Float64}
    ramp_width::Vector{Float64}
end

function load_manifest(bundle::AbstractString)
    path = joinpath(bundle, "manifest.json")
    isfile(path) || error("WENDy bundle is missing manifest.json: $bundle")
    manifest = JSON3.read(read(path, String))
    String(manifest.schema) in (BUNDLE_SCHEMA, JOINT_BUNDLE_SCHEMA, JOINT_BUNDLE_SCHEMA_V3) ||
        error("unsupported WENDy bundle schema: $(manifest.schema)")
    manifest
end

function regulatory_spec(manifest)
    sources = [Int(edge.source) + 1 for edge in manifest.edges]
    targets = [Int(edge.target) + 1 for edge in manifest.edges]
    activating = [Bool(edge.activating) for edge in manifest.edges]
    logic = [
        [[Int(edge_index) + 1 for edge_index in factor] for factor in factors]
        for factors in manifest.logic
    ]
    RegulatorySpec(
        String.(manifest.state_names),
        sources,
        targets,
        activating,
        logic,
        Float64.(manifest.gamma),
        Float64.(manifest.hill_exponent),
        Float64.(manifest.ramp_width),
    )
end

"""Regulatory RHS in log-(L,U-L,T) coordinates (generic in the number type)."""
function build_rhs(spec::RegulatorySpec, family::AbstractString)
    family in ("hill", "ramp") || error("family must be hill or ramp")
    E = length(spec.sources)
    D = length(spec.node_names)

    function f!(du, u, p, _t)
        length(p) == 3E || error("expected $(3E) transformed parameters")
        signals = similar(p, E)
        for edge in 1:E
            source = spec.sources[edge]
            low = exp(p[edge])
            gap = exp(p[E + edge])
            threshold = exp(p[2E + edge]) / spec.gamma[source]
            active = if family == "hill"
                # Equal to u^d / (theta^d + u^d) for u > 0; this form cannot
                # overflow to Inf/Inf when an optimizer proposes a huge theta.
                exponent = spec.hill_exponent[edge]
                ratio = threshold / u[source]
                one(ratio) / (one(ratio) + ratio^exponent)
            else
                width = spec.ramp_width[edge]
                scaled = (u[source] - (threshold - width)) / (2 * width)
                clamp(scaled, zero(scaled), one(scaled))
            end
            fraction = spec.activating[edge] ? active : one(active) - active
            signals[edge] = low + gap * fraction
        end

        for node in 1:D
            production = one(signals[1])
            for factor in spec.logic[node]
                factor_sum = zero(signals[1])
                for edge in factor
                    factor_sum += signals[edge]
                end
                production *= factor_sum
            end
            du[node] = -spec.gamma[node] * u[node] + production
        end
        nothing
    end
    f!
end

function read_times(bundle::AbstractString, manifest)
    vec(Float64.(readdlm(joinpath(bundle, String(manifest.times_file)), ',')))
end

"""One time vector per trajectory: `times_files` (v3) or the common `times_file`."""
function trajectory_times(bundle::AbstractString, manifest)
    count = length(manifest.trajectory_files)
    if haskey(manifest, :times_files) && !isnothing(manifest.times_files)
        files = String.(manifest.times_files)
        length(files) == count || error("times_files must list one file per trajectory")
        return [vec(Float64.(readdlm(joinpath(bundle, file), ','))) for file in files]
    end
    common = read_times(bundle, manifest)
    [common for _ in 1:count]
end

function read_trajectory(bundle::AbstractString, filename::AbstractString, state_count::Int)
    values = Float64.(readdlm(joinpath(bundle, filename), ','))
    ndims(values) == 1 && (values = reshape(values, :, state_count))
    size(values, 2) == state_count ||
        error("trajectory $filename has $(size(values, 2)) states, expected $state_count")
    values
end

export BUNDLE_SCHEMA, JOINT_BUNDLE_SCHEMA, JOINT_BUNDLE_SCHEMA_V3, JOINT_BUNDLE_SCHEMAS,
    JOINT_RESULT_SCHEMA, RESULT_SCHEMA, RegulatorySpec, build_rhs, load_manifest, read_times,
    read_trajectory, regulatory_spec, trajectory_times

end
