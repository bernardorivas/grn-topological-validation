using Test, ForwardDiff, LinearAlgebra
include(joinpath(@__DIR__, "..", "run_joint_wendy.jl"))

# Two targets with self-regulation, one product and one sum. Integrate the
# complete product over both noises independently of the cached implementation.
const network = RegulatorySpec(["x", "y"], [1,2,1,2], [1,1,2,2],
    [false,true,false,true], [[[1],[2]], [[3,4]]],
    [0.7,1.2], [15.0,12.0,5.0,8.0], fill(0.1,4))
const scales = [0.10,0.08]
const rule = JointWENDy.gaussian_rule()

function production(i, x, y, u)
    a = log(network.gamma[1]) + x
    b = log(network.gamma[2]) + y
    if i == 1
        s = inv(1 + exp(15*(a - u[7])))
        t = inv(1 + exp(-12*(b - u[8])))
        exp(u[1]) * (1 + exp(u[3])*s) * (1 + exp(u[4])*t)
    else
        s = inv(1 + exp(5*(a - u[9])))
        t = inv(1 + exp(-8*(b - u[10])))
        exp(u[2]) * (1 + exp(u[5])*s + exp(u[6])*t)
    end
end

function direct(i, z)
    u = @view z[3:end]
    x = z[1] + (i == 1 ? scales[1]^2 : 0.0)
    y = z[2] + (i == 2 ? scales[2]^2 : 0.0)
    nodes, weights = rule
    smoothed = zero(eltype(z))
    for a in eachindex(nodes), b in eachindex(nodes)
        smoothed += weights[a]*weights[b]*production(i, x+scales[1]*nodes[a], y+scales[2]*nodes[b], u)
    end
    -network.gamma[i] + exp(-z[i] - scales[i]^2/2) * (2*production(i,x,y,u) - smoothed)
end

@testset "Gaussian correction of the log field" begin
    nodes, weights = rule
    @test sum(weights) ≈ 1
    @test dot(nodes.^2, weights) ≈ 1
    @test dot(nodes.^4, weights) ≈ 3
    model = RegulatoryWeakModel(network, "hill", "lognormal"; correction_sigma=scales)
    plain = RegulatoryWeakModel(network, "hill", "lognormal")
    zero_noise = RegulatoryWeakModel(network, "hill", "lognormal"; correction_sigma=zeros(2))
    u = [-0.3,0.1,0.5,-0.7,-0.2,0.8,-0.3,0.2,-0.25,0.1]
    Y = [0.12 -0.04; -0.22 0.3; 5.0 -6.0]
    buffers = PointwiseBuffers(model, size(Y,1))
    pointwise!(buffers, model, Y, u)
    for m in axes(Y,1), i in 1:2
        z = vcat(Y[m,:],u)
        f = z -> direct(i,z)
        D = ForwardDiff.gradient(f,z)
        H = ForwardDiff.hessian(f,z)
        j = model.neighbors[i]
        a = model.parameters[i] .+ 2
        @test isapprox(buffers.F[m,i], f(z); atol=1e-11, rtol=1e-11)
        @test isapprox(buffers.Jy[m,i,:], D[j]; atol=2e-9, rtol=2e-9)
        @test isapprox(buffers.Fu[m,i,:], D[a]; atol=2e-9, rtol=2e-9)
        @test isapprox(buffers.Jyu[m,i,:,:], H[j,a]; atol=1e-7, rtol=1e-7)
    end
    # Reusing a workspace must not accumulate values between evaluations.
    pointwise!(buffers, zero_noise, Y, u)
    original = pointwise!(PointwiseBuffers(plain, size(Y,1)), plain, Y, u)
    for key in (:F, :Jy, :Fu, :Jyu)
        @test isapprox(getfield(buffers,key), getfield(original,key); rtol=1e-8)
    end
    @test_throws ErrorException RegulatoryWeakModel(network,"hill","normal"; correction_sigma=scales)
    @test_throws ErrorException RegulatoryWeakModel(network,"ramp","lognormal"; correction_sigma=scales)
    repeated = deepcopy(network)
    repeated.sources[2] = 1
    @test_throws ErrorException RegulatoryWeakModel(repeated,"hill","lognormal"; correction_sigma=scales)

    # The weak likelihood differentiates both the residual and its covariance.
    t = collect(0.0:0.05:4.0)
    X = exp.(hcat(0.3sin.(t), 0.2cos.(2t)))
    problem = build_problem(network,"hill","lognormal",[t,t],[X,reverse(X,dims=1)];
        sigma=scales, kmax=8, bias_correction=true)
    @test_throws ErrorException build_problem(network,"hill","lognormal",[t],[X]; radius_min=0)
    @test problem.settings["bias_correction"]
    g = similar(u)
    @test isfinite(objective_gradient!(g,problem,u))
    for v in (sin.(1:10), cos.(1:10), Float64.((1:10) .== 7))
        h = 1e-6
        diff = (objective(problem,u+h*v) - objective(problem,u-h*v))/(2h)
        @test isapprox(dot(g,v), diff; rtol=2e-5, atol=1e-4)
    end
    @test_throws ErrorException build_problem(network,"hill","lognormal",[t],[X];
        bias_correction=true, exponent_mode=:data_estimated)
end
