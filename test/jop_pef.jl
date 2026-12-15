using Jets, JetPack, JetPackDSP, Statistics, Test, Random, LinearAlgebra

@testset "PEF - dot product" begin
    Random.seed!(1234)
    nt, nx, ny = 21, 4, 1
    dom = JetSpace(Float64, (nt, nx, ny))
    A = JopNlStreamingPEF1D(; dom)

    m0 = rand(domain(A))
    m = rand(domain(A))
    d = rand(range(A))

    J = jacobian!(A, m0)

    lhs, rhs = dot_product_test(J, m, d)
    @test isapprox((lhs - rhs)/(lhs + rhs), 0.0, atol=1e-7)

    dom = JetSpace(Float64, (nt))
    A = JopNlStreamingPEF1D(; dom)

    m0 = rand(domain(A))
    m = rand(domain(A))
    d = rand(range(A))

    J = jacobian!(A, m0)

    lhs, rhs = dot_product_test(J, m, d)
    @test isapprox((lhs - rhs)/(lhs + rhs), 0.0, atol=1e-7)
end

@testset "PEF - linearization - λ = $λ " for λ in (1e-3, 1)
    Random.seed!(1234)
    nt = 51
    dom = JetSpace(Float64, (nt,))
    A = JopNlStreamingPEF1D(; dom, λ=λ)
    m0 = rand(domain(A))
    δm = rand(domain(A))

    Fm0 = A * m0
    J = jacobian!(A, m0)
    Jδm = J * δm

    μs = [1.0, 0.1, 0.01, 0.001, 0.0001]
    e0 = [norm(A*(m0 .+ μ .* δm) -  Fm0)                for μ in μs]   # O(μ)
    e1 = [norm(A*(m0 .+ μ .* δm) .- Fm0 .- μ .* Jδm)    for μ in μs]   # O(μ²)

    # Check that e0 decays linearly
    rate = log2(e0[1] / e0[end]) / log2(μs[1] / μs[end])
    @test abs(rate - 1) < 0.1

    # Check that e1 decays quadratically
    rate = log2(e1[1] / e1[end]) / log2(μs[1] / μs[end])
    @test abs(rate - 2) < 0.1
end

@testset "PEF - gradient" begin
    Random.seed!(1234)
    nt = 51
    dom = JetSpace(Float64, (nt,))

    λs = [1.0, 0.1, 0.01, 0.001, 0.0001]
    e = []

    for λ in λs
        A = JopNlStreamingPEF1D(; dom, λ=λ)
        m = rand(domain(A))

        J = jacobian!(A, m)
        g = J' * (A * m)

        function misfit(x)
            0.5 * norm((A * x))^2
        end

        μs = [1.0, 0.1, 0.01, 0.001, 0.0001, 0.00001]
        g_fd = zeros(nt, length(μs))
        mi = zeros(nt)
        phi0 = misfit(m)
        for ie = 1:length(μs)
            for i = 1:nt
                mi .= m
                mi[i] += μs[ie]
                phi = misfit(mi)
                g_fd[i,ie] = (phi - phi0) / μs[ie]
            end
        end

        error = [norm(g .- g_fd[:,ie]) ./ (norm(g) + norm(g_fd[:,ie])) for ie in 1:length(μs)]
        push!(e, minimum(error))
    end
    @test all(e .< 1e-4)
end

@testset "PEF 1D - 2D parity" begin
    Random.seed!(1234)
    nt, nx, ny = 21, 5, 3
    dom = JetSpace(Float64, (nt, nx, ny))
    n1 = 7
    A = JopNlStreamingPEF2D(; dom, n1 = n1, n2 = 1, λ1 = 0.1, λ2 = 0)
    B = JopNlStreamingPEF1D(; dom, n = div(n1,2), λ = 0.1) # the number of active coefficients is actually n1/2

    m = rand(domain(A))
    d1 = A * m
    d2 = B * m
    error = norm(d1 - d2) / (norm(d1) + norm(d2))
    @test error < 1e-7
end

@testset "PEF 1D - 2D transpose parity" begin
    Random.seed!(1234)
    nt, nx, ny = 21, 5, 3
    dom = JetSpace(Float64, (nx, nt, ny))
    n2 = 7
    A = JopNlStreamingPEF2D(; dom, n1 = 1, n2 = n2, λ1 = 0, λ2 = 0.1)
    dom2 = JetSpace(Float64, (nt, nx, ny))
    B = JopNlStreamingPEF1D(; dom=dom2, n = n2-1, λ = 0.1) # the number of active coefficients is actually n2-1

    m = rand(domain(A))
    d1 = A * m
    d2 = B * permutedims(m, (2, 1, 3))
    error = norm(d1 - permutedims(d2, (2, 1, 3))) / (norm(d1) + norm(d2))
    @test error < 1e-7
end

# straightforward (slow, no shared code with the operators) reference implementation of the streaming 2D PEF:
# the filter is estimated from the 2D slice `v` and applied to the 2D slice `u` (the non-linear operator is the case u = v)
function pef2d_reference(v::AbstractMatrix{T}, u::AbstractMatrix{T}; n1, n2, λ1, λ2) where {T}
    nt, nx = size(v)
    hn = div(n1, 2)
    λ12, λ22 = T(λ1)^2, T(λ2)^2
    λ = λ12 + λ22
    xpad = zeros(T, 2*n1 + nt, n2 + nx); xpad[n1+1:n1+nt, n2+1:end] .= v
    upad = zeros(T, 2*n1 + nt, n2 + nx); upad[n1+1:n1+nt, n2+1:end] .= u
    f1 = zeros(T, n1, n2)
    f2 = zeros(T, n1, n2, nt)    # filter of the previous trace at the same time sample
    d = similar(u)
    for i2 = 1:nx
        fill!(f1, 0)
        for i1 = 1:nt
            rows, cols = n1+i1-hn:2*n1+i1-1-hn, i2+1:n2+i2
            xv = xpad[rows, cols]
            fbar = (λ12 .* f1 .+ λ22 .* f2[:, :, i1]) ./ λ
            xTx = sum(abs2, xv) - sum(abs2, xv[hn+1:end, end])      # the inactive coefficients are not part of the estimate
            xTf = sum(xv .* fbar)
            f1 = fbar .- (xpad[n1+i1, n2+i2] + xTf) / (λ + xTx) .* xv
            f1[hn+1:end, end] .= 0
            f2[:, :, i1] .= f1
            d[i1, i2] = upad[n1+i1, n2+i2] + sum(upad[rows, cols] .* f1)
        end
    end
    d
end

function pef2d_reference(v::AbstractArray{T}, u::AbstractArray{T}; kwargs...) where {T}
    d = similar(u)
    for I in CartesianIndices(size(v)[3:end])
        d[:, :, I.I...] .= pef2d_reference(v[:, :, I.I...], u[:, :, I.I...]; kwargs...)
    end
    d
end

@testset "PEF2D - non-linear and linear operators match a reference implementation, n1=$n1, n2=$n2, dims=$dims" for (n1, n2) in ((7,3), (6,4), (1,3), (5,1), (4,2), (1,1)), dims in ((21,6), (21,6,3))
    Random.seed!(1234)
    kw = (; n1=n1, n2=n2, λ1=0.3, λ2=0.2)
    v = rand(dims...)
    u = rand(dims...)       # data that the filter is NOT estimated from

    N = JopNlStreamingPEF2D(; dom=JetSpace(Float64, dims), kw...)
    @test N * v ≈ pef2d_reference(v, v; kw...) rtol=1e-12

    A = JopStreamingPEF2D(v; kw...)
    @test A * u ≈ pef2d_reference(v, u; kw...) rtol=1e-12
end

@testset "PEF2D non-linear - scratch memory does not scale with the number of thread slots" begin
    Random.seed!(1234)
    nt, nx = 100, 8
    n1, n2 = 7, 3
    m = rand(nt, nx); δm = rand(nt, nx); δd = rand(nt, nx)
    N = JopNlStreamingPEF2D(; dom=JetSpace(Float64, nt, nx), n1=n1, n2=n2, λ1=0.3, λ2=0.2)
    J = jacobian!(N, copy(m))
    J' * δd; J * δm; N * m                       # compile
    # filter history of one slice (f1 and fbar), which is what the adjoint needs, plus a margin for everything else (about 2.2x in total).
    # With scratch memory per thread slot this would be Threads.maxthreadid() times larger
    per_slice = 2 * n1 * n2 * nt * nx * sizeof(Float64)
    @test @allocated(J' * δd) < 4 * per_slice
    @test @allocated(J * δm) < per_slice
    @test @allocated(N * m) < per_slice
end

@testset "PEF2D non-linear - adjoint does not depend on the checkpoint stride, dims=$dims" for dims in ((21, 7), (21, 10), (21, 11, 3))
    Random.seed!(1234)
    kw = (; n1=7, n2=3, λ1=0.3, λ2=0.2)
    m = rand(dims...); δd = rand(dims...)

    N = JopNlStreamingPEF2D(; dom=JetSpace(Float64, dims), kw...)
    ref = jacobian!(N, copy(m))' * δd                # default stride, round(sqrt(nx))

    # strides that give blocks of 1 trace, uneven last blocks, a single block, and more than nx
    @testset "stride=$stride" for stride in (1, 2, 3, 4, dims[2] - 1, dims[2], dims[2] + 5)
        M = JopNlStreamingPEF2D(; dom=JetSpace(Float64, dims), kw..., ckpt_stride=stride)
        @test jacobian!(M, copy(m))' * δd == ref
    end
end

# the result does not depend on the stride, so the test above cannot tell whether the stride is used at all. The memory does depend on it:
# the adjoint keeps about nx/K checkpoints plus K+1 filter histories of one trace, which is smallest for K = sqrt(nx)
@testset "PEF2D non-linear - checkpoint stride controls the memory of the adjoint" begin
    Random.seed!(1234)
    nt, nx = 200, 16
    n1, n2 = 7, 3
    m = rand(nt, nx); δd = rand(nt, nx)
    history = n1 * n2 * nt * sizeof(Float64)         # filter history of one trace

    function adjoint_bytes(stride)
        N = JopNlStreamingPEF2D(; dom=JetSpace(Float64, nt, nx), n1=n1, n2=n2, λ1=0.3, λ2=0.2, ckpt_stride=stride)
        J = jacobian!(N, copy(m))
        J' * δd                                      # compile
        @allocated J' * δd
    end

    default = adjoint_bytes(0)                       # K = sqrt(16) = 4, i.e., 3 checkpoints + 5 histories
    @test adjoint_bytes(4) ≈ default rtol=0.01       # the same K as the default
    @test adjoint_bytes(1) > default + 5 * history   # 15 checkpoints + 2 histories
    @test adjoint_bytes(nx) > default + 5 * history  # no checkpoints, but 17 histories
end

@testset "PEF2D non-linear - invalid checkpoint stride" begin
    dom = JetSpace(Float64, 21, 7)
    @test_throws AssertionError JopNlStreamingPEF2D(; dom, ckpt_stride=-1)
    @test_throws AssertionError JopStreamingPEF2D(; dom, ckpt_stride=-5)
    @test size(domain(JopNlStreamingPEF2D(; dom, ckpt_stride=0))) == (21, 7)      # 0 is the default and is valid
    # the linear operator has no checkpointing, so the argument is not accepted
    @test_throws MethodError JopStreamingPEF2D(rand(21, 7); ckpt_stride=2)
end

# the linear operator applied to the data its filter is estimated from must reproduce the non-linear operator
@testset "PEF2D linear - matches non-linear operator, n1=$n1, n2=$n2, dims=$dims" for (n1, n2) in ((7,3), (6,4), (1,3), (5,1), (4,2), (1,1)), dims in ((21,6), (21,6,3))
    Random.seed!(1234)
    v = rand(dims...)
    kw = (; n1=n1, n2=n2, λ1=0.3, λ2=0.2)
    A = JopStreamingPEF2D(v; kw..., save_pef=true)
    N = JopNlStreamingPEF2D(; dom=JetSpace(Float64, dims), kw..., save_pef=true)

    @test norm(A * v - N * v) / norm(N * v) < 1e-12
    @test state(A).pef ≈ state(N).pef

    m = rand(domain(A))
    d = rand(range(A))
    lhs, rhs = dot_product_test(A, m, d)
    @test isapprox((lhs - rhs)/(lhs + rhs), 0.0, atol=1e-7)
end

@testset "PEF2D linear - non-contiguous input" begin
    Random.seed!(1234)
    vfull = rand(21, 20, 3)
    v = @view vfull[:, 5:14, :]    # a frame of a larger gather, as used when applying the PEF per frame
    A = JopStreamingPEF2D(v; n1=7, n2=3, λ1=0.3, λ2=0.2)
    B = JopStreamingPEF2D(copy(v); n1=7, n2=3, λ1=0.3, λ2=0.2)

    m = rand(domain(A))
    @test A * m ≈ B * m
    @test A' * m ≈ B' * m
end

@testset "PEF2D - dot product" begin
    Random.seed!(1234)
    nt, nx, ny = 21, 11, 3
    dom = JetSpace(Float64, (nt, nx, ny))
    A = JopNlStreamingPEF2D(; dom)

    m0 = rand(domain(A))
    m = rand(domain(A))
    d = rand(range(A))

    J = jacobian!(A, m0)

    lhs, rhs = dot_product_test(J, m, d)
    @test isapprox((lhs - rhs)/(lhs + rhs), 0.0, atol=1e-7)

    dom = JetSpace(Float64, (nt,nx))
    A = JopNlStreamingPEF2D(; dom)

    m0 = rand(domain(A))
    m = rand(domain(A))
    d = rand(range(A))

    J = jacobian!(A, m0)

    lhs, rhs = dot_product_test(J, m, d)
    @test isapprox((lhs - rhs)/(lhs + rhs), 0.0, atol=1e-7)
end

@testset "PEF2D - linearization - λ = $λ " for λ in (1e-3, 1)
    Random.seed!(1234)
    nt, nx = 51, 21
    dom = JetSpace(Float64, (nt, nx))
    A = JopNlStreamingPEF2D(; dom, λ1=λ, λ2=λ)
    m0 = rand(domain(A))
    δm = rand(domain(A))

    Fm0 = A * m0
    J = jacobian!(A, m0)
    Jδm = J * δm

    μs = [0.1, 0.01, 0.001, 0.0001]
    e0 = [norm(A*(m0 .+ μ .* δm) -  Fm0)                for μ in μs]   # O(μ)
    e1 = [norm(A*(m0 .+ μ .* δm) .- Fm0 .- μ .* Jδm)    for μ in μs]   # O(μ²)

    # Check that e0 decays linearly
    rate = log2(e0[1] / e0[end]) / log2(μs[1] / μs[end])
    @test abs(rate - 1) < 0.1

    # Check that e1 decays quadratically
    rate = log2(e1[1] / e1[end]) / log2(μs[1] / μs[end])
    @test abs(rate - 2) < 0.1
end

@testset "PEF2D - gradient" begin
    Random.seed!(1234)
    nt, nx = 51, 21
    dom = JetSpace(Float64, (nt, nx))

    λs = [1.0, 0.1, 0.01, 0.001]
    e = []

    for λ in λs
        A = JopNlStreamingPEF2D(; dom, λ1=λ, λ2=λ)
        m = rand(domain(A))

        J = jacobian!(A, m)
        g = J' * (A * m)

        function misfit(x)
            0.5 * norm((A * x))^2
        end

        μs = [1.0, 0.1, 0.01, 0.001, 0.0001, 0.00001]
        g_fd = zeros(nt, nx, length(μs))
        mi = zeros(nt, nx)
        phi0 = misfit(m)
        for ie = 1:length(μs)
            for j = 1:nx
                for i = 1:nt
                    mi .= m
                    mi[i, j] += μs[ie]
                    phi = misfit(mi)
                    g_fd[i, j, ie] = (phi - phi0) / μs[ie]
                end
            end
        end

        error = [norm(g .- g_fd[:, :, ie]) ./ (norm(g) + norm(g_fd[:, :, ie])) for ie in 1:length(μs)]
        push!(e, minimum(error))
    end
    @test all(e .< 1e-4)
end

@testset "PEF linear - dot product" begin
    Random.seed!(1234)
    nt, nx, ny = 21, 4, 1
    dom = JetSpace(Float64, (nt, nx, ny))
    v = rand(dom)
    A = JopStreamingPEF1D(v)

    m = rand(domain(A))
    d = rand(range(A))

    lhs, rhs = dot_product_test(A, m, d)
    @test isapprox((lhs - rhs)/(lhs + rhs), 0.0, atol=1e-7)

    dom = JetSpace(Float64, (nt))
    v = rand(dom)
    A = JopStreamingPEF1D(v)

    m = rand(domain(A))
    d = rand(range(A))

    lhs, rhs = dot_product_test(A, m, d)
    @test isapprox((lhs - rhs)/(lhs + rhs), 0.0, atol=1e-7)
end

@testset "PEF2D linear - dot product" begin
    Random.seed!(1234)
    nt, nx, ny = 21, 11, 3
    dom = JetSpace(Float64, (nt, nx, ny))
    v = rand(dom)
    A = JopStreamingPEF2D(v)

    m = rand(domain(A))
    d = rand(range(A))

    lhs, rhs = dot_product_test(A, m, d)
    @test isapprox((lhs - rhs)/(lhs + rhs), 0.0, atol=1e-7)

    dom = JetSpace(Float64, (nt,nx))
    v = rand(dom)
    A = JopStreamingPEF2D(v)

    m = rand(domain(A))
    d = rand(range(A))

    lhs, rhs = dot_product_test(A, m, d)
    @test isapprox((lhs - rhs)/(lhs + rhs), 0.0, atol=1e-7)
end

@testset "PEF linear 1D - 2D parity" begin
    Random.seed!(1234)
    nt, nx, ny = 21, 5, 3
    dom = JetSpace(Float64, (nt, nx, ny))
    n1 = 7
    v = rand(dom)
    A = JopStreamingPEF2D(v; n1 = n1, n2 = 1, λ1 = 0.1, λ2 = 0)
    B = JopStreamingPEF1D(v; n = div(n1,2), λ = 0.1) # the number of active coefficients is actually n1/2

    m = rand(domain(A))
    d1 = A * m
    d2 = B * m
    error = norm(d1 - d2) / (norm(d1) + norm(d2))
    @test error < 1e-7
end

@testset "PEF linear 1D - 2D transpose parity" begin
    Random.seed!(1234)
    nt, nx, ny = 21, 5, 3
    dom = JetSpace(Float64, (nx, nt, ny))
    n2 = 7
    v = rand(dom)
    A = JopStreamingPEF2D(v; n1 = 1, n2 = n2, λ1 = 0, λ2 = 0.1)
    B = JopStreamingPEF1D(permutedims(v, (2, 1, 3)); n = n2-1, λ = 0.1) # the number of active coefficients is actually n2-1

    m = rand(domain(A))
    d1 = A * m
    d2 = B * permutedims(m, (2, 1, 3))
    error = norm(d1 - permutedims(d2, (2, 1, 3))) / (norm(d1) + norm(d2))
    @test error < 1e-7
end