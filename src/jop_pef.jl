"""
    A = JopStreamingPEF1D(; dom, n=7, λ=1e-1, save_pef = false)

Apply a 1D streaming prediction error filter (PEF) along the first dimension. \\
The filter is estimated and applied on the fly.
Reference: https://doi.org/10.1190/geo2023-0646.1

Arguments:
- 'dom :: JetSpace{T}': domain (and range) of the operator
- 'n :: Int': number of active samples in the PEF (default: 7). The leading sample of the PEF is always 1 (implicitly).
- 'λ :: Real': regularization parameter for the PEF estimation (default: 1e-1)
- 'save_pef :: Bool': whether to save the PEF coefficients at the end of each stream in the non-linear forward mode (default: false)

Forward mode returns:
- 'd :: AbstractArray{T}` containing filtered input with same shape as `dom`

Effective filter shape:
|1|f1|f2|f3|...|fn|

Note: the operator is non-linear, so the gradient of `1/2||A(m)||^2` given in Jon Claerbout's short book "Data Fitting with Nonstationary Statistics" Chapter 3 (effectively A|ₘ'*A(m)) is incorrect.\\
It is only exact when `λ` is zero (no regularization). In the more general case, it will be missing a correction term that accounts for the variation of the filter coefficients with respect to the input `m`.
The linearization and adjoint implementation below account for missing term correctly.
"""
function JopStreamingPEF1D(; dom::JetSpace{T}, n::Int=7, λ::Real=1e-1, save_pef::Bool=false) where {T<:AbstractFloat}
    @assert n > 0 "n must be strictly greater than 0"
    @assert λ > 0 "λ must be strictly greater than 0"
    rng = dom

    pef = nothing
    if save_pef
        trailing_shape = size(dom)[2:end]
        trailing_dims = length(trailing_shape)
        pef = zeros(T, n + 1, trailing_shape...)
        pef[1:1, ntuple(_->Colon(), trailing_dims)...] .= 1
    end

    Jet(; dom, rng, f! = JopStreamingPEF1D_f!, df! = JopStreamingPEF1D_df!, df′! = JopStreamingPEF1D_df′!, s = (; n=n, λ=T(λ), pef = pef))
end

JopNlStreamingPEF1D(;kwargs...) = JopNl(JopStreamingPEF1D(;kwargs...))
JopLnStreamingPEF1D(; v, kwargs...) = JopLn(JopStreamingPEF1D(;kwargs...), v)

export JopNlStreamingPEF1D
export JopLnStreamingPEF1D

"""
    A = JopStreamingPEF1D(v; n=7, λ=1e-1, save_pef = false)

Similar to the non-linear operator above, but now it is a linear operator which estimates the PEF coefficients from a fixed input `v`.

"""
function JopStreamingPEF1D(v::AbstractArray{T}; n::Int=7, λ::Real=1e-1, save_pef::Bool=false) where {T<:AbstractFloat}
    @assert n > 0 "n must be strictly greater than 0"
    @assert λ > 0 "λ must be strictly greater than 0"
    dom = JetSpace(T, size(v)...)
    rng = dom

    pef = nothing
    if save_pef
        trailing_shape = size(dom)[2:end]
        trailing_dims = length(trailing_shape)
        pef = zeros(T, n + 1, trailing_shape...)
        pef[1:1, ntuple(_->Colon(), trailing_dims)...] .= 1
    end

    JopLn(; dom, rng, df! = JopStreamingPEF1DLn_df!, df′! = JopStreamingPEF1DLn_df′!, s = (; v=v, n=n, λ=T(λ), pef = pef))
end

export JopStreamingPEF1D

function JopStreamingPEF1D_f!(d::AbstractArray{T}, m::AbstractArray{T}; kwargs...) where {T<:AbstractFloat}
    n = kwargs[:n]
    λ = kwargs[:λ]
    nt = size(m, 1)
    λ2 = λ^2

    trailing_shape = size(m)[2:end]
    trailing_inds = CartesianIndices(trailing_shape)
    trailing_dims = length(trailing_shape)

    # Initialize filter coefficients to zero (leading coeff is always 1)
    f = zeros(T, n, Threads.maxthreadid())

    # holder for padded array with filter length
    xpad = zeros(T, n + nt, Threads.maxthreadid())

    # Output array
    d[1:1, ntuple(_->Colon(), trailing_dims)...] .= m[1:1, ntuple(_->Colon(), trailing_dims)...] # first sample is always copied

    # loop over trailing dims
    @threads for I in trailing_inds
        idx = I.I
        tid = Threads.threadid()
        
        xpad[n+1:end, tid] .= m[:, idx...]

        fill!(@view(f[:, tid]), zero(T))
        xTx = zero(T)

        @inbounds @fastmath for i = 2:nt
            # Update PEF coefficients from x
            xv = @view xpad[i:n+i-1, tid]
            fv = @view f[:, tid]
            xTx += xpad[n+i-1, tid]^2 - xpad[i-1, tid]^2
            xTf = @inbounds sum(xv[k]*fv[k] for k in eachindex(xv))
            fv .-= (xpad[n+i, tid] + xTf) / (λ2 + xTx) .* xv
            
            # Apply PEF to m
            d[i, idx...] = xpad[n+i, tid] + @inbounds sum(xv[k]*fv[k] for k in eachindex(xv))
        end
        if kwargs[:pef] !== nothing
            @view(kwargs[:pef][end:-1:2, idx...]) .= @view(f[:, tid])
        end
    end
    d
end

function JopStreamingPEF1D_df!(δd::AbstractArray{T}, δm::AbstractArray{T}; kwargs...) where {T<:AbstractFloat}
    mₒ = kwargs[:mₒ]
    n  = kwargs[:n]
    λ  = kwargs[:λ]
    nt = size(mₒ, 1)
    λ2 = λ^2

    trailing_shape = size(δm)[2:end]
    trailing_inds  = CartesianIndices(trailing_shape)
    trailing_dims  = length(trailing_shape)

    # filter at step i-1 (rolling), linearized filter perturbation (rolling)
    f   = zeros(T, n, Threads.maxthreadid())
    δf  = zeros(T, n, Threads.maxthreadid())

    # holders for padded arrays with filter length
    xpad  = zeros(T, n + nt, Threads.maxthreadid())
    δxpad = zeros(T, n + nt, Threads.maxthreadid())

    δd[1:1, ntuple(_->Colon(), trailing_dims)...] .= δm[1:1, ntuple(_->Colon(), trailing_dims)...] # first sample is always copied

    # loop over trailing dims
    @threads for I in trailing_inds
        idx = I.I
        tid = Threads.threadid()

        xpad[n+1:end, tid]  .= mₒ[:, idx...]
        δxpad[n+1:end, tid] .= δm[:, idx...]

        fill!(@view(f[:, tid]),  zero(T))
        fill!(@view(δf[:, tid]), zero(T))
        xTx = zero(T)

        @inbounds @fastmath for i = 2:nt
            xv  = @view xpad[i:n+i-1, tid]     # window of mₒ (= x in f!)
            δmv = @view δxpad[i:n+i-1, tid]    # window of δm
            fv  = @view f[:, tid]               # f_{i-1}
            δfv = @view δf[:, tid]              # δf_{i-1}

            xTx += xpad[n+i-1, tid]^2 - xpad[i-1, tid]^2
            ci   = λ2 + xTx
            ei   = xpad[n+i, tid] + @inbounds sum(xv[k]*fv[k] for k in eachindex(xv))
            αi   = ei / ci

            # Linearize filter update: δf_i = δf_{i-1} - δα_i*xv - α_i*δmv
            # (must use fv = f_{i-1} and δfv = δf_{i-1} before either is updated)
            δei  = δxpad[n+i, tid] + @inbounds(sum(xv[k]*δfv[k] for k in eachindex(xv))) + @inbounds(sum(δmv[k]*fv[k] for k in eachindex(δmv)))
            δci  = 2 * @inbounds sum(xv[k]*δmv[k] for k in eachindex(xv))
            δαi  = (δei - αi * δci) / ci
            δfv .-= δαi .* xv .+ αi .* δmv    # δf_i  (updated before fv)
            fv  .-= αi .* xv                   # f_i   (now fv = f_i)

            # Apply linearized PEF to δm: δd[i] = δm_i + dot(δmv, f_i) + dot(xv, δf_i)
            δd[i, idx...] = δxpad[n+i, tid] + @inbounds(sum(δmv[k]*fv[k] for k in eachindex(δmv))) + @inbounds(sum(xv[k]*δfv[k] for k in eachindex(xv)))
        end
    end
    δd
end

function JopStreamingPEF1D_df′!(δm::AbstractArray{T}, δd::AbstractArray{T}; kwargs...) where {T<:AbstractFloat}
    mₒ = kwargs[:mₒ]
    n  = kwargs[:n]
    λ  = kwargs[:λ]
    nt = size(mₒ, 1)
    λ2 = λ^2

    trailing_shape = size(δm)[2:end]
    trailing_inds  = CartesianIndices(trailing_shape)
    trailing_dims  = length(trailing_shape)

    # filter history, RLS scalars (needed for exact adjoint of df!)
    f    = zeros(T, n, nt, Threads.maxthreadid())
    α    = zeros(T, nt,   Threads.maxthreadid())
    c    = zeros(T, nt,   Threads.maxthreadid())

    # holders for padded arrays with filter length
    xpad = zeros(T, n + nt, Threads.maxthreadid())
    mpad = zeros(T, n + nt, Threads.maxthreadid())

    # adjoint of δf chain (propagated backward) and scratch for δmv adjoint
    g    = zeros(T, n, Threads.maxthreadid())
    dav  = zeros(T, n, Threads.maxthreadid())

    δm[1:1, ntuple(_->Colon(), trailing_dims)...] .= δd[1:1, ntuple(_->Colon(), trailing_dims)...] # first sample is always copied

    # loop over trailing dims
    @threads for I in trailing_inds
        idx = I.I
        tid = Threads.threadid()

        xpad[n+1:end, tid] .= mₒ[:, idx...]

        # Pass 1: reconstruct filter history + α_i, c_i from mₒ (same as f! with x=mₒ)
        fill!(@view(f[:, :, tid]), zero(T))
        xTx = zero(T)
        @inbounds @fastmath for i = 2:nt
            xv  = @view xpad[i:n+i-1, tid]
            fp  = @view f[:, i-1, tid]
            fn  = @view f[:, i,   tid]
            xTx += xpad[n+i-1, tid]^2 - xpad[i-1, tid]^2
            ci   = λ2 + xTx
            ei   = xpad[n+i, tid] + @inbounds sum(xv[k]*fp[k] for k in eachindex(xv))
            αi   = ei / ci
            fn  .= fp .- αi .* xv
            α[i, tid] = αi
            c[i, tid] = ci
        end

        # Pass 2: reverse-time adjoint sweep
        fill!(@view(mpad[:, tid]), zero(T))
        mpad[n+1, tid] = δd[1, idx...]  # adjoint of: δd[1] = δm[1]
        fill!(@view(g[:, tid]), zero(T))

        @inbounds for i = nt:-1:2
            xv  = @view xpad[i:n+i-1, tid]
            fp  = @view f[:, i-1, tid]
            fi  = @view f[:, i,   tid]
            gv  = @view g[:, tid]
            dv  = @view dav[:, tid]
            αi  = α[i, tid]
            ci  = c[i, tid]
            di  = δd[i, idx...]

            # Adjoint of application: δd[i] = δm_i + dot(δmv, fi) + dot(xv, δf_i)
            mpad[n+i, tid] += di
            dv             .= fi .* di       # adjoint from dot(δmv, fi)
            gv            .+= xv .* di       # adjoint from dot(xv, δf_i) → accumulate into g

            # Adjoint of δf update: δf_i = δf_{i-1} - δα_i*xv - α_i*δmv
            dα_bar = -@inbounds sum(xv[k]*gv[k] for k in eachindex(xv))  # adjoint from -δα_i * xv term
            dv    .-= αi .* gv               # adjoint from -α_i * δmv term

            # Adjoint of δα_i = (δe_i - α_i*δc_i) / c_i
            de_bar = dα_bar / ci
            dc_bar = -αi * dα_bar / ci

            # Adjoint of δe_i = δm_i + dot(xv, δf_{i-1}) + dot(δmv, fp)
            mpad[n+i, tid] += de_bar
            gv             .+= de_bar .* xv  # propagates g to step i-1
            dv             .+= de_bar .* fp  # adjoint from dot(δmv, fp)

            # Adjoint of δc_i = 2*dot(xv, δmv)
            dv .+= 2 .* xv .* dc_bar

            # Scatter all δmv contributions into mpad
            mpad[i:n+i-1, tid] .+= dv
        end

        δm[:, idx...] .= mpad[n+1:end, tid]
    end
    δm
end

function JopStreamingPEF1DLn_df!(δd::AbstractArray{T}, δm::AbstractArray{T}; kwargs...) where {T<:AbstractFloat}
    v  = kwargs[:v]
    n  = kwargs[:n]
    λ  = kwargs[:λ]
    nt = size(v, 1)
    λ2 = λ^2

    trailing_shape = size(δm)[2:end]
    trailing_inds  = CartesianIndices(trailing_shape)
    trailing_dims  = length(trailing_shape)

    # Initialize filter coefficients to zero (leading coeff is always 1)
    f = zeros(T, n, Threads.maxthreadid())

    # holders for padded arrays with filter length
    xpad  = zeros(T, n + nt, Threads.maxthreadid())
    δxpad = zeros(T, n + nt, Threads.maxthreadid())

    δd[1:1, ntuple(_->Colon(), trailing_dims)...] .= δm[1:1, ntuple(_->Colon(), trailing_dims)...] # first sample is always copied

    # loop over trailing dims
    @threads for I in trailing_inds
        idx = I.I
        tid = Threads.threadid()

        xpad[n+1:end, tid]  .= v[:, idx...]
        δxpad[n+1:end, tid] .= δm[:, idx...]

        fill!(@view(f[:, tid]), zero(T))
        xTx = zero(T)

        @inbounds @fastmath for i = 2:nt
            # Update PEF coefficients from v
            xv  = @view xpad[i:n+i-1, tid]
            δmv = @view δxpad[i:n+i-1, tid]
            fv  = @view f[:, tid]
            xTx += xpad[n+i-1, tid]^2 - xpad[i-1, tid]^2
            xTf = @inbounds sum(xv[k]*fv[k] for k in eachindex(xv))
            fv .-= (xpad[n+i, tid] + xTf) / (λ2 + xTx) .* xv

            # Apply PEF to δm
            δd[i, idx...] = δxpad[n+i, tid] + @inbounds sum(δmv[k]*fv[k] for k in eachindex(δmv))
        end
        if kwargs[:pef] !== nothing
            @view(kwargs[:pef][end:-1:2, idx...]) .= @view(f[:, tid])
        end
    end
    δd
end

function JopStreamingPEF1DLn_df′!(δm::AbstractArray{T}, δd::AbstractArray{T}; kwargs...) where {T<:AbstractFloat}
    v  = kwargs[:v]
    n  = kwargs[:n]
    λ  = kwargs[:λ]
    nt = size(v, 1)
    λ2 = λ^2

    trailing_shape = size(δm)[2:end]
    trailing_inds  = CartesianIndices(trailing_shape)
    trailing_dims  = length(trailing_shape)

    # Initialize filter coefficients to zero (leading coeff is always 1)
    f = zeros(T, n, Threads.maxthreadid())

    # holders for padded arrays with filter length
    xpad = zeros(T, n + nt, Threads.maxthreadid())
    mpad = zeros(T, n + nt, Threads.maxthreadid())

    δm[1:1, ntuple(_->Colon(), trailing_dims)...] .= δd[1:1, ntuple(_->Colon(), trailing_dims)...] # first sample is always copied

    # loop over trailing dims
    @threads for I in trailing_inds
        idx = I.I
        tid = Threads.threadid()

        xpad[n+1:end, tid] .= v[:, idx...]

        fill!(@view(mpad[:, tid]), zero(T))
        mpad[n+1, tid] = δd[1, idx...]  # adjoint of: δd[1] = δm[1]

        fill!(@view(f[:, tid]), zero(T))
        xTx = zero(T)

        @inbounds @fastmath for i = 2:nt
            # Update PEF coefficients from v
            xv = @view xpad[i:n+i-1, tid]
            fv = @view f[:, tid]
            xTx += xpad[n+i-1, tid]^2 - xpad[i-1, tid]^2
            xTf = @inbounds sum(xv[k]*fv[k] for k in eachindex(xv))
            fv .-= (xpad[n+i, tid] + xTf) / (λ2 + xTx) .* xv

            # Adjoint of application: δd[i] = δm_i + dot(δmv, f_i)
            di = δd[i, idx...]
            mpad[n+i, tid] += di
            mpad[i:n+i-1, tid] .+= fv .* di
        end

        δm[:, idx...] .= mpad[n+1:end, tid]
    end
    δm
end

"""
    A = JopStreamingPEF2D(; dom, n1=7, n2=3, λ1=1e-1, λ2=1e-1, save_pef = false)

Apply a 2D streaming prediction error filter (PEF) along the first and second dimensions. \\
The filter is estimated and applied on the fly.

Arguments:
- 'dom :: JetSpace{T}': domain (and range) of the operator
- 'n1,n2 :: Int': number of active samples in the first,second dimensions of the PEF (default: 7,3). The leading sample of the PEF is always 1 (implicitly) and is centered at the first column.
- 'λ1,λ2 :: Real': regularization parameters for the first and second dimensions of the PEF estimation (default: 1e-1,1e-1)
- 'save_pef :: Bool': whether to save the PEF coefficients at the end of each stream in the non-linear forward mode (default: false)

Forward mode returns:
- 'd :: AbstractArray{T}` containing filtered input with same shape as `dom`

Effective filter shape for n1 = 5 and n2 = 3: 
|f53|f52|f21|
|f43|f42|f11|
|f33|f32| 1 |
|f23|f22| 0 |
|f13|f12| 0 |

Effective filter shape for n1 = 4 and n2 = 3: 
|f43|f42|f21|
|f33|f32|f11|
|f23|f22| 1 |
|f13|f12| 0 |
"""
function JopStreamingPEF2D(; dom::JetSpace{T}, n1::Int=7, n2::Int=3, λ1::Real=1e-1, λ2::Real=1e-1, save_pef::Bool=false) where {T<:AbstractFloat}
    @assert n1 > 0 "n1 must be strictly greater than 0"
    @assert n2 > 0 "n2 must be strictly greater than 0"
    @assert λ1^2 + λ2^2 > 0 "λ1^2 + λ2^2 must be strictly greater than 0"
    @assert ndims(dom) > 1 "number of dimensions of `dom` must be greater than 1"
    rng = dom

    pef = nothing
    if save_pef
        trailing_shape = size(dom)[3:end]
        trailing_dims = length(trailing_shape)
        pef = zeros(T, n1, n2, trailing_shape...)
        pef[div(n1,2)+1, 1:1, ntuple(_->Colon(), trailing_dims)...] .= 1
    end

    Jet(; dom, rng, f! = JopStreamingPEF2D_f!, df! = JopStreamingPEF2D_df!, df′! = JopStreamingPEF2D_df′!, s = (; n1=n1, n2=n2, λ1=T(λ1), λ2=T(λ2), pef=pef))
end

JopNlStreamingPEF2D(;kwargs...) = JopNl(JopStreamingPEF2D(;kwargs...))
JopLnStreamingPEF2D(; v, kwargs...) = JopLn(JopStreamingPEF2D(;kwargs...), v)

export JopNlStreamingPEF2D
export JopLnStreamingPEF2D

"""
    A = JopStreamingPEF2D(v ; n1=7, n2=3, λ1=1e-1, λ2=1e-1, save_pef = false)

Similar to the non-linear operator above, but now it is a linear operator which estimates the PEF coefficients from a fixed input `v`.

"""
function JopStreamingPEF2D(v::AbstractArray{T}; n1::Int=7, n2::Int=3, λ1::Real=1e-1, λ2::Real=1e-1, save_pef::Bool=false) where {T<:AbstractFloat}
    @assert n1 > 0 "n1 must be strictly greater than 0"
    @assert n2 > 0 "n2 must be strictly greater than 0"
    @assert λ1^2 + λ2^2 > 0 "λ1^2 + λ2^2 must be strictly greater than 0"
    @assert ndims(v) > 1 "number of dimensions of `v` must be greater than 1"
    dom = JetSpace(T, size(v)...)
    rng = dom

    pef = nothing
    if save_pef
        trailing_shape = size(dom)[3:end]
        trailing_dims = length(trailing_shape)
        pef = zeros(T, n1, n2, trailing_shape...)
        pef[div(n1,2)+1, 1:1, ntuple(_->Colon(), trailing_dims)...] .= 1
    end

    JopLn(; dom, rng, df! = JopStreamingPEF2DLn_df!, df′! = JopStreamingPEF2DLn_df′!, s = (; v=v, n1=n1, n2=n2, λ1=T(λ1), λ2=T(λ2), pef=pef))
end

export JopStreamingPEF2D

function JopStreamingPEF2D_f!(d::AbstractArray{T}, m::AbstractArray{T}; kwargs...) where {T<:AbstractFloat}
    n1 = kwargs[:n1]
    n2 = kwargs[:n2]
    λ12 = kwargs[:λ1]^2
    λ22 = kwargs[:λ2]^2

    trailing_shape = size(m)[3:end]
    trailing_inds = CartesianIndices(trailing_shape)

    hn = div(n1, 2)  # half-width (active tap offset)

    # loop over trailing dims
    @threads for I in trailing_inds
        idx = I.I

        # the non-linear operator is the linear one (filter estimated from `v`, applied to `u`) with `u = v = m`,
        # i.e., the filter is estimated from, and applied to, the same data
        ms = Matrix{T}(@view m[:,:,idx...])
        ys = similar(ms)
        f1 = _pef2d_ln_slice!(false, ys, ms, ms, n1, n2, λ12, λ22)
        d[:,:,idx...] .= ys

        if kwargs[:pef] !== nothing
            @view(kwargs[:pef][end:-1:1,end:-1:1,idx...]) .= reshape(f1, n1, n2)
            @view(kwargs[:pef][hn+1,1:1,idx...]) .= 1
        end
    end
    d
end

function JopStreamingPEF2D_df!(δd::AbstractArray{T}, δm::AbstractArray{T}; kwargs...) where {T<:AbstractFloat}
    mₒ = kwargs[:mₒ]
    nt  = size(mₒ, 1)
    nx  = size(mₒ, 2)
    n1  = kwargs[:n1]
    n2  = kwargs[:n2]
    λ12 = kwargs[:λ1]^2
    λ22 = kwargs[:λ2]^2
    λ   = λ12 + λ22

    trailing_shape = size(δm)[3:end]
    trailing_inds  = CartesianIndices(trailing_shape)

    ntpad  = 2*n1 + nt
    nxpad  = n2 + nx
    hn = div(n1, 2)

    # loop over trailing dims
    @threads for I in trailing_inds
        idx = I.I

        # scratch memory is allocated for each slice rather than for each thread slot (Threads.maxthreadid()), so that the
        # memory use does not grow with the number of threads, and the code does not depend on Threads.threadid()
        # filter at step (i1-1, i2) rolling, and linearized filter perturbations
        f1   = zeros(T, n1, n2)
        f2   = zeros(T, n1, n2, nt)  # previous-trace filter history
        δf1  = zeros(T, n1, n2)
        δf2  = zeros(T, n1, n2, nt)  # previous-trace δf history
        fbar  = zeros(T, n1, n2)
        δfbar = zeros(T, n1, n2)

        # padded arrays with filter length
        xpad  = zeros(T, ntpad, nxpad)
        δxpad = zeros(T, ntpad, nxpad)

        xpad[n1+1:n1+nt,  n2+1:end] .= mₒ[:,:,idx...]
        δxpad[n1+1:n1+nt, n2+1:end] .= δm[:,:,idx...]

        fbv  = @view fbar[:, :]
        δfbv = @view δfbar[:, :]

        @inbounds for i2 = 1:nx
            fill!(f1,  zero(T))
            fill!(δf1, zero(T))
            for i1 = 1:nt
                xv   = @view xpad[n1+i1-hn:2*n1+i1-1-hn, i2+1:n2+i2]
                δmv  = @view δxpad[n1+i1-hn:2*n1+i1-1-hn, i2+1:n2+i2]
                f1v  = @view f1[:, :]
                f2v  = @view f2[:, :, i1]
                δf1v = @view δf1[:, :]
                δf2v = @view δf2[:, :, i1]

                sv   = @view xv[hn+1:end, end]
                xTx  = dot(xv, xv) - dot(sv, sv)
                @. fbv = (λ12 * f1v + λ22 * f2v) / λ
                xTf  = dot(xv, fbv)
                ei   = xpad[n1+i1, n2+i2] + xTf
                ci   = λ + xTx
                αi   = ei / ci

                # Linearized fbar: δfbar = (λ12 * δf1v + λ22 * δf2v) / λ
                @. δfbv = (λ12 * δf1v + λ22 * δf2v) / λ

                # Linearized filter update
                δsmv = @view δmv[hn+1:end, end]
                δsxv = @view xv[hn+1:end, end]
                δei  = δxpad[n1+i1, n2+i2] + dot(xv, δfbv) + dot(δmv, fbv)
                δci  = 2 * dot(xv, δmv) - 2 * dot(δsmv, δsxv)
                δαi  = (δei - αi * δci) / ci
                δf1v .= δfbv .- δαi .* xv .- αi .* δmv
                δf1v[hn+1:end, end] .= 0
                f1v  .= fbv .- αi .* xv
                f1v[hn+1:end, end] .= 0

                @view(f2[:, :, i1])  .= f1v
                @view(δf2[:, :, i1]) .= δf1v

                # Apply linearized PEF
                δd[i1,i2,idx...] = δxpad[n1+i1,n2+i2] + dot(δmv, f1v) + dot(xv, δf1v)
            end
        end
    end
    δd
end

"""
    PEF2D_CKPT_STRIDE

Number of traces per checkpoint block in `JopStreamingPEF2D_df′!` (the adjoint of the linearization of the non-linear 2D PEF).
`0` (the default) means `round(sqrt(nx))`, which minimizes the memory.  The result does not depend on the stride, only the memory
use and the amount of recomputation do (a stride of `nx` recomputes the whole filter history once, a stride of `1` stores it all).
"""
const PEF2D_CKPT_STRIDE = Ref(0)

function JopStreamingPEF2D_df′!(δm::AbstractArray{T}, δd::AbstractArray{T}; kwargs...) where {T<:AbstractFloat}
    mₒ  = kwargs[:mₒ]
    nt  = size(mₒ, 1)
    nx  = size(mₒ, 2)
    n1  = kwargs[:n1]
    n2  = kwargs[:n2]
    λ12 = kwargs[:λ1]^2
    λ22 = kwargs[:λ2]^2
    λ   = λ12 + λ22

    trailing_shape = size(δm)[3:end]
    trailing_inds  = CartesianIndices(trailing_shape)

    ntpad = 2*n1 + nt
    nxpad = n2 + nx
    hn = div(n1, 2)

    # The exact adjoint needs the filter at every sample, in reverse order. Storing all of them takes n1*n2*nt*nx values per
    # slice (and the same again for the blended filter). Instead, the traces are split into blocks of K traces and only the filter
    # history of the last trace of each block is stored (a checkpoint). The reverse sweep then works block by block, starting
    # from the last one: the filters of the K traces of the block are recomputed from the checkpoint before it, and the blended
    # filter is recomputed on the fly. The filter of a trace depends only on the previous trace (at the same time sample) and on
    # the previous samples of the same trace, so this reproduces exactly the same values as storing everything.
    # Memory is about (nx/K + K) filter histories of one trace, which is smallest for K = sqrt(nx).
    K  = PEF2D_CKPT_STRIDE[] > 0 ? min(PEF2D_CKPT_STRIDE[], nx) : max(1, round(Int, sqrt(nx)))
    nb = cld(nx, K)    # number of blocks

    fill!(δm, zero(T))

    # loop over trailing dims
    @threads for I in trailing_inds
        idx = I.I

        # scratch memory is allocated for each slice rather than for each thread slot (Threads.maxthreadid()), so that the
        # memory use does not grow with the number of threads, and the code does not depend on Threads.threadid()
        ck    = zeros(T, n1, n2, nt, nb - 1)  # checkpoints: filter history of the last trace of every block except the last
        blk   = zeros(T, n1, n2, nt, K + 1)   # filter histories of the block that is being processed, index 1 is the trace before it
        f2    = zeros(T, n1, n2, nt)          # previous-trace filter history (rolling), Pass 1
        f1t   = zeros(T, n1, n2)              # current filter (rolling)
        fbt   = zeros(T, n1, n2)              # blended filter
        zv    = zeros(T, n1, n2)              # filter before the first sample of a trace
        α     = zeros(T, nt, nx)              # RLS scalars (needed for exact adjoint)
        c     = zeros(T, nt, nx)

        # padded arrays with filter length
        xpad  = zeros(T, ntpad, nxpad)
        mpad  = zeros(T, ntpad, nxpad)

        # adjoint of δf1 chain (propagated backward in i1), and of δf2 (propagated backward in i2)
        g1   = zeros(T, n1, n2)
        g2   = zeros(T, n1, n2, nt)
        dav  = zeros(T, n1, n2)

        xpad[n1+1:n1+nt, n2+1:end] .= mₒ[:,:,idx...]

        # Pass 1: forward sweep, compute α, c and the checkpoints from mₒ
        @inbounds for i2 = 1:nx
            fill!(f1t, zero(T))  # cold start at the beginning of every trace
            for i1 = 1:nt
                xv   = @view xpad[n1+i1-hn:2*n1+i1-1-hn, i2+1:n2+i2]
                f2v  = @view f2[:, :, i1]
                sv   = @view xv[hn+1:end, end]
                xTx  = dot(xv, xv) - dot(sv, sv)
                @. fbt = (λ12 * f1t + λ22 * f2v) / λ
                xTf  = dot(xv, fbt)
                ei   = xpad[n1+i1, n2+i2] + xTf
                ci   = λ + xTx
                αi   = ei / ci
                f1t .= fbt .- αi .* xv
                f1t[hn+1:end, end] .= 0
                f2[:, :, i1] .= f1t
                α[i1, i2] = αi
                c[i1, i2] = ci
            end
            # f2 now holds the filter history of trace i2
            if i2 % K == 0 && i2 < nx
                ck[:, :, :, i2 ÷ K] .= f2
            end
        end

        # Pass 2: reverse-time adjoint sweep (backward in both i2 and i1), block by block
        @inbounds for b = nb:-1:1
            s   = (b - 1) * K          # the block holds the traces s+1:e
            e   = min(b * K, nx)
            len = e - s

            # recompute the filter histories of the block from the checkpoint before it
            if b == 1
                fill!(@view(blk[:, :, :, 1]), zero(T))
            else
                blk[:, :, :, 1] .= @view ck[:, :, :, b - 1]
            end
            for j = 1:len
                i2 = s + j
                fill!(f1t, zero(T))
                for i1 = 1:nt
                    xv   = @view xpad[n1+i1-hn:2*n1+i1-1-hn, i2+1:n2+i2]
                    prev = @view blk[:, :, i1, j]
                    @. fbt = (λ12 * f1t + λ22 * prev) / λ
                    αi   = α[i1, i2]
                    f1t .= fbt .- αi .* xv
                    f1t[hn+1:end, end] .= 0
                    blk[:, :, i1, j+1] .= f1t
                end
            end

            for i2 = e:-1:s+1
                j = i2 - s
                fill!(g1, zero(T))
                for i1 = nt:-1:1
                    xv   = @view xpad[n1+i1-hn:2*n1+i1-1-hn, i2+1:n2+i2]
                    prev = @view blk[:, :, i1, j]
                    fi   = @view blk[:, :, i1, j+1]
                    # blended filter of this sample, recomputed
                    if i1 == 1
                        @. fbt = (λ12 * zv + λ22 * prev) / λ
                    else
                        fpv = @view blk[:, :, i1-1, j+1]
                        @. fbt = (λ12 * fpv + λ22 * prev) / λ
                    end
                    fbv  = fbt
                    g1v  = @view g1[:, :]
                    g2v  = @view g2[:, :, i1]
                    dv   = @view dav[:, :]
                    αi   = α[i1, i2]
                    ci   = c[i1, i2]
                    di   = δd[i1, i2, idx...]

                    # Combine gradients from i1-backward and i2-backward chains
                    g1v .+= g2v
                    g1v[hn+1:end, end] .= 0

                    # Adjoint of application
                    mpad[n1+i1, n2+i2] += di
                    dv   .= fi .* di
                    g1v .+= xv .* di
                    g1v[hn+1:end, end] .= 0

                    # Adjoint of δf1 update
                    dα_bar = -dot(xv, g1v)
                    dv    .-= αi .* g1v

                    de_bar = dα_bar / ci
                    dc_bar = -αi * dα_bar / ci

                    # Adjoint of δe_i
                    mpad[n1+i1, n2+i2] += de_bar
                    g1v .+= de_bar .* xv
                    g1v[hn+1:end, end] .= 0
                    dv  .+= de_bar .* fbv

                    # Adjoint of δc_i
                    sv   = @view xv[hn+1:end, end]
                    dsv  = @view dv[hn+1:end, end]
                    dv  .+= 2 .* xv .* dc_bar
                    dsv .-= 2 .* sv .* dc_bar

                    # Adjoint of δfbar blending: overwrite g2v, scale g1v
                    g2v .= (λ22 / λ) .* g1v
                    g1v .*= (λ12 / λ)

                    mpad[n1+i1-hn:2*n1+i1-1-hn, i2+1:n2+i2] .+= dv
                end
            end
        end

        δm[:, :, idx...] .= mpad[n1+1:n1+nt, n2+1:end]
    end
    δm
end

"""
    f1 = _pef2d_ln_slice!(adjoint, y, u, v, n1, n2, λ12, λ22)

Streaming 2D PEF with the filter estimated from the fixed 2D slice `v`, applied to the 2D slice `u`.
For `adjoint = false` the result `y = A(v) * u`, and for `adjoint = true` the result `y = A(v)' * u`.
Returns the final filter coefficients as a vector of length `n1*n2` (column-major `n1 × n2`).

The kernel is written with flat, contiguous loops (no views, broadcasts or `dot` in the per-sample path) so that it vectorizes,
and all scratch memory is allocated per call, so it is safe to call concurrently from multiple tasks.
`y`, `u`, and `v` must be plain `Matrix`s of the same size.
"""
function _pef2d_ln_slice!(adjoint::Bool, y::Matrix{T}, u::Matrix{T}, v::Matrix{T}, n1::Int, n2::Int, λ12::T, λ22::T) where {T<:AbstractFloat}
    nt, nx = size(v)
    hn = div(n1, 2)  # half-width (active tap offset)
    λ  = λ12 + λ22
    a, b = λ12 / λ, λ22 / λ
    N  = n1 * n2

    # padded copies, the filter window never reaches outside of them
    ntpad, nxpad = 2*n1 + nt, n2 + nx
    xp = zeros(T, ntpad, nxpad)
    xp[n1+1:n1+nt, n2+1:end] .= v
    up = zeros(T, adjoint ? 0 : ntpad, adjoint ? 0 : nxpad)  # u padded (forward)
    adjoint || (up[n1+1:n1+nt, n2+1:end] .= u)
    mp = zeros(T, adjoint ? ntpad : 0, adjoint ? nxpad : 0)  # result padded (adjoint)

    f1 = zeros(T, N)       # filter at the previous sample along the trace
    f2 = zeros(T, N, nt)   # filter at the same sample on the previous trace
    fb = zeros(T, N)       # blended filter

    @inbounds for i2 = 1:nx
        fill!(f1, zero(T))
        for i1 = 1:nt
            r0  = n1 + i1 - hn - 1   # row offset of the filter window within a padded column
            f2o = (i1 - 1) * N

            # blended filter, x'f, and x'x
            xTf = zero(T)
            xTx = zero(T)
            for c = 1:n2
                off = (c - 1) * n1
                xo  = (i2 + c - 1) * ntpad + r0
                @simd for r = 1:n1
                    fv = a * f1[off+r] + b * f2[f2o+off+r]
                    fb[off+r] = fv
                    xv = xp[xo+r]
                    xTf += xv * fv
                    xTx += xv * xv
                end
            end
            xo = (i2 + n2 - 1) * ntpad + r0
            @simd for r = hn+1:n1    # inactive coefficients of the last column are not part of x'x
                xTx -= xp[xo+r]^2
            end
            α = (xp[n1+i1, n2+i2] + xTf) / (λ + xTx)

            # update the filter, store it for the next trace, and apply it (or its adjoint)
            acc = zero(T)
            di  = adjoint ? u[i1, i2] : zero(T)
            for c = 1:n2
                off  = (c - 1) * n1
                xo   = (i2 + c - 1) * ntpad + r0
                rmax = c == n2 ? hn : n1  # inactive coefficients of the last column are zero
                # the test of `adjoint` is outside of the loops: a branch inside a @simd loop makes the compiler vectorize it
                # poorly (about 40% slower), and the two cases update different things
                if adjoint
                    @simd for r = 1:rmax
                        fv = fb[off+r] - α * xp[xo+r]
                        f1[off+r] = fv
                        f2[f2o+off+r] = fv
                        mp[xo+r] += fv * di
                    end
                else
                    @simd for r = 1:rmax
                        fv = fb[off+r] - α * xp[xo+r]
                        f1[off+r] = fv
                        f2[f2o+off+r] = fv
                        acc += up[xo+r] * fv
                    end
                end
                if c == n2
                    @simd for r = hn+1:n1
                        f1[off+r] = zero(T)
                        f2[f2o+off+r] = zero(T)
                    end
                end
            end
            if adjoint
                mp[n1+i1, n2+i2] += di
            else
                y[i1, i2] = up[n1+i1, n2+i2] + acc
            end
        end
    end
    adjoint && (y .= @view mp[n1+1:n1+nt, n2+1:end])
    f1
end

function JopStreamingPEF2DLn_df!(δd::AbstractArray{T}, δm::AbstractArray{T}; kwargs...) where {T<:AbstractFloat}
    v   = kwargs[:v]
    n1  = kwargs[:n1]
    n2  = kwargs[:n2]
    λ12 = kwargs[:λ1]^2
    λ22 = kwargs[:λ2]^2

    trailing_shape = size(δm)[3:end]
    trailing_inds  = CartesianIndices(trailing_shape)

    hn = div(n1, 2)  # half-width (active tap offset)

    # loop over trailing dims
    @threads for I in trailing_inds
        idx = I.I

        vs = Matrix{T}(@view v[:,:,idx...])
        us = Matrix{T}(@view δm[:,:,idx...])
        ys = similar(us)
        f1 = _pef2d_ln_slice!(false, ys, us, vs, n1, n2, λ12, λ22)
        δd[:,:,idx...] .= ys

        if kwargs[:pef] !== nothing
            @view(kwargs[:pef][end:-1:1,end:-1:1,idx...]) .= reshape(f1, n1, n2)
            @view(kwargs[:pef][hn+1,1:1,idx...]) .= 1
        end
    end
    δd
end

function JopStreamingPEF2DLn_df′!(δm::AbstractArray{T}, δd::AbstractArray{T}; kwargs...) where {T<:AbstractFloat}
    v   = kwargs[:v]
    n1  = kwargs[:n1]
    n2  = kwargs[:n2]
    λ12 = kwargs[:λ1]^2
    λ22 = kwargs[:λ2]^2

    trailing_shape = size(δm)[3:end]
    trailing_inds  = CartesianIndices(trailing_shape)

    # loop over trailing dims
    @threads for I in trailing_inds
        idx = I.I

        vs = Matrix{T}(@view v[:,:,idx...])
        us = Matrix{T}(@view δd[:,:,idx...])
        ys = similar(us)
        _pef2d_ln_slice!(true, ys, us, vs, n1, n2, λ12, λ22)
        δm[:,:,idx...] .= ys
    end
    δm
end