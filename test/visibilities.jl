struct GaussTest{T} <: ComradeBase.AbstractModel
end
GaussTest() = GaussTest{Float64}()

ComradeBase.visanalytic(::Type{<:GaussTest}) = ComradeBase.IsAnalytic()
ComradeBase.imanalytic(::Type{<:GaussTest}) = ComradeBase.IsAnalytic()
ComradeBase.ispolarized(::Type{<:GaussTest}) = ComradeBase.NotPolarized()

function ComradeBase.intensity_point(m::GaussTest, p)
    (; X, Y) = p
    return exp(-(X^2 + Y^2) * inv(2)) / (2π)
end

function ComradeBase.visibility_point(m::GaussTest, p)
    (; U, V) = p
    return complex(exp(-2π^2 * (U^2 + V^2)))
end

ComradeBase.fluxdensity(::GaussTest{T}, p::NamedTuple) where {T} = one(T)
ComradeBase.radialextent(::GaussTest{T}) where {T} = 5 * one(T)


struct BlobTest{T} <: ComradeBase.AbstractModel
    size::T
end

ComradeBase.visanalytic(::Type{<:BlobTest}) = ComradeBase.IsAnalytic()
ComradeBase.imanalytic(::Type{<:BlobTest}) = ComradeBase.IsAnalytic()
ComradeBase.ispolarized(::Type{<:BlobTest}) = ComradeBase.NotPolarized()

function ComradeBase.intensity_point(m::BlobTest, p)
    (; X, Y) = p
    sz = m.size
    return exp(-(X^2 + Y^2) * inv(2 * sz^2)) / (2π * sz^2)
end

function ComradeBase.visibility_point(m::BlobTest, p)
    (; U, V) = p
    sz = m.size
    return complex(exp(-2π^2 * sz^2 * (U^2 + V^2)))
end

ComradeBase.fluxdensity(::BlobTest{T}, p::NamedTuple) where {T} = one(T)
ComradeBase.radialextent(m::BlobTest{T}) where {T} = 5 * m.size


struct GaussTestNA{T} <: ComradeBase.AbstractModel
end
GaussTestNA() = GaussTestNA{Float64}()

ComradeBase.visanalytic(::Type{<:GaussTestNA}) = ComradeBase.NotAnalytic()
ComradeBase.imanalytic(::Type{<:GaussTestNA}) = ComradeBase.NotAnalytic()
ComradeBase.ispolarized(::Type{<:GaussTestNA}) = ComradeBase.NotPolarized()

function ComradeBase.intensity_point(m::GaussTestNA, p)
    (; X, Y) = p
    return exp(-(X^2 + Y^2) * inv(2)) / (2π)
end

function ComradeBase.visibility_point(m::GaussTestNA, p)
    (; U, V) = p
    return complex(exp(-2π^2 * (U^2 + V^2)))
end

struct DualDomain{D1 <: ComradeBase.AbstractSingleDomain, D2 <: ComradeBase.AbstractSingleDomain} <: ComradeBase.AbstractDualDomain
    imgdomain::D1
    visdomain::D2
end

function ComradeBase.intensitymap(m::ComradeBase.AbstractModel, p::DualDomain)
    return ComradeBase.intensitymap(m, imgdomain(p))
end

function ComradeBase.visibilitymap(m::ComradeBase.AbstractModel, p::DualDomain)
    return ComradeBase.visibilitymap(m, visdomain(p))
end

# Fake it to for testing
function ComradeBase.intensitymap_numeric(
        m::GaussTestNA,
        p::ComradeBase.AbstractSingleDomain
    )
    return ComradeBase.intensitymap_analytic(m, p)
end

function ComradeBase.intensitymap_numeric!(img, m::GaussTestNA)
    return ComradeBase.intensitymap_analytic!(img, m)
end

function ComradeBase.visibilitymap_numeric(
        m::GaussTestNA,
        p::ComradeBase.AbstractSingleDomain
    )
    return ComradeBase.visibilitymap_analytic(m, p)
end

function ComradeBase.visibilitymap_numeric!(vis, m::GaussTestNA)
    return ComradeBase.visibilitymap_analytic!(vis, m)
end

ComradeBase.fluxdensity(::GaussTestNA{T}, p::NamedTuple) where {T} = one(T)
ComradeBase.radialextent(::GaussTestNA{T}) where {T} = 5 * one(T)

@testset "visibilities" begin
    u = 0.1 * randn(60)
    v = 0.1 * randn(60)
    ti = collect(Float64, 1:60)
    fr = fill(230.0e9, 60)
    m = GaussTest()
    p = (; U = u, V = v, Ti = ti, Fr = fr)
    g = StructuredDomain(p)
    @test visibilitymap(m, g) ≈ ComradeBase.visibilitymap_analytic(m, g)
    @test amplitudemap(m, g) ≈ abs.(ComradeBase.visibilitymap_analytic(m, g))
    cp = closure_phasemap(m, g, g, g)
    @test cp isa IntensityMap
    @test axisdims(cp).p2 == domainpoints(g)
    lca = logclosure_amplitudemap(m, g, g, g, g)
    @test lca isa IntensityMap
    @test baseimage(lca) ≈ zeros(length(g)) atol = 1.0e-12
    @test angle.(bispectrummap(m, g, g, g)) ≈ closure_phasemap(m, g, g, g)

    g2 = ComradeBase.StructuredDomain((ComradeBase.Rec(4), Fr([230.0e9, 345.0e9])); U = 0.1 .* randn(4), V = 0.1 .* randn(4, 2))
    cp2 = closure_phasemap(m, g2, g2, g2)
    @test size(cp2) == size(g2)
    @test dims(cp2) == dims(g2)

    vmappol = ComradeBase._allocate_vismap(ComradeBase.IsPolarized(), m, g)
    @test vmappol isa ComradeBase.IntensityMap
    @test vmappol isa StokesMap

    gim = spatialgrid(10.0, 10.0, 64, 64)
    imgpol = ComradeBase._allocate_imgmap(ComradeBase.IsPolarized(), m, gim)
    @test imgpol isa ComradeBase.IntensityMap
    @test imgpol isa StokesMap{Float64, 2}
    @test baseimage(imgpol) isa FieldDimArray{StokesParams{Float64}, 2, Array{Float64, 3}}

    img = intensitymap(m, gim)
    vis = visibilitymap(m, g)

    dd = DualDomain(gim, g)
    dmap = ComradeBase.dualmap(m, dd)
    @test ComradeBase.imgmap(dmap) ≈ img
    @test ComradeBase.vismap(dmap) ≈ vis

end

@testset "visibilities not analytic" begin
    u = 0.1 * randn(60)
    v = 0.1 * randn(60)
    ti = collect(Float64, 1:60)
    fr = fill(230.0e9, 60)
    m = GaussTestNA()
    p = (; U = u, V = v, Ti = ti, Fr = fr)
    g = StructuredDomain(p)
    @test visibilitymap(m, g) ≈ ComradeBase.visibilitymap_analytic(m, g)
    @test amplitudemap(m, g) ≈ abs.(ComradeBase.visibilitymap_analytic(m, g))
    closure_phasemap(m, g, g, g)
    logclosure_amplitudemap(m, g, g, g, g)
    @test angle.(bispectrummap(m, g, g, g)) ≈ closure_phasemap(m, g, g, g)
end

@testset "Methods" begin
    gim = spatialgrid(10.0, 10.0, 64, 64)
    m = GaussTest()
    img = intensitymap(m, gim)
    @test centroid(img) ≈ centroid(m, gim)
    @test fluxdensity(img) ≈ fluxdensity(m, gim)
    @test second_moment(img) ≈ second_moment(m, gim)

    display(img)
    show(img)

end

struct ExpParams{P} <: ComradeBase.DomainParams{P}
    scale::P
end

ComradeBase.build_param(param::ExpParams, p) = exp(param.scale) * p.Fr


@testset "Multi domain" begin
    p = ExpParams(0.1)
    @test ComradeBase.paramtype(typeof(p)) == Float64
    @test ComradeBase.paramtype(typeof(1.0)) == Float64

    @test ComradeBase.build_param(p, (; Fr = 2.0)) ≈ exp(0.1) * 2.0
    @test ComradeBase.build_param(p, (; Fr = 2.0)) ≈ getparam(ExpParams(p), :scale, (; Fr = 2.0))
    pp = ExpParams(p)
    @unpack_params scale = pp((; Fr = 2.0))
    @test scale ≈ exp(0.1) * 2.0

    @test p((; Fr = 3.0)) ≈ ComradeBase.build_param(p, (; Fr = 3.0))

    @test ComradeBase.build_param(4.0, (; Fr = 3.0)) ≈ 4.0
end

@testset "paramtype separates fields from values" begin
    # A field of values over the grid unwraps to its element type; a single value does not.
    # `StokesParams` is a `FieldVector`, so it is a value despite being an `AbstractVector`.
    @test ComradeBase.paramtype(Matrix{Float64}) === Float64
    @test ComradeBase.paramtype(StokesParams{Float64}) === StokesParams{Float64}
    @test ComradeBase.paramtype(Matrix{StokesParams{Float64}}) === StokesParams{Float64}
    @test ComradeBase.paramtype(typeof(view(rand(8, 8), 2:4, 2:4))) === Float64

    # An array-valued `DomainParams` still reports the element type, so it promotes with
    # the numbers it is combined with.
    @test ComradeBase.paramtype(ExpParams{Matrix{Float64}}) === Float64
    @test promote_type(ComradeBase.paramtype(ExpParams{Matrix{Float64}}), Float64) === Float64
end

@testset "closure maps accept mixed domain types" begin
    p = (; U = 0.1 * randn(20), V = 0.1 * randn(20))
    g = StructuredDomain(p)
    g32 = StructuredDomain(map(x -> Float32.(x), p))
    @test typeof(g) != typeof(g32)
    for m in (GaussTest(), GaussTestNA())
        @test closure_phasemap(m, g, g32, g) ≈ closure_phasemap(m, g, g, g) atol = 1.0e-5
        @test logclosure_amplitudemap(m, g, g32, g, g32) ≈ logclosure_amplitudemap(m, g, g, g, g) atol = 1.0e-5
        @test bispectrummap(m, g, g32, g) ≈ bispectrummap(m, g, g, g) rtol = 1.0e-5
    end
    short = StructuredDomain(map(x -> x[1:19], p))
    @test_throws "closure domains must have the same size" closure_phasemap(GaussTest(), g, short, g)
    @test_throws "closure domains must have the same size" logclosure_amplitudemap(GaussTest(), g, g, g, short)
    @test_throws "closure domains must have the same size" bispectrummap(GaussTest(), short, g, g)
end

@testset "closure maps over legs with different Rec lookups" begin
    leg(ids; kw...) = StructuredDomain((Rec(ids),); U = 0.1 * randn(3), V = 0.1 * randn(3), kw...)
    p1 = leg([1, 2, 3]; executor = ThreadsEx())
    p2, p3, p4 = leg([4, 5, 6]), leg([7, 8, 9]), leg([10, 11, 12])
    for m in (GaussTest(), GaussTestNA())
        b = bispectrummap(m, p1, p2, p3)
        cp = closure_phasemap(m, p1, p2, p3)
        lca = logclosure_amplitudemap(m, p1, p2, p3, p4)
        for x in (b, cp, lca)
            @test x isa IntensityMap
            @test dims(x) == dims(p1)
            @test executor(x) == executor(p1)
            @test axisdims(x).p2 == domainpoints(p2)
        end
        @test baseimage(b) ≈ baseimage(bispectrummap(GaussTest(), p1, p2, p3))
        @test baseimage(cp) ≈ angle.(baseimage(b))
        @test baseimage(lca) ≈ baseimage(logclosure_amplitudemap(GaussTest(), p1, p2, p3, p4))
    end
end

@testset "wrappers forward keywords" begin
    m = GaussTest()
    gi = spatialgrid(10.0, 10.0, 32, 32)
    for center in (true, false)
        @test second_moment(m, gi; center) == second_moment(intensitymap(m, gi); center)
    end
end

@testset "IntensityMap needs a domain" begin
    @test_throws MethodError IntensityMap(rand(8, 6), 10.0, 12.0)
end
