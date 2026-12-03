using ComradeBase: DomainParams

function plane_coords(N, planes)
    U_vals = range(-10.0e9, 10.0e9; length = N)
    U_final = vec(U_vals' .* ones(N))
    V_final = vec(ones(N)' .* U_vals)
    sz = (length(U_final), map(length, planes)...)
    U = similar(U_final, sz)
    V = similar(V_final, sz)
    for I in CartesianIndices(Base.tail(sz))
        U[:, I] .= U_final .* sum(Tuple(I))
        V[:, I] .= V_final .+ prod(Tuple(I))
    end
    return U, V
end

# Selecting a plane by its Ti and Fr values gives the (Node,) domain of that plane, whose
# points hold the plane's Ti and Fr.
function planes_match(N, planes)
    U, V = plane_coords(N, planes)
    npt = size(U, 1)
    d = ComradeBase.StructuredDomain((ComradeBase.Node(npt), planes...); U, V)
    img = IntensityMap(zeros(size(d)), d)
    C = true
    for I in CartesianIndices(map(length, planes))
        sel = map((p, i) -> DD.rebuild(p, DD.At(parent(p)[i])), planes, Tuple(I))
        for order in (sel, reverse(sel))
            sub = img[order...]
            plane = NamedTuple{map(DD.name, planes)}(map((p, i) -> parent(p)[i], planes, Tuple(I)))
            g = StructuredDomain((U = U[:, I], V = V[:, I]))
            C = C && (domainpoints(axisdims(sub)) == map(p -> merge(p, plane), domainpoints(g)))
        end
    end
    return C
end

@testset "Test plane selection for visdomain" begin
    ti = Ti(sort(10 * rand(10)))
    fr = Fr(sort(1.0e11 * rand(4)))
    @test planes_match(8, (ti, fr))
    @test planes_match(8, (ti,))
    @test planes_match(8, (fr,))
end

struct FrPower{T} <: DomainParams{T}
    α::T
    ν0::T
end
ComradeBase.paramfield(m::FrPower, p) = (p.Fr / m.ν0)^m.α
ComradeBase.apply_param(base, ::FrPower, f, p) = Base.broadcasted(*, base, f)
ComradeBase.stokes(m::FrPower, v) = m

struct Offset{T, A} <: DomainParams{T}
    off::A
end
Offset(off) = Offset{ComradeBase.paramtype(typeof(off)), typeof(off)}(off)
ComradeBase.apply_param(base, m::Offset, _, p) = Base.broadcasted(+, base, m.off)
ComradeBase.stokes(m::Offset, v) = Offset(stokes(m.off, v))

@testset "MultiDomainParams" begin
    ν0 = 230.0e9
    p = (; Fr = 2ν0)
    base = [1.0 2.0; 3.0 4.0]
    base_orig = copy(base)

    md = MultiDomainParams(base, FrPower(1.0, ν0), Offset(10.0))
    @test md isa DomainParams{Float64}
    @test ComradeBase.paramtype(typeof(md)) === Float64
    out = @inferred build_param(md, p)
    @test out ≈ 2 .* base .+ 10
    @test build_param(MultiDomainParams(base, Offset(10.0), FrPower(1.0, ν0)), p) ≈ 2 .* (base .+ 10)
    @test base == base_orig
    out[1, 1] = -999.0
    @test base == base_orig

    @test @inferred(build_param(MultiDomainParams(5.0, FrPower(1.0, ν0), Offset(1.0)), p)) === 11.0
    @test getparam((; a = md, b = 3.0), :a, p) ≈ 2 .* base .+ 10

    m1, m2 = FrPower(1.0, ν0), Offset(10.0)
    @test MultiDomainParams(MultiDomainParams(base, m1), m2) === MultiDomainParams(base, m1, m2)
    @test_throws "a `MultiDomainParams` cannot be a model in another chain" MultiDomainParams(base, MultiDomainParams(base, m1))
    @test_throws "transforms a base value and has none of its own" build_param(m1, p)
    @test @inferred(build_param((MultiDomainParams(5.0, m2), 2.0), p)) === (15.0, 2.0)
    @test getparam((; s = (MultiDomainParams(5.0, m2), 2.0)), :s, p) === (15.0, 2.0)

    @test startswith(sprint(show, md), "MultiDomainParams(2×2 Matrix{Float64}, ")
end

@testset "MultiDomainParams with polarized values" begin
    ν0 = 230.0e9
    p = (; Fr = 2ν0)
    s = StokesParams(1.0, 0.1, 0.2, 0.05)
    md = MultiDomainParams(s, FrPower(1.0, ν0))
    @test ComradeBase.paramtype(typeof(md)) === StokesParams{Float64}
    @test @inferred(build_param(md, p)) ≈ 2 .* s
    @test ComradeBase.paramtype(typeof(MultiDomainParams(1.0, Offset(s)))) === StokesParams{Float64}
    @test ComradeBase.paramtype(typeof(@inferred MultiDomainParams(1.0, FrPower(1.0, ν0), Offset(s)))) === StokesParams{Float64}
    @test ComradeBase.paramtype(typeof(@inferred MultiDomainParams(s, FrPower(1.0, ν0), Offset(s)))) === StokesParams{Float64}
    mdq = stokes(MultiDomainParams(s, Offset(s)), :Q)
    @test build_param(mdq, p) ≈ 0.2
end
