using ComradeBase: StructuredDomain, Rec, coordspans, allocate_vismap, allocate_imgmap,
    IsPolarized, NotPolarized

@testset "IntensityMap over StructuredDomain" begin
    npt, nti, nfr = 7, 3, 2
    ti = [0.0, 1.0, 2.0]
    fr = [230.0e9, 345.0e9]

    @testset "(Rec,)" begin
        d = StructuredDomain((U = randn(npt), V = randn(npt)); header = ComradeBase.NoHeader())
        data = randn(npt)
        img = IntensityMap(data, d)
        @test img isa IntensityMap{Float64, 1}
        @test baseimage(img) === data
        @test axisdims(img) === d
        @test dims(img) === dims(d)
        @test header(img) == ComradeBase.NoHeader()
        @test executor(img) == Serial()
        @test domainpoints(img) == domainpoints(d)
        @test img.U === d.U
        @test propertynames(img) == propertynames(d)
        @test IntensityMap(img, d) === img
        @test_throws "IntensityMap data has size (8,), but the StructuredDomain has size (7,)" IntensityMap(randn(npt + 1), d)
        @test_throws DimensionMismatch IntensityMap(randn(npt, 2), d)

        b = img .* 2 .+ 1
        @test b isa IntensityMap
        @test axisdims(b) === d
        @test baseimage(b) == 2 .* data .+ 1
        b2 = img .+ data
        @test b2 isa IntensityMap
        @test baseimage(b2) == 2 .* data
        img2 = copy(img)
        img2 .= 3.0
        @test all(==(3.0), baseimage(img2))
        @test baseimage(img) == data

        s = similar(img)
        @test s isa IntensityMap && axisdims(s) === d
        s2 = similar(img, ComplexF32)
        @test s2 isa IntensityMap{ComplexF32} && axisdims(s2) === d
        c = copy(img)
        @test c isa IntensityMap && c == img && baseimage(c) !== data

        @test img[3] == data[3]
        @test img[Rec(3)] == data[3]
        sub = img[2:4]
        @test sub isa IntensityMap
        @test baseimage(sub) == data[2:4]
        @test axisdims(sub).U == d.U[2:4]
        @test parent(dims(sub, Rec)) == 2:4
        v = view(img, [1, 5])
        @test v isa IntensityMap
        @test parent(v) isa SubArray
        @test baseimage(v) == data[[1, 5]]
        @test axisdims(v).V == d.V[[1, 5]]
        sel = img[Rec = DD.At([2, 6])]
        @test baseimage(sel) == data[[2, 6]]
        @test axisdims(sel).U == d.U[[2, 6]]
    end

    @testset "(Rec, Ti, Fr)" begin
        U = randn(npt, nti, nfr)
        V = randn(npt, nti)
        t = rand(npt, nti)
        d = StructuredDomain((Rec(npt), Ti(ti), Fr(fr)); U, V, Ti = t => (:Rec, :Ti))
        data = randn(npt, nti, nfr)
        img = IntensityMap(data, d)
        @test img isa IntensityMap{Float64, 3}
        @test keys(named_dims(img)) == (:Rec, :Ti, :Fr)
        @test_throws "IntensityMap data has size (7, 3), but the StructuredDomain has size (7, 3, 2)" IntensityMap(randn(npt, nti), d)

        b = img .^ 2
        @test b isa IntensityMap && axisdims(b) === d
        @test baseimage(b) == data .^ 2
        bw = img .* reshape(fr, 1, 1, nfr)
        @test bw isa IntensityMap && axisdims(bw) === d
        @test baseimage(bw) ≈ data .* reshape(fr, 1, 1, nfr)

        x = img[Fr = DD.At(345.0e9)]
        @test x isa IntensityMap{Float64, 2}
        @test keys(axisdims(x)) == (:Rec, :Ti)
        @test baseimage(x) == data[:, :, 2]
        @test coordspans(axisdims(x)) == (U = (:Rec, :Ti), V = (:Rec, :Ti), Ti = (:Rec, :Ti))
        @test axisdims(x).U ≈ d.U[:, :, 2]
        @test axisdims(x).V == d.V
        @test only(DD.refdims(x)) == Fr([345.0e9])

        y = img[Ti = 1:2]
        @test y isa IntensityMap{Float64, 3}
        @test size(y) == (npt, 2, nfr)
        @test baseimage(y) == data[:, 1:2, :]
        @test axisdims(y).Ti == t[:, 1:2]
        @test axisdims(y).U ≈ d.U[:, 1:2, :]

        z = img[Ti = DD.At(1.0)]
        @test size(z) == (npt, nfr)
        @test coordspans(axisdims(z)) == (U = (:Rec, :Fr), V = (:Rec,), Ti = (:Rec,))
        @test axisdims(z).U ≈ d.U[:, 2, :]
        @test domainpoints(z)[3, 2].Ti == t[3, 2]

        p = img[Rec = 2:3, Fr = 1:1]
        @test size(p) == (2, nti, 1)
        @test axisdims(p).U ≈ d.U[2:3, :, 1:1]

        @inferred img[Rec = 2:3]
        @inferred img[Rec = [3, 1]]
        @inferred img[Fr = 2]
        @inferred view(img, Ti = 3)
        @inferred domainpoints(d)[2, 3, 1]
        @inferred ComradeBase.shapedcoords(d)

        vw = view(img, Ti = 3)
        @test vw isa IntensityMap
        @test parent(vw) isa SubArray
        vw .= 0
        @test all(iszero, data[:, 3, :])

        q = img[Rec(2)]
        @test q isa DD.DimArray
        @test !(q isa IntensityMap)
        @test dims(q) == (dims(img, Ti), dims(img, Fr))
        @test parent(q) == data[2, :, :]

        @test_throws "cannot take dims (:Rec, :Ti, :Fr) with size (7, 1, 2)" sum(img; dims = :Ti)
        @test sum(DD.DimArray(img); dims = :Ti) isa DD.DimArray

        for dim in (Rec, Ti, Fr)
            r = reverse(img; dims = dim)
            @test baseimage(r) == reverse(data; dims = DD.dimnum(img, dim))
            @test domainpoints(r) == reverse(domainpoints(img); dims = DD.dimnum(img, dim))
            @inferred DD.rebuild(img; data = baseimage(r), dims = DD.dims(r))
        end
        @inferred img .* 2
        @test_throws "cannot take a `Rec` lookup that is not a reordering" DD.set(img, Rec => (1:npt) .+ npt)
    end

    @testset "slicing other coordinates" begin
        u = 1.0e6 .* randn(npt)
        fobs = fr' .+ 1.0e6 .* (1:npt)
        d = StructuredDomain((Rec(npt), Fr(1:nfr)); U = randn(npt, nfr), V = randn(npt, nfr), u, Fr = fobs)
        x = IntensityMap(randn(npt, nfr), d)[Fr = 2]
        @test coordspans(axisdims(x)) == (U = (:Rec,), V = (:Rec,), u = (:Rec,), Fr = (:Rec,))
        @test axisdims(x).u == u
        @test axisdims(x).U == d.U[:, 2]

        dw = StructuredDomain((Rec(npt), Fr(1:nfr)); U = randn(npt, nfr), V = randn(npt, nfr), w = fr => (:Fr,))
        y = IntensityMap(randn(npt, nfr), dw)[Fr = 2]
        @test coordspans(axisdims(y)) == (U = (:Rec,), V = (:Rec,), w = ())
        @test axisdims(y).w == fill(fr[2])
    end

    @testset "scalar plane slices" begin
        d = StructuredDomain((Rec(npt), Ti(ti), Fr(fr)); U = randn(npt, nti, nfr), V = randn(npt, nti))
        img = IntensityMap(randn(npt, nti, nfr), d)
        g = axisdims(img[Rec = 1:3, Fr = 2])
        @test DD.refdims(g) == (Fr([fr[2]]),)
        @test domainpoints(g)[2, 3] == (U = d.U[2, 3, 2], V = d.V[2, 3], Ti = ti[3], Fr = fr[2])
        @test ComradeBase.shapedcoords(g).Fr == fill(fr[2], 1, 1)
        @test g.Fr == [fr[2]]
        @inferred domainpoints(g)[2, 3]
        @inferred ComradeBase.shapedcoords(g)

        y = img[Ti = 1, Fr = 2]
        @test domainpoints(y)[4] == (U = d.U[4, 1, 2], V = d.V[4, 1], Ti = ti[1], Fr = fr[2])
        @test_throws "holds one value, but `Fr` has 2" DD.rebuild(g; refdims = (Fr(fr),))
    end

    @testset "rectilinear-only methods" begin
        img = IntensityMap(rand(npt), StructuredDomain((U = randn(npt), V = randn(npt))))
        @test_throws MethodError pixelsizes(img)
        @test_throws MethodError fieldofview(img)
        @test_throws MethodError fluxdensity(img)
        @test_throws MethodError centroid(img)
        @test_throws MethodError second_moment(img)
        @test_throws MethodError phasecenter(img)
    end

    @testset "eltype" begin
        d32 = StructuredDomain((U = randn(Float32, npt), V = randn(Float32, npt)))
        @test @inferred(eltype(d32)) === Float32
        dmix = StructuredDomain((U = randn(Float32, npt), V = randn(npt)))
        @test @inferred(eltype(dmix)) === Float64
        dn = StructuredDomain((Rec(npt),); W = randn(npt))
        @test_throws "has no `U`" eltype(dn)
        @test_throws "has no `U`" eltype(StructuredDomain((Rec(npt), Fr(fr)); u = randn(npt), v = randn(npt)))
        dxy = StructuredDomain((X = randn(Float32, npt), Y = randn(Float32, npt)))
        @test @inferred(eltype(dxy)) === Float32
        @test_throws "needs both `X` and `Y`, but `Y` is missing" eltype(StructuredDomain((X = randn(npt),)))
    end

    @testset "create_map and allocate" begin
        d = StructuredDomain((Rec(npt), Ti(ti), Fr(fr)); U = randn(npt, nti, nfr), V = randn(npt, nti, nfr))
        data = randn(npt, nti, nfr)
        @test ComradeBase.create_map(data, d) == IntensityMap(data, d)
        @test ComradeBase.create_vismap(data, d) isa IntensityMap
        a = ComradeBase.allocate_map(Array{Float32}, d)
        @test a isa IntensityMap{Float32, 3}
        @test axisdims(a) === d
        for m in (BlobTest(2.0), GaussTest())
            vm = allocate_vismap(m, d)
            @test vm isa IntensityMap{ComplexF64, 3}
            @test size(vm) == size(d)
            @test axisdims(vm) === d
            im = allocate_imgmap(m, d)
            @test im isa IntensityMap{Float64, 3}
            vp = ComradeBase._allocate_vismap(IsPolarized(), m, d)
            @test vp isa StokesMap{ComplexF64, 3}
            @test baseimage(vp) isa FieldDimArray{StokesParams{ComplexF64}, 3, Array{ComplexF64, 4}}
            @test size(vp) == size(d)
            @test size(parent(baseimage(vp))) == (size(d)..., 4)
            @test stokes(vp, :I) isa IntensityMap{ComplexF64, 3}
            ip = ComradeBase._allocate_imgmap(IsPolarized(), m, d)
            @test ip isa StokesMap{Float64, 3}
        end
        dm = StructuredDomain((Rec(npt), Fr(fr)); U = randn(npt), V = randn(npt))
        @test allocate_vismap(BlobTest(2.0), dm) isa IntensityMap{ComplexF64, 2}
        d32 = StructuredDomain((U = randn(Float32, npt), V = randn(Float32, npt)))
        @test allocate_vismap(GaussTest(), d32) isa IntensityMap{ComplexF32, 1}
    end
end

@testset "Partitioned visibility domains" begin
    ti = frames(Ti, [0.0, 1.0, 2.0, 3.0], [0.9, 1.9, 2.9, 3.9])
    t = [0.1, 0.2, 0.3, 1.5, 2.1, 2.2, 2.3, 2.4, 2.5, 3.5]
    n = length(t)
    fr = Fr([230.0e9, 345.0e9])
    u = 1.0e6 .* randn(n)
    vis = StructuredDomain((Rec(n), fr); U = u, V = 1.0e6 .* randn(n), Ti = t, ant = collect(1:n))
    lookupof(d) = parent(DD.lookup(first(dims(d))))

    @testset "uneven partitions" begin
        b = ComradeBase.partitiondomain(vis, (ti,), (2,))
        @test lookupof(b) == [1, 2, 3, 4, 0, 0, 5, 6, 7, 8, 9, 10]
        @test b.valid == (lookupof(b) .!= 0)
        @test coordspans(b).valid == (:Rec,)
        @test b.U == [u[1:4]; 0.0; 0.0; u[5:10]]
        @test b.Ti[5:6] == [0.45, 0.45]
        @test frameindex(ti, b.Ti) == [1, 1, 1, 2, 1, 1, 3, 3, 3, 3, 3, 4]
        @test b.ant == [1, 2, 3, 4, 4, 4, 5, 6, 7, 8, 9, 10]
        @test dims(b)[2] == fr
        @test b.U[lookupof(b) .!= 0] == vis.U
    end

    @testset "a plane-sliced domain keeps its plane" begin
        s = axisdims(IntensityMap(zeros(n, 2), vis)[Fr = 2])
        b = ComradeBase.partitiondomain(s, (ti,), (2,))
        @test DD.refdims(b) == DD.refdims(s)
        @test all(p -> p.Fr == fr[2], domainpoints(b))
    end

    @testset "an empty partition and an existing valid mask" begin
        late = StructuredDomain((Rec(n), fr); U = u, V = u, Ti = t .+ 2.0 .* (t .< 2), valid = (1:n) .!= 3)
        b = ComradeBase.partitiondomain(late, (frames(Ti, 0:6.0),), (3,))
        @test lookupof(b) == [zeros(Int, 10); 1:10; zeros(Int, 10)]
        @test b.valid == [falses(10); (1:n) .!= 3; falses(10)]
        @test b.Ti[[1:10; 21:30]] == [fill(0.5, 10); fill(4.5, 10)]
        perfr = StructuredDomain((Rec(n), fr); U = u, V = u, Ti = t, valid = [true, false] => (:Fr,))
        bf = ComradeBase.partitiondomain(perfr, (ti,), (2,))
        @test coordspans(bf).valid == (:Rec, :Fr)
        @test bf.valid == (lookupof(bf) .!= 0) .& [true false]
    end

    @testset "points in any order" begin
        rev = axisdims(IntensityMap(zeros(n, 2), vis)[Rec(n:-1:1)])
        b = ComradeBase.partitiondomain(rev, (ti,), (2,))
        @test lookupof(b) == [4, 3, 2, 1, 0, 0, 10, 9, 8, 7, 6, 5]
        @test b.Ti[lookupof(b) .!= 0] == t[[4, 3, 2, 1, 10, 9, 8, 7, 6, 5]]
        x = IntensityMap(randn(n, 2), vis)
        @test ComradeBase.partitionvalues(x[Rec(n:-1:1)], b, 0.0) == ComradeBase.partitionvalues(x, b, 0.0)
        @test ComradeBase.partitionvalues(x, b, 0.0)[1, :] == baseimage(x)[4, :]
    end

    @testset "padding stays in its partition's first plane" begin
        tend = Ti(DD.Lookups.Sampled([1.0, 2.0]; span = DD.Lookups.Regular(1.0), sampling = DD.Lookups.Intervals(DD.Lookups.End()), order = DD.Lookups.ForwardOrdered()))
        b = ComradeBase.partitiondomain(StructuredDomain((; U = randn(3), V = randn(3), Ti = [0.2, 1.5, 1.7])), (tend,), (2,))
        @test lookupof(b) == [1, 0, 2, 3]
        @test b.Ti[2] == 0.5
        @test frameindex(tend, b.Ti) == [1, 1, 2, 2]
    end

    @testset "two split plane dims" begin
        f = [230.0e9, 345.0e9, 230.0e9, 230.0e9, 345.0e9, 345.0e9, 230.0e9, 345.0e9, 230.0e9, 345.0e9]
        dfr = StructuredDomain((Rec(n),); U = randn(n), V = randn(n), Ti = t, Fr = f)
        p = sortperm(collect(zip(cld.(frameindex(ti, t), 2), f)))
        ds = StructuredDomain((Rec(n),); U = randn(n), V = randn(n), Ti = t[p], Fr = f[p])
        b = ComradeBase.partitiondomain(ds, (ti, fr), (2, 2))
        @test lookupof(b) == [1, 2, 3, 0, 4, 0, 0, 0, 5, 6, 0, 0, 7, 8, 9, 10]
        @test b.Fr[[4, 6, 11]] == [230.0e9, 345.0e9, 230.0e9]
        @test b.Ti[[4, 6, 11]] == [0.45, 0.45, 2.45]
        bu = ComradeBase.partitiondomain(dfr, (ti, fr), (2, 2))
        @test lookupof(bu) == map(s -> s == 0 ? 0 : p[s], lookupof(b))
        real = lookupof(bu) .!= 0
        @test bu.Ti[real] == t[lookupof(bu)[real]]
        @test bu.Fr[real] == f[lookupof(bu)[real]]
        @test bu.U[real] == dfr.U[lookupof(bu)[real]]
    end

    @testset "time stamps kept together along Rec" begin
        ts = [0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0]
        d = StructuredDomain((Rec(n), fr); U = u, V = u, Ti = ts)
        @test lookupof(ComradeBase.partitiondomain(d, 2)) == 1:10
        b = ComradeBase.partitiondomain(d, 3)
        @test lookupof(b) == [1, 2, 3, 0, 0, 4, 5, 6, 7, 8, 9, 10, 0, 0, 0]
        @test b.valid == (lookupof(b) .!= 0)
        @test b.U[[4, 5, 13, 14, 15]] == zeros(5)
        @test b.Ti == [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0, 3.0]
        @test dims(b)[2] == fr
        rev = axisdims(IntensityMap(zeros(n, 2), d)[Rec(n:-1:1)])
        @test lookupof(ComradeBase.partitiondomain(rev, 2)) == [5, 4, 3, 2, 1, 10, 9, 8, 7, 6]
        @test lookupof(ComradeBase.partitiondomain(StructuredDomain((; U = u, V = u)), 4)) == [1, 2, 0, 3, 4, 5, 6, 7, 0, 8, 9, 10]
        dnf = StructuredDomain((Rec(n), fr); U = randn(n, 2), V = randn(n, 2), Ti = repeat(ts, 1, 2))
        @test_throws "`Ti` coordinate must span only `Rec`, got (:Rec, :Fr)" ComradeBase.partitiondomain(dnf, 2)
        @test_throws "`Rec` lookup contains 0" ComradeBase.partitiondomain(b, 2)
        @test_throws "`Rec` lookup repeats values" ComradeBase.partitiondomain(StructuredDomain((Rec([1, 1, 2]),); U = u[1:3], V = u[1:3], Ti = ts[1:3]), 2)
    end

    @testset "fewer stamps than partitions" begin
        one = StructuredDomain((; U = u[1:6], V = u[1:6], Ti = fill(1.0, 6)))
        b = ComradeBase.partitiondomain(one, 3)
        @test lookupof(b) == [zeros(Int, 6); 1:6; zeros(Int, 6)]
        @test b.valid == (lookupof(b) .!= 0)
        @test b.U == [zeros(6); u[1:6]; zeros(6)]
        @test b.Ti == fill(1.0, 18)
    end

    @testset "errors" begin
        @test_throws "no `Ti` coordinate" ComradeBase.partitiondomain(StructuredDomain((; U = u, V = u)), (ti,), (2,))
        dnf = StructuredDomain((Rec(n), fr); U = randn(n, 2), V = randn(n, 2), Ti = repeat(t, 1, 2))
        @test_throws "coordinate must span only `Rec`, got (:Rec, :Fr)" ComradeBase.partitiondomain(dnf, (ti,), (2,))
        @test_throws "4 planes, which do not split evenly over its 3 shards" ComradeBase.partitiondomain(vis, (ti,), (3,))
        @test_throws "match no plane" ComradeBase.partitiondomain(StructuredDomain((; U = u, V = u, Ti = t .+ 10)), (ti,), (2,))
        @test_throws "`Rec` lookup contains 0" ComradeBase.partitiondomain(StructuredDomain((Rec(0:(n - 1)),); U = u, V = u, Ti = t), (ti,), (2,))
    end

    @testset "carrying maps over and back" begin
        b = ComradeBase.partitiondomain(vis, (ti,), (2,))
        x = IntensityMap(randn(ComplexF64, n, 2), vis)
        y = IntensityMap(ComradeBase.partitionvalues(x, b, 0.0im), b)
        @test baseimage(y)[5:6, :] == zeros(2, 2)
        back = y[Rec(DD.Where(!=(0)))]
        @test baseimage(back) == baseimage(x)
        @test axisdims(back).U == u
        @test axisdims(back).Ti == t
        @test all(axisdims(back).valid)

        c = IntensityMap(FieldDimArray{SMatrix{2, 2}}(rand(ComplexF64, n, 2, 2, 2)), vis)
        yc = IntensityMap(ComradeBase.partitionvalues(c, b, zero(eltype(c))), b)
        @test yc isa CoherencyMap
        @test parent(baseimage(yc))[[1:4; 7:12], :, :, :] == parent(baseimage(c))
        @test iszero(parent(baseimage(yc))[5:6, :, :, :])
        @test parent(baseimage(yc[Rec(DD.Where(!=(0)))])) == parent(baseimage(c))
        @test y[Rec(DD.At(5))] == x[Rec(5)]

        @test y[Rec(DD.At(lookupof(vis)))] == y[Rec(DD.Where(!=(0)))]
        @test_throws "must hold each of the domain's `Rec` values" ComradeBase.partitionvalues(x[Rec(1:5)], b, 0.0im)
        @test_throws "must hold each of the domain's `Rec` values" ComradeBase.partitionvalues(x[Rec([1:9; 9])], b, 0.0im)
        @test_throws DimensionMismatch ComradeBase.partitionvalues(IntensityMap(randn(n), StructuredDomain((; U = u, V = u))), b, 0.0)
    end
end
