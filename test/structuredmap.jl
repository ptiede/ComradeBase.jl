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

struct FirstAlone <: ComradeBase.AbstractPartitionScheme end
ComradeBase.cutranges(::FirstAlone, v, n) = [p == 1 ? (1:1) : (2:length(v)) for p in 1:n]

@testset "Partitioned visibility domains" begin
    ti = frames(Ti, [0.0, 1.0, 2.0, 3.0], [0.9, 1.9, 2.9, 3.9])
    t = [0.1, 0.2, 0.3, 1.5, 2.1, 2.2, 2.3, 2.4, 2.5, 3.5]
    n = length(t)
    fr = Fr([230.0e9, 345.0e9])
    u = 1.0e6 .* randn(n)
    vis = StructuredDomain((Rec(n), fr); U = u, V = 1.0e6 .* randn(n), Ti = t, ant = collect(1:n))
    balanced = ComradeBase.BalancedPartition()
    byplanes(d, pd, k) = ComradeBase.partitiondomain(d, (Ti = k, Fr = 1), (Ti = ComradeBase.PlanePartition(pd), Fr = balanced))
    bydata(d, k) = ComradeBase.partitiondomain(d, (Ti = k, Fr = 1), (Ti = balanced, Fr = balanced))
    cuts(d, P) = parent(DD.lookup(DD.dims(dims(d), P)))

    @testset "uneven partitions" begin
        b = byplanes(vis, ti, 2)
        @test keys(b) == (:Rec, :Fr, :PT, :PF)
        @test size(b) == (6, 2, 2, 1)
        @test cuts(b, ComradeBase.PT) == [1:4, 5:10]
        @test cuts(b, ComradeBase.PF) == [1:2]
        @test dims(b)[2] == fr
        @test coordspans(b).U == (:Rec, :PT)
        @test coordspans(b).valid == (:Rec, :Fr, :PT, :PF)
        @test b.valid[:, 1, :, 1] == [i <= (p == 1 ? 4 : 6) for i in 1:6, p in 1:2]
        @test b.valid[:, 1, :, :] == b.valid[:, 2, :, :]
        @test b.U == [[u[1:4]; 0.0; 0.0] u[5:10]]
        @test b.Ti[5:6, 1] == [0.45, 0.45]
        @test frameindex(ti, vec(b.Ti)) == [1, 1, 1, 2, 1, 1, 3, 3, 3, 3, 3, 4]
        @test b.ant == [[1, 2, 3, 4, 1, 1] 5:10]
    end

    @testset "a plane-sliced domain keeps its plane" begin
        s = axisdims(IntensityMap(zeros(n, 2), vis)[Fr = 2])
        b = byplanes(s, ti, 2)
        @test DD.refdims(b) == DD.refdims(s)
        @test all(p -> p.Fr == fr[2], domainpoints(b))
    end

    @testset "an empty partition and an existing valid mask" begin
        late = StructuredDomain((Rec(n), fr); U = u, V = u, Ti = sort(t .+ 2.0 .* (t .< 2)), valid = (1:n) .!= 3)
        b = byplanes(late, frames(Ti, 0:6.0), 3)
        @test cuts(b, ComradeBase.PT) == [1:0, 1:10, 11:10]
        @test b.valid[:, 1, :, 1] == [falses(10) ((1:n) .!= 3) falses(10)]
        @test b.Ti[:, [1, 3]] == [fill(0.5, 10) fill(4.5, 10)]
        perfr = StructuredDomain((Rec(n), fr); U = u, V = u, Ti = t, valid = [true, false] => (:Fr,))
        bf = byplanes(perfr, ti, 2)
        @test coordspans(bf).valid == (:Rec, :Fr, :PT, :PF)
        @test bf.valid[:, :, 1, 1] == [i <= 4 && j == 1 for i in 1:6, j in 1:2]
    end

    @testset "padding stays in its partition's first plane" begin
        tend = Ti(DD.Lookups.Sampled([1.0, 2.0]; span = DD.Lookups.Regular(1.0), sampling = DD.Lookups.Intervals(DD.Lookups.End()), order = DD.Lookups.ForwardOrdered()))
        b = byplanes(StructuredDomain((; U = randn(3), V = randn(3), Ti = [0.2, 1.5, 1.7])), tend, 2)
        @test cuts(b, ComradeBase.PT) == [1:1, 2:3]
        @test b.Ti[2, 1] == 0.5
        @test frameindex(tend, vec(b.Ti)) == [1, 1, 2, 2]
    end

    @testset "split Ti and Fr" begin
        b = ComradeBase.partitiondomain(vis, (Ti = 2, Fr = 2), (Ti = ComradeBase.PlanePartition(ti), Fr = ComradeBase.PlanePartition(fr)))
        @test size(b) == (6, 1, 2, 2)
        @test cuts(b, ComradeBase.PF) == [1:1, 2:2]
        @test coordspans(b).Fr == (:Fr, :PF)
        @test b.Fr == [230.0e9 345.0e9]
        @test domainpoints(b)[1, 1, 2, 2].Fr == 345.0e9
        f = [230.0e9, 345.0e9, 230.0e9, 230.0e9, 345.0e9, 345.0e9, 230.0e9, 345.0e9, 230.0e9, 345.0e9]
        dfr = StructuredDomain((Rec(n),); U = randn(n), V = randn(n), Ti = t, Fr = f)
        @test_throws "`Ti` and `Fr` both split the visibility domain's records over devices" ComradeBase.partitiondomain(dfr, (Ti = 2, Fr = 2), (Ti = ComradeBase.PlanePartition(ti), Fr = ComradeBase.PlanePartition(fr)))
    end

    @testset "time stamps kept together along Rec" begin
        ts = [0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0]
        d = StructuredDomain((Rec(n), fr); U = u, V = u, Ti = ts)
        @test cuts(bydata(d, 2), ComradeBase.PT) == [1:5, 6:10]
        b = bydata(d, 3)
        @test cuts(b, ComradeBase.PT) == [1:3, 4:8, 9:10]
        @test b.valid[:, 1, :, 1] == [i <= length(r) for i in 1:5, r in cuts(b, ComradeBase.PT)]
        @test b.U[[4, 5], 1] == zeros(2) && b.U[3:5, 3] == zeros(3)
        @test b.Ti == [fill(0.0, 5) [1.0, 1.0, 2.0, 2.0, 2.0] [3.0, 3.0, 0.0, 0.0, 0.0]]
        @test dims(b)[2] == fr
        @test cuts(bydata(StructuredDomain((; U = u, V = u)), 4), ComradeBase.PT) == [1:2, 3:5, 6:7, 8:10]
        dnf = StructuredDomain((Rec(n), fr); U = randn(n, 2), V = randn(n, 2), Ti = repeat(ts, 1, 2))
        @test_throws "`Ti` coordinate to span only `Rec`, got (:Rec, :Fr)" bydata(dnf, 2)
    end

    @testset "fewer stamps than partitions" begin
        one = StructuredDomain((; U = u[1:6], V = u[1:6], Ti = fill(1.0, 6)))
        b = bydata(one, 3)
        @test cuts(b, ComradeBase.PT) == [1:0, 1:6, 7:6]
        @test b.valid[:, :, 1] == [falses(6) trues(6) falses(6)]
        @test b.U[:, :, 1] == [zeros(6) u[1:6] zeros(6)]
        @test b.Ti == fill(1.0, 6, 3, 1)
    end

    @testset "errors" begin
        @test_throws "no `Ti` coordinate" byplanes(StructuredDomain((; U = u, V = u)), ti, 2)
        dnf = StructuredDomain((Rec(n), fr); U = randn(n, 2), V = randn(n, 2), Ti = repeat(t, 1, 2))
        @test_throws "coordinate to span only `Rec`, got (:Rec, :Fr)" byplanes(dnf, ti, 2)
        @test_throws "4 planes, which do not split evenly over its 3 partitions" byplanes(vis, ti, 3)
        @test_throws "match no plane" byplanes(StructuredDomain((; U = u, V = u, Ti = t .+ 10)), ti, 2)
        shifted = axisdims(IntensityMap(zeros(n, 2), vis)[Rec([n; 1:(n - 1)])])
        @test_throws "`PlanePartition` needs the values it cuts and the image's `Ti` planes in increasing or decreasing order" byplanes(shifted, ti, 2)
        @test_throws "`BalancedPartition` needs the values it cuts in increasing or decreasing order" bydata(shifted, 2)
        @test_throws "not laid out in partitions" ComradeBase.tohost(IntensityMap(zeros(n, 2), vis), vis)
        other = StructuredDomain((Rec(n), Fr([1.0, 2.0])); U = u, V = u)
        @test_throws "are not the dims the domain was placed from" ComradeBase.partitionvalues(IntensityMap(zeros(n, 2), other), byplanes(vis, ti, 2), 0.0)
        planes = ComradeBase.PlanePartition(ti)
        @test isnothing(ComradeBase.checkcuts(byplanes(vis, ti, 2), :Ti, :PT, planes, 2))
        @test isnothing(ComradeBase.checkcuts(bydata(vis, 2), :Ti, :PT, balanced, 2))
        @test_throws "`Ti` partitions are not those of `PlanePartition`" ComradeBase.checkcuts(bydata(vis, 2), :Ti, :PT, planes, 2)
        @test_throws "`Ti` partitions are not those of `PlanePartition`" ComradeBase.checkcuts(byplanes(vis, ti, 2), :Ti, :PT, planes, 4)
    end

    @testset "a scheme of one's own" begin
        b = ComradeBase.partitiondomain(vis, (Ti = 2, Fr = 1), (Ti = FirstAlone(), Fr = balanced))
        @test cuts(b, ComradeBase.PT) == [1:1, 2:n]
        @test b.Ti[2:end, 1] == fill(first(t), n - 2)
        @test_throws "are not 3 ranges that cover the $n entries once" ComradeBase.partitiondomain(vis, (Ti = 3, Fr = 1), (Ti = FirstAlone(), Fr = balanced))
        @test_throws "`FirstAlone` cuts `Ti` by its values, but the visibility domain has no `Ti` coordinate" ComradeBase.partitiondomain(StructuredDomain((; U = u, V = u)), (Ti = 2, Fr = 1), (Ti = FirstAlone(), Fr = balanced))
    end

    @testset "decreasing order" begin
        rev = axisdims(IntensityMap(zeros(n, 2), vis)[Rec(n:-1:1)])
        flip(r) = (n + 1 - last(r)):(n + 1 - first(r))
        @test cuts(byplanes(rev, ti, 2), ComradeBase.PT) == map(flip, cuts(byplanes(vis, ti, 2), ComradeBase.PT))
        @test cuts(bydata(rev, 2), ComradeBase.PT) == reverse(map(flip, cuts(bydata(vis, 2), ComradeBase.PT)))
        x = IntensityMap(randn(n, 2), rev)
        b = byplanes(rev, ti, 2)
        @test baseimage(ComradeBase.tohost(IntensityMap(ComradeBase.partitionvalues(x, b, 0.0), b), rev)) == baseimage(x)
        dec = StructuredDomain((Rec(n), Fr([345.0e9, 230.0e9])); U = u, V = u)
        @test cuts(ComradeBase.partitiondomain(dec, (Ti = 1, Fr = 2), (Ti = balanced, Fr = balanced)), ComradeBase.PF) == [1:1, 2:2]
    end

    @testset "carrying maps over and back" begin
        b = byplanes(vis, ti, 2)
        x = IntensityMap(randn(ComplexF64, n, 2), vis)
        y = IntensityMap(ComradeBase.partitionvalues(x, b, 0.0im), b)
        @test baseimage(y)[5:6, :, 1, 1] == zeros(2, 2)
        back = tohost(y, vis)
        @test axisdims(back) === vis
        @test baseimage(back) == baseimage(x)

        c = IntensityMap(FieldDimArray{SMatrix{2, 2}}(rand(ComplexF64, n, 2, 2, 2)), vis)
        yc = IntensityMap(ComradeBase.partitionvalues(c, b, zero(eltype(c))), b)
        @test yc isa CoherencyMap
        @test parent(baseimage(yc))[1:4, :, 1, 1, :, :] == parent(baseimage(c))[1:4, :, :, :]
        @test iszero(parent(baseimage(yc))[5:6, :, 1, 1, :, :])
        @test parent(baseimage(tohost(yc, vis))) == parent(baseimage(c))

        @test vec(baseimage(y))[ComradeBase.placedindex(dims(vis), b)] == baseimage(x)
        b2 = ComradeBase.partitiondomain(vis, (Ti = 2, Fr = 2), (Ti = balanced, Fr = balanced))
        @test vec(ComradeBase.partitionvalues(x, b2, 0.0im))[ComradeBase.placedindex(dims(vis), b2)] == baseimage(x)

        @test_throws "the domain was placed from 10 entries along `Rec` and 2 along `Fr`, but the map has size (5, 2)" ComradeBase.partitionvalues(x[Rec(1:5)], b, 0.0im)
        @test_throws DimensionMismatch ComradeBase.partitionvalues(IntensityMap(randn(n), StructuredDomain((; U = u, V = u))), b, 0.0)
        @test_throws DimensionMismatch tohost(y, StructuredDomain((; U = u, V = u)))
    end
end
