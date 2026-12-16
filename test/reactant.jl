using Reactant
using ComradeBase: PT, PF
Reactant.set_default_backend("cpu")

# The optimized module of a map computation is plain elementwise work over full arrays.
function test_clean_hlo(hlo)
    for op in ("stablehlo.while", "stablehlo.scatter", "enzyme.batch", "dynamic_slice", "dynamic_update_slice")
        @test !occursin(op, hlo)
    end
    return nothing
end

@testset "Reactant" begin
    x = rand(54, 32)
    r = Reactant.to_rarray(x)

    @test @jit(ComradeBase.rgetindex(r, 10)) ≈ x[10]

    @test ComradeBase.rgetindex(x, 1:10) ≈ x[1:10]
    @test ComradeBase.rgetindex(x, :, 1) ≈ x[:, 1]
    @test ComradeBase.rgetindex(x, 1) ≈ x[1]

    @test @jit(ComradeBase.rgetindex(r, 1:10)) ≈ x[1:10]
    @test @jit(ComradeBase.rgetindex(r, :, 1)) ≈ x[:, 1]
    @test @jit(ComradeBase.rgetindex(r, 1:2, 1:2)) ≈ x[1:2, 1:2]

    @jit(ComradeBase.rsetindex!(r, 3.14, 20))
    @test @allowscalar ComradeBase.rgetindex(r, 20) ≈ 3.14
    @jit(ComradeBase.setindex!(r, ones(10, 10), 1:10, 1:10))
    @test ComradeBase.rgetindex(r, 1:10, 1:10) ≈ ones(10, 10)

    g = spatialgrid(10.0, 10.0, 8, 8)
    go = @jit(identity(g))
    @test executor(go) isa ComradeBase.ReactantEx

    @testset "a traced RectiGrid keeps its dims on the host" begin
        gtf = gridproduct(spatialgrid(10.0, 10.0, 8, 8; posang = 0.3), frames(Ti, [0.0, 1.0], [1.0, 2.0]), Fr([230.0e9, 345.0e9]))
        r = Reactant.to_rarray(gtf)
        @test executor(r) === ComradeBase.ReactantEx()
        @test dims(r) == dims(gtf)
        @test ComradeBase.posang(r) === ComradeBase.posang(gtf)
        img = Reactant.to_rarray(IntensityMap(rand(size(gtf)...), gtf))
        @test baseimage(img) isa Reactant.ConcreteRArray
        @test dims(axisdims(img)) == dims(gtf)
    end

    m1 = BlobTest(4.0)
    m2 = @jit BlobTest(ConcreteRNumber(m1.size))

    guv = StructuredDomain((; U = 0.2 * randn(64), V = 0.2 * randn(64)))
    guvr = Reactant.to_rarray(guv)

    @test baseimage(@jit(intensitymap(m2, go))) ≈ baseimage(intensitymap(m1, g))
    @test baseimage(@jit(visibilitymap(m2, guvr))) ≈ baseimage(visibilitymap(m1, guv))
    test_clean_hlo(repr(@code_hlo intensitymap(m2, go)))
    test_clean_hlo(repr(@code_hlo visibilitymap(m2, guvr)))
    function halve(x)
        @trace while sum(x) > 1
            x = x ./ 2
        end
        return x
    end
    @test occursin("stablehlo.while", repr(@code_hlo halve(Reactant.to_rarray(rand(4, 4)))))

    for (extra, posang) in (((Fr([230.0e9, 345.0e9]),), 0.0), ((), 0.3), ((Fr([230.0e9, 345.0e9]),), 0.3))
        gf = gridproduct(spatialgrid(10.0, 10.0, 8, 6; posang), extra...)
        @test Array(baseimage(@jit(intensitymap(m2, @jit(identity(gf)))))) ≈ baseimage(intensitymap(m1, gf))
        guvf = RectiGrid((U(range(-0.2, 0.2; length = 8)), V(range(-0.2, 0.2; length = 6)), extra...); posang)
        @test Array(baseimage(@jit(visibilitymap(m2, @jit(identity(guvf)))))) ≈ baseimage(visibilitymap(m1, guvf))
        test_clean_hlo(repr(@code_hlo intensitymap(m2, @jit(identity(gf)))))
        test_clean_hlo(repr(@code_hlo visibilitymap(m2, @jit(identity(guvf)))))
    end

    g32 = RectiGrid(
        (X(range(-1.0f0, 1.0f0; length = 4)), Y(range(-2.0f0, 2.0f0; length = 3)), Fr([230.0e9, 345.0e9]));
        posang = 0.3f0
    )
    g32r = @jit(identity(g32))
    img32 = @jit(intensitymap(PointSum(), g32r))
    @test eltype(baseimage(img32)) === Float32
    @test Array(baseimage(img32)) ≈ baseimage(intensitymap(PointSum(), g32))
    @test !occursin("f64", repr(@code_hlo intensitymap(PointSum(), g32r)))

    img1 = intensitymap(m1, g)
    img2 = @jit(intensitymap(m2, go))

    # circ shift the image so we get an actual centroid
    img1 = circshift(img1, (2, 3))
    img2 = Reactant.to_rarray(img1) #circshift stackoverflows with Reactant TODO: fix this

    c1 = centroid(img1)
    c2 = @jit(centroid(img2))
    @test c1[1] ≈ c2[1]
    @test c1[2] ≈ c2[2]

    @testset "second_moment" begin
        for posang in (0.0, 0.3), center in (true, false)
            imgp = circshift(intensitymap(m1, spatialgrid(10.0, 10.0, 8, 8; posang)), (2, 3))
            @test map(Float64, @jit(second_moment(Reactant.to_rarray(imgp); center))) ≈ second_moment(imgp; center)
        end
    end

    @testset "moments of a map with planes" begin
        gf = spatialgrid(10.0, 10.0, 8, 8; posang = 0.3) ⊗ Fr([86.0e9, 230.0e9, 345.0e9])
        imf = IntensityMap(rand(8, 8, 3), gf)
        imr = Reactant.to_rarray(imf)
        @test Array(parent(baseimage(@jit(centroid(imr))))) ≈ parent(baseimage(centroid(imf)))
        for center in (true, false)
            @test Array(parent(baseimage(@jit(second_moment(imr; center))))) ≈ parent(baseimage(second_moment(imf; center)))
        end
        test_clean_hlo(repr(@code_hlo centroid(imr)))
        test_clean_hlo(repr(@code_hlo second_moment(imr)))
    end

    @testset "centroid of a Float32 image on a Float64 grid" begin
        im32 = IntensityMap(rand(Float32, 8, 6), spatialgrid(10.0, 10.0, 8, 6; posang = 0.3))
        c = @jit(centroid(Reactant.to_rarray(im32)))
        @test map(Float32, c) ≈ centroid(im32)
    end

    @testset "traced program of `centroid` does not grow with the image" begin
        nlines(n) = count('\n', repr(@code_hlo optimize = false centroid(Reactant.to_rarray(IntensityMap(rand(n, n), spatialgrid(10.0, 10.0, n, n))))))
        @test nlines(8) == nlines(16)
    end

    @testset "StructuredDomain" begin
        npt = 6
        ti = [0.0, 1.0, 2.0]
        fr = [230.0e9, 345.0e9]
        U = randn(Float32, npt, 3, 2)
        V = randn(Float32, npt, 3, 2)
        d = ComradeBase.StructuredDomain((ComradeBase.Rec(npt), Ti(ti), Fr(fr)); U, V)
        dr = Reactant.to_rarray(d)
        @test ComradeBase.coords(dr).U isa Reactant.ConcreteRArray{Float32, 3}
        @test dims(dr) === dims(d)
        @test executor(dr) isa ComradeBase.ReactantEx
        @test @jit(sum(ComradeBase.coords(dr).U)) ≈ sum(U)
        @test @jit(sum(ComradeBase.coords(d).U)) ≈ sum(U)

        dout = @jit(identity(dr))
        @test dout isa ComradeBase.StructuredDomain
        @test dims(dout) == dims(d)
        @test parent(parent(dims(dout, Fr))) isa Vector{Float64}
        @test Array(ComradeBase.coords(dout).V) ≈ V

        dm = ComradeBase.StructuredDomain(
            (ComradeBase.Rec(npt), Fr(fr)); U = 0.1 .* randn(npt), V = 0.1 .* randn(npt)
        )
        sumU(d) = sum(d.U)
        @test @jit(sumU(Reactant.to_rarray(dm))) ≈ sum(dm.U)

        function vissize(m, d)
            vis = ComradeBase.allocate_vismap(m, d)
            return size(baseimage(vis)), baseimage(vis) isa Reactant.TracedRArray{ComplexF32, 3}
        end
        @test @jit(vissize(m1, dr)) == ((npt, 3, 2), true)
        function visfill(m, d)
            vis = ComradeBase.allocate_vismap(m, d)
            baseimage(vis) .= 1
            return baseimage(vis)
        end
        filled = @jit(visfill(m1, dr))
        @test size(filled) == size(d)
        @test all(==(1), Array(filled))
        function polsize(m, d)
            vis = ComradeBase._allocate_vismap(ComradeBase.IsPolarized(), m, d)
            return size(baseimage(stokes(vis, :Q)))
        end
        @test @jit(polsize(m1, dr)) == (npt, 3, 2)

        @testset "analytic maps under @jit" begin
            mp = PolTest(1.5)
            mpr = @jit PolTest(ConcreteRNumber(mp.size))
            d2 = ComradeBase.StructuredDomain(
                (ComradeBase.Rec(npt), Fr(fr)); U = 0.1 .* randn(npt), V = 0.1 .* randn(npt)
            )
            d3 = ComradeBase.StructuredDomain(
                (ComradeBase.Rec(npt), Ti(ti), Fr(fr)); U = 0.1 .* randn(npt, 3, 2), V = 0.1 .* randn(npt, 3, 2)
            )
            for d in (d2, d3)
                dr = Reactant.to_rarray(d)
                @test Array(baseimage(@jit(visibilitymap(m2, dr)))) ≈ baseimage(visibilitymap(m1, d))
                vp = @jit(visibilitymap(mpr, dr))
                @test vp isa StokesMap
                @test Array(parent(baseimage(vp))) ≈ parent(baseimage(visibilitymap(mp, d)))
                test_clean_hlo(repr(@code_hlo visibilitymap(m2, dr)))
                test_clean_hlo(repr(@code_hlo visibilitymap(mpr, dr)))
            end
            dpt = StructuredDomain((; U = 0.2 .* randn(npt), V = 0.2 .* randn(npt)))
            vpt = @jit(visibilitymap(mpr, Reactant.to_rarray(dpt)))
            @test Array(parent(baseimage(vpt))) ≈ parent(baseimage(visibilitymap(mp, dpt)))
            test_clean_hlo(repr(@code_hlo visibilitymap(mpr, Reactant.to_rarray(dpt))))
            dxy = StructuredDomain((X = randn(npt), Y = randn(npt)))
            @test Array(baseimage(@jit(intensitymap(m2, Reactant.to_rarray(dxy))))) ≈ baseimage(intensitymap(m1, dxy))
            test_clean_hlo(repr(@code_hlo intensitymap(m2, Reactant.to_rarray(dxy))))
        end
    end

    @testset "any executor runs with ReactantEx under @jit" begin
        U = 0.2 .* randn(16)
        V = 0.2 .* randn(16)
        gs = spatialgrid(10.0, 10.0, 8, 8)
        ds = StructuredDomain((; U, V))
        for ex in (KernelAbstractions.CPU(), OhMyThreads.DynamicScheduler())
            gex = spatialgrid(10.0, 10.0, 8, 8; executor = ex)
            dex = StructuredDomain((; U, V); executor = ex)
            @test executor(Reactant.to_rarray(gex)) === ReactantEx()
            @test executor(Reactant.to_rarray(dex)) === ReactantEx()
            @test Array(baseimage(@jit(intensitymap(m2, gex)))) ≈ baseimage(intensitymap(m1, gs))
            @test Array(baseimage(@jit(visibilitymap(m2, dex)))) ≈ baseimage(visibilitymap(m1, ds))
        end
    end
end

# Index ranges along `dim` held by each device, deduplicated and sorted.
function stored_partitions(a, dim)
    slices = a.sharding.device_to_array_slices
    return sort!(unique(map(s -> s[dim], slices)); by = first)
end
# Partitions of `n` elements split over `k` devices, with the last partition padded when needed.
function split_partitions(n, k)
    b = cld(n, k)
    return [((i - 1) * b + 1):(i * b) for i in 1:k]
end
# Kind and result shape of each collective in an XLA program; an asynchronous one counts once, at its `-start`.
collectives(xla) = [
    c[:kind] => c[:shape] for c in eachmatch(
        r"= (?<shape>\([^)]*\)|[^ ]+) (?<kind>all-gather|all-reduce|all-to-all|collective-permute|reduce-scatter)(?:-start)?\(", xla
    )
]

@testset "Sharding" begin
    @testset "ShardLayout construction" begin
        l = ShardLayout(:mesh; Ti = :t, Fr = :f)
        @test l.mesh === :mesh
        @test l.axes == (Ti = :t, Fr = :f)
        @test ShardLayout(:mesh; X = (:a, :b)).axes == (X = (:a, :b),)
        @test_throws "requires at least one dimension" ShardLayout(:mesh)
        @test_throws "the value for dimension `X` must be a `Symbol` or a tuple of `Symbol`s" ShardLayout(:mesh; X = "a")
        @test_throws "the value for dimension `Fr` must be" ShardLayout(:mesh; Fr = (:a, 1))
        @test_throws "the value for dimension `Fr` must be" ShardLayout(:mesh; Fr = ())
    end

    @testset "ReactantEx" begin
        @test Base.issingletontype(typeof(ReactantEx()))
        dvis = StructuredDomain((; U = randn(4), V = randn(4)))
        @test executor(dvis) isa Serial
        @test executor(Reactant.to_rarray(dvis)) === ReactantEx()
        @test executor(@jit(identity(spatialgrid(10.0, 10.0, 8, 8)))) === ReactantEx()
    end

    @info "Reactant runtime: $(Reactant.XLA.REACTANT_XLA_RUNTIME)"
    @test Reactant.XLA.REACTANT_XLA_RUNTIME == "IFRT"

    ndev = length(Reactant.devices())
    img0 = IntensityMap(rand(2ndev, 4), spatialgrid(10.0, 10.0, 2ndev, 4))
    mesh1 = Reactant.Sharding.Mesh(reshape(Reactant.devices()[1:1], 1), (:d,))
    @test_throws "single-device meshes are not supported by Reactant" todevice(img0, ShardLayout(mesh1; X = :d))
    @test_throws "single-device meshes are not supported by Reactant" todevice(img0, Reactant.Sharding.DimsSharding(mesh1, (1,), (:d,)))
    @test_throws "must be a `Reactant.Sharding.Mesh`" todevice(img0, ShardLayout(:notamesh; X = :d))

    nos = todevice(img0, Reactant.Sharding.NoSharding())
    @test baseimage(nos) isa Reactant.ConcreteRArray
    @test Array(baseimage(nos)) == baseimage(img0)
    dnos = todevice(StructuredDomain((; U = randn(4), V = randn(4))), Reactant.Sharding.NoSharding())
    @test ComradeBase.coords(dnos).U isa Reactant.ConcreteRArray
    @test keys(dnos) == (:Rec, :PT, :PF) && size(dnos) == (4, 1, 1)
    @test ComradeBase.placement(executor(dnos)) === Reactant.Sharding.NoSharding()

    if ndev == 1
        @warn "Multi-device sharding tests skipped: start Julia with XLA_FLAGS=--xla_force_host_platform_device_count=4"
    else
        mesh = Reactant.Sharding.Mesh(reshape(Reactant.devices(), ndev), (:d,))
        mesh2 = Reactant.Sharding.Mesh(reshape(Reactant.devices(), ndev, 1), (:a, :b))

        @testset "Collective searches find each kind" begin
            for (ms, ax) in ((mesh, :d), (Reactant.Sharding.Mesh(reshape(Reactant.devices(), 2, 2), (:t, :f)), :t))
                x = Reactant.to_rarray(randn(2ndev, 2ndev); sharding = Reactant.Sharding.DimsSharding(ms, (1,), (ax,)))
                for (kind, f) in (("all-reduce", a -> sum(abs2, a)), ("all-gather", a -> cumsum(a; dims = 1)), ("collective-permute", a -> reverse(a; dims = 1)), ("all-to-all", a -> a .+ transpose(a)))
                    @test kind in first.(collectives(repr(@code_xla f(x))))
                end
            end
        end

        @testset "Validation" begin
            @test_throws "dimension `Fr` does not split the IntensityMap; dimensions that do are (:X, :Y)" todevice(img0, ShardLayout(mesh; Fr = :d))
            @test_throws "mesh axis `q` (for dimension `X`) is not in the mesh; available mesh axes are (:d,)" todevice(img0, ShardLayout(mesh; X = :q))
            @test_throws "mesh axis `c` (for dimension `X`) is not in the mesh" todevice(img0, ShardLayout(mesh2; X = (:a, :c)))
        end

        @testset "Partition evidence" begin
            x = rand(2ndev, 3)
            split = Reactant.to_rarray(x; sharding = Reactant.Sharding.DimsSharding(mesh, (1,), (:d,)))
            replicated = Reactant.to_rarray(x; sharding = Reactant.Sharding.Replicated(mesh))
            @test stored_partitions(split, 1) == split_partitions(2ndev, ndev)
            @test stored_partitions(replicated, 1) == [1:(2ndev)]
            @test Reactant.Sharding.is_sharded(replicated)
        end

        @testset "IntensityMap along X" begin
            nx = 2ndev
            img = IntensityMap(rand(nx, 6), spatialgrid(10.0, 10.0, nx, 6))
            simg = todevice(img, ShardLayout(mesh; X = :d))
            sg = axisdims(simg)
            @test dims(sg) === dims(axisdims(img))
            @test executor(sg) === ReactantEx(ShardLayout(mesh; X = :d))
            img2 = IntensityMap(rand(nx, 6), axisdims(img))
            simg2 = todevice(img2, sg)
            @test axisdims(simg2) === sg
            @test stored_partitions(baseimage(simg2), 1) == split_partitions(nx, ndev)
            back = tohost(simg2, axisdims(img))
            @test axisdims(back) === axisdims(img)
            @test baseimage(back) == baseimage(img2)
            @test_throws "the domain is not placed" todevice(img2, axisdims(img))
            @test_throws "the map's dims must equal the grid's dims" todevice(IntensityMap(rand(nx, 6), spatialgrid(5.0, 5.0, nx, 6)), sg)
            f(a) = baseimage(a) .* 2 .+ sum(baseimage(a))
            @test Array(@jit(f(simg))) ≈ f(img)
            @test stored_partitions(baseimage(simg), 1) == split_partitions(nx, ndev)
            @test stored_partitions(baseimage(simg), 2) == [1:6]
            simg2 = @jit((a -> a .* 2)(simg))
            @test simg2 isa IntensityMap
            @test Array(baseimage(simg2)) ≈ 2 .* baseimage(img)
        end

        @testset "Non-divisible dimension is padded" begin
            nx = ndev + 1
            img = IntensityMap(rand(nx, 4), spatialgrid(10.0, 10.0, nx, 4))
            simg = todevice(img, ShardLayout(mesh; X = :d))
            @test stored_partitions(baseimage(simg), 1) == split_partitions(nx, ndev)
            @test last(last(stored_partitions(baseimage(simg), 1))) > nx
            f(a) = baseimage(a) .* 2 .+ sum(baseimage(a))
            @test Array(@jit(f(simg))) ≈ f(img)
        end

        @testset "IntensityMap along Fr" begin
            nf = 2ndev
            x = X(range(-10.0, 10.0; length = 6))
            y = Y(range(-10.0, 10.0; length = 6))
            g = RectiGrid((x, y, Ti([0.0, 0.5, 0.8]), Fr(range(86.0e9, 345.0e9; length = nf))))
            img = IntensityMap(rand(6, 6, 3, nf), g)
            f(a) = sum(baseimage(a); dims = (1, 2))
            for layout in (ShardLayout(mesh; Fr = :d), ShardLayout(mesh2; Fr = :a, Ti = :b), ShardLayout(mesh2; Fr = (:a, :b)))
                simg = todevice(img, layout)
                @test Array(@jit(f(simg))) ≈ f(img)
                @test stored_partitions(baseimage(simg), 4) == split_partitions(nf, ndev)
                @test stored_partitions(baseimage(simg), 3) == [1:3]
            end
        end

        @testset "Polarized IntensityMap along X" begin
            nx = 2ndev
            img = IntensityMap(FieldDimArray{StokesParams}(rand(nx, 4, 4)), spatialgrid(10.0, 10.0, nx, 4))
            simg = todevice(img, ShardLayout(mesh; X = :d))
            f(a) = sum(abs2, baseimage(stokes(a, :Q))) + sum(baseimage(stokes(a, :V)))
            @test Float64(@jit(f(simg))) ≈ f(img)
            @test stored_partitions(parent(baseimage(simg)), 1) == split_partitions(nx, ndev)
            @test stored_partitions(parent(baseimage(simg)), 3) == [1:4]
            back = tohost(simg, axisdims(img))
            @test axisdims(back) === axisdims(img)
            @test baseimage(stokes(back, :Q)) == baseimage(stokes(img, :Q))
        end

        @testset "Raw sharding of a (Rec,) StructuredDomain" begin
            nvis = 16ndev
            U = 0.2 .* randn(nvis)
            V = 0.2 .* randn(nvis)
            dvis = StructuredDomain((; U, V))
            m = BlobTest(4.0)
            mr = Reactant.to_rarray(m)
            sh = Reactant.Sharding.DimsSharding(mesh, (1,), (:d,))
            sdvis = todevice(dvis, sh)
            @test ComradeBase.placement(executor(sdvis)) === sh
            @test size(sdvis) == (nvis, 1, 1)
            vis = @jit(visibilitymap(mr, sdvis))
            @test baseimage(tohost(IntensityMap(Array(baseimage(vis)), sdvis), dvis)) ≈ baseimage(visibilitymap(m, dvis))
            @test stored_partitions(ComradeBase.coords(sdvis).U, 1) == split_partitions(nvis, ndev)
            @test stored_partitions(baseimage(vis), 1) == split_partitions(nvis, ndev)
            test_clean_hlo(repr(@code_hlo visibilitymap(mr, sdvis)))
            mp = PolTest(1.5)
            mpr = @jit PolTest(ConcreteRNumber(mp.size))
            vp = @jit(visibilitymap(mpr, sdvis))
            @test reshape(Array(parent(baseimage(vp))), nvis, 4) ≈ parent(baseimage(visibilitymap(mp, dvis)))
            @test stored_partitions(parent(baseimage(vp)), 1) == split_partitions(nvis, ndev)
            @test stored_partitions(parent(baseimage(vp)), 4) == [1:4]
            test_clean_hlo(repr(@code_hlo visibilitymap(mpr, sdvis)))
        end

        npt = 10
        nf = 2ndev
        frs = Fr(range(200.0e9, 300.0e9; length = nf))
        dvf = StructuredDomain((Rec(npt), frs); U = 0.1 .* randn(npt, nf), V = 0.1 .* randn(npt, nf), Ti = sort(rand(npt)))
        cuts(d, P) = parent(DD.lookup(DD.dims(dims(d), P)))

        @testset "StructuredDomain along Fr" begin
            sd = todevice(dvf, ShardLayout(mesh; Fr = :d))
            @test keys(sd) == (:Rec, :Fr, :PT, :PF)
            @test size(sd) == (npt, 2, 1, ndev)
            @test dims(sd, Rec) == dims(dvf, Rec)
            @test cuts(sd, PT) == [1:npt]
            @test cuts(sd, PF) == split_partitions(nf, ndev)
            @test executor(sd) === ReactantEx(ShardLayout(mesh; PF = :d))
            cs = ComradeBase.coords(sd)
            @test ComradeBase.coordspans(sd) == (U = (:Rec, :Fr, :PT, :PF), V = (:Rec, :Fr, :PT, :PF), Ti = (:Rec, :PT), Fr = (:Fr, :PF), valid = (:Rec, :Fr, :PT, :PF))
            @test vec(Array(cs.Fr)) == parent(DD.lookup(frs))
            @test stored_partitions(cs.U, 4) == split_partitions(ndev, ndev)
            @test stored_partitions(cs.U, 1) == [1:npt]
            @test stored_partitions(cs.Ti, 1) == [1:npt]
            sdata = todevice(IntensityMap(randn(npt, nf), dvf), @jit(identity(sd)))
            @test stored_partitions(baseimage(sdata), 4) == split_partitions(ndev, ndev)
            m = BlobTest(4.0)
            vis = @jit(visibilitymap(m, sd))
            @test baseimage(tohost(vis, dvf)) ≈ baseimage(visibilitymap(m, dvf))
            @test stored_partitions(baseimage(vis), 4) == split_partitions(ndev, ndev)
            @test_throws "dimension `Rec` does not split the StructuredDomain; dimensions that do are (:Ti, :Fr)" todevice(dvf, ShardLayout(mesh; Rec = :d))
            @test_throws "an array with dims (:PT, :PF) would be split over the mesh axes (PT = :d, PF = :d), which use a mesh axis twice" todevice(dvf, ShardLayout(mesh; Ti = :d, Fr = :d))
            @test_throws "an array with dims (:X, :Y) would be split over the mesh axes (X = :d, Y = :d), which use a mesh axis twice" todevice(spatialgrid(10.0, 10.0, 8, 8), ShardLayout(mesh; X = :d, Y = :d))
        end

        @testset "StructuredDomain along Ti keeps time stamps together" begin
            ts = repeat(collect(1.0:(2ndev)); inner = 3)
            ts[4:6] .= 1.0
            np = length(ts)
            dts = StructuredDomain((; U = 0.2 .* randn(np), V = 0.2 .* randn(np), Ti = ts))
            layout = ShardLayout(mesh; Ti = :d)
            sd = todevice(dts, layout)
            r = cuts(sd, PT)
            @test keys(sd) == (:Rec, :PT, :PF)
            @test executor(sd) === ReactantEx(ShardLayout(mesh; PT = :d))
            @test reduce(vcat, collect.(r)) == 1:np
            @test all(t -> count(p -> t in ts[p], r) == 1, unique(ts))
            @test first(size(sd)) == maximum(length, r)
            valid = Array(ComradeBase.coords(sd).valid)
            @test [valid[i, p, 1] for i in axes(valid, 1), p in eachindex(r)] == [i <= length(r[p]) for i in axes(valid, 1), p in eachindex(r)]
            @test stored_partitions(ComradeBase.coords(sd).U, 2) == split_partitions(ndev, ndev)
            m = BlobTest(4.0)
            vis = visibilitymap(m, dts)
            svis = todevice(vis, layout)
            @test Array(baseimage(svis)) == ComradeBase.partitionvalues(vis, ComradeBase.partitiondomain(dts, (Ti = ndev, Fr = 1), (Ti = ComradeBase.BalancedPartition(), Fr = ComradeBase.BalancedPartition())), 0.0im)
            @test baseimage(tohost(svis, dts)) == baseimage(vis)
            @test baseimage(tohost(@jit(visibilitymap(m, sd)), dts)) ≈ baseimage(vis)
            dual = todevice(DualDomain(spatialgrid(10.0, 10.0, 4, 4), dts), layout)
            @test cuts(ComradeBase.visdomain(dual), PT) == r
            @test dims(todevice(sd, layout)) == dims(sd)
            @test dims(todevice(dts, layout; partition = (; Ti = ComradeBase.BalancedPartition()))) == dims(sd)
            @test_throws "`partition` takes a scheme for `Ti` and for `Fr`, got (:X,)" todevice(dts, layout; partition = (; X = ComradeBase.BalancedPartition()))
            again = ShardLayout(Reactant.Sharding.Mesh(reshape(Reactant.devices(), ndev), (:d,)); Ti = (:d,))
            @test dims(todevice(sd, again)) == dims(sd)
            @test Array(baseimage(todevice(svis, again))) == Array(baseimage(svis))
            @test_throws "already placed on a different mesh or with a different `Ti`/`Fr` split" todevice(sd, ShardLayout(mesh2; Ti = :a))
            @test_throws "already placed on a different mesh or with a different `Ti`/`Fr` split" todevice(todevice(dvf, ShardLayout(mesh; Fr = :d)), ShardLayout(mesh; Ti = :d))
            @test_throws "`BalancedPartition` needs the values it cuts in increasing or decreasing order" todevice(StructuredDomain((; U = randn(np), V = randn(np), Ti = circshift(ts, 1))), layout)
            ondevice = IntensityMap(Reactant.to_rarray(randn(np)), dts)
            @test_throws "the map's values are on a device but its domain is on the host" todevice(ondevice, layout)
            nots = StructuredDomain((; U = randn(4ndev + 1), V = randn(4ndev + 1)))
            lens = length.(cuts(todevice(nots, layout), PT))
            @test sum(lens) == 4ndev + 1 && maximum(lens) - minimum(lens) <= 1
        end

        @testset "IntensityMap over a StructuredDomain" begin
            vis = visibilitymap(BlobTest(4.0), dvf)
            svis = todevice(vis, ShardLayout(mesh; Fr = :d))
            @test stored_partitions(baseimage(svis), 4) == split_partitions(ndev, ndev)
            @test stored_partitions(ComradeBase.coords(axisdims(svis)).V, 4) == split_partitions(ndev, ndev)
            @test baseimage(tohost(svis, dvf)) == baseimage(vis)

            c = IntensityMap(FieldDimArray{SMatrix{2, 2}}(rand(ComplexF64, npt, nf, 2, 2)), dvf)
            sc = todevice(c, ShardLayout(mesh; Fr = :d))
            @test sc isa CoherencyMap
            @test stored_partitions(parent(baseimage(sc)), 4) == split_partitions(ndev, ndev)
            @test stored_partitions(parent(baseimage(sc)), 5) == [1:2]
            @test stored_partitions(parent(baseimage(sc)), 6) == [1:2]
            f(c) = sum(abs2, baseimage(coherency(c, 1, 2)))
            @test Float64(@jit(f(sc))) ≈ f(c)
            @test baseimage(coherency(tohost(sc, dvf), 1, 2)) == baseimage(coherency(c, 1, 2))
        end

        if ndev == 4
            @testset "Image stack on a 2×2 (Ti, Fr) mesh" begin
                mesh22 = Reactant.Sharding.Mesh(reshape(Reactant.devices(), 2, 2), (:t, :f))
                g = RectiGrid((X(range(-10.0, 10.0; length = 6)), Y(range(-10.0, 10.0; length = 6)), Ti([0.0, 0.5, 0.8, 1.2]), Fr([86.0e9, 230.0e9])))
                img = IntensityMap(rand(6, 6, 4, 2), g)
                simg = todevice(img, ShardLayout(mesh22; Ti = :t, Fr = :f))
                @test dims(axisdims(simg)) === dims(g)
                @test executor(axisdims(simg)) === ReactantEx(ShardLayout(mesh22; Ti = :t, Fr = :f))
                @test stored_partitions(baseimage(simg), 3) == split_partitions(4, 2)
                @test stored_partitions(baseimage(simg), 4) == split_partitions(2, 2)
                @test stored_partitions(baseimage(simg), 1) == [1:6]
                f(a) = sum(baseimage(a); dims = (1, 2))
                @test Array(@jit(f(simg))) ≈ f(img)
            end

            @testset "Round trips with uneven partitions" begin
                mesh22 = Reactant.Sharding.Mesh(reshape(Reactant.devices(), 2, 2), (:t, :f))
                t = sort(repeat(collect(1.0:7.0); inner = 3))
                n = length(t)
                fr = Fr(range(200.0e9, 300.0e9; length = 7))
                d = StructuredDomain((Rec(n), fr); U = randn(n, 7), V = randn(n, 7), Ti = t)
                x = IntensityMap(randn(ComplexF64, n, 7), d)
                for layout in (ShardLayout(mesh; Ti = :d), ShardLayout(mesh; Fr = :d), ShardLayout(mesh22; Ti = :t, Fr = :f))
                    sx = todevice(x, layout)
                    @test baseimage(tohost(sx, d)) == baseimage(x)
                    sd = axisdims(sx)
                    @test baseimage(tohost(todevice(x, sd), d)) == baseimage(x)
                    @test count(Array(ComradeBase.coords(sd).valid)) == n * 7
                    m = BlobTest(4.0)
                    @test baseimage(tohost(@jit(visibilitymap(m, sd)), d)) ≈ baseimage(visibilitymap(m, d))
                end
                sd = todevice(d, ShardLayout(mesh22; Ti = :t, Fr = :f))
                @test size(sd) == (12, 4, 2, 2)
                @test cuts(sd, PF) == [1:3, 4:7]
                @test_throws "the map was placed from a domain of size ($n, 7), not ($(n + 1), 7)" tohost(todevice(x, sd), StructuredDomain((Rec(n + 1), fr); U = randn(n + 1, 7), V = randn(n + 1, 7)))
            end
        end

        @testset "Partitioned values read in host order" begin
            t = sort(repeat(collect(1.0:7.0); inner = 3))
            n = length(t)
            d = StructuredDomain((Rec(n), Fr(range(200.0e9, 300.0e9; length = 7))); U = randn(n, 7), V = randn(n, 7), Ti = t)
            c = rand(ComplexF64, n, 7, 2, 2)
            x, m = c[:, :, 1, 1], FieldDimArray{SMatrix{2, 2}}(c)
            @test ComradeBase.hostview(x, dims(d)) === x
            @test ComradeBase.hostorder(x) === x
            for layout in (ShardLayout(mesh; Ti = :d), ShardLayout(mesh; Fr = :d), Reactant.Sharding.NoSharding())
                sd = todevice(d, layout)
                view(v) = ComradeBase.hostview(v, dims(sd))
                for v in (x, m)
                    sv = baseimage(todevice(IntensityMap(v, d), sd))
                    h = view(ComradeBase.hostarray(sv))
                    @test size(h) == size(v) && eltype(h) == eltype(v)
                    @test h == v
                    @test h[2, 3] == v[2, 3]
                    @test h[CartesianIndex(2, 3)] == v[2, 3]
                    @test h[3:5, :] == v[3:5, :]
                    @test h[[CartesianIndex(2, 3), CartesianIndex(n, 7)]] == [v[2, 3], v[n, 7]]
                    r = @jit (v -> view(2 .* v))(sv)
                    @test size(parent(r)) == size(sv)
                    @test ComradeBase.hostorder(r) == 2 .* v
                    @test r .- v == v
                    @test ComradeBase.PartitionedArray(ComradeBase.hostarray(parent(r)), r.index) == 2 .* v
                end
                sx = baseimage(todevice(IntensityMap(x, d), sd))
                @test Array(@jit((v -> abs2.(view(v)))(sx))) ≈ abs2.(x)
                @test Array(@jit((v -> view(v)[2:4, 3])(sx))) == x[2:4, 3]
                @test_throws DimensionMismatch view(x)
            end
        end

        @testset "Collections and dual domains" begin
            dvf2 = StructuredDomain((Rec(npt + 3), frs); U = randn(npt + 3, nf), V = randn(npt + 3, nf))
            layout = ShardLayout(mesh; Fr = :d)
            st = todevice((dvf, dvf2), layout)
            @test st isa Tuple{<:StructuredDomain, <:StructuredDomain}
            @test stored_partitions(ComradeBase.coords(st[2]).U, 4) == split_partitions(ndev, ndev)
            snt = todevice((; a = dvf, b = dvf2), layout)
            @test keys(snt) == (:a, :b)
            @test stored_partitions(ComradeBase.coords(snt.a).U, 4) == split_partitions(ndev, ndev)

            gim = RectiGrid((X(range(-10.0, 10.0; length = 6)), Y(range(-10.0, 10.0; length = 6)), Ti([0.0, 0.5, 0.8, 1.2]), frs))
            dd = DualDomain(gim, dvf)
            sdd = todevice(dd, ShardLayout(mesh; Fr = :d))
            @test sdd isa DualDomain
            @test dims(imgdomain(sdd)) === dims(gim)
            @test executor(imgdomain(sdd)) === ReactantEx(ShardLayout(mesh; Fr = :d))
            @test executor(visdomain(sdd)) === ReactantEx(ShardLayout(mesh; PF = :d))
            @test cuts(visdomain(sdd), PF) == split_partitions(nf, ndev)
            @test stored_partitions(ComradeBase.coords(visdomain(sdd)).U, 4) == split_partitions(ndev, ndev)
            sdata = todevice(IntensityMap(randn(npt, nf), dvf), visdomain(sdd))
            @test stored_partitions(baseimage(sdata), 4) == split_partitions(ndev, ndev)
            @test stored_partitions(baseimage(sdata), 1) == [1:npt]
            @test_throws "dimension `Pol` does not split the DualDomain" todevice(dd, ShardLayout(mesh; Pol = :d))
            sx = visdomain(todevice(dd, ShardLayout(mesh; X = :d)))
            @test size(sx) == (npt, nf, 1, 1)
            @test executor(sx) === ReactantEx(ShardLayout(mesh; X = :d))
            data = IntensityMap(randn(npt, nf), dvf)
            @test baseimage(tohost(todevice(data, sx), dvf)) == baseimage(data)
        end

        @testset "Dual domain partitioned along Ti" begin
            nt = 2ndev
            ti = frames(Ti, collect(0.0:(nt - 1)), collect(0.0:(nt - 1)) .+ 0.9)
            occupancy = [k == 1 ? 3 : 1 for k in 1:nt]
            t = reduce(vcat, [fill(k - 0.5, occupancy[k]) for k in 1:nt])
            n = length(t)
            vis = StructuredDomain((; U = 0.2 .* randn(n), V = 0.2 .* randn(n), Ti = t))
            g = spatialgrid(10.0, 10.0, 6, 6) ⊗ ti
            sdd = todevice(DualDomain(g, vis), ShardLayout(mesh; Ti = :d))
            sv = visdomain(sdd)
            Mb = 4
            @test size(sv) == (Mb, ndev, 1)
            @test cuts(sv, PT) == [[1:4]; [(2p + 1):(2p + 2) for p in 2:ndev]]
            valid = Array(ComradeBase.coords(sv).valid)
            @test valid[:, :, 1] == [i <= (p == 1 ? 4 : 2) for i in 1:Mb, p in 1:ndev]
            @test stored_partitions(ComradeBase.coords(sv).U, 2) == split_partitions(ndev, ndev)
            Tis = Array(ComradeBase.coords(sv).Ti)
            @test all(p -> all(==(2(p - 1) + 0.45), Tis[3:Mb, p]), 2:ndev)

            data = IntensityMap(randn(ComplexF64, n), vis)
            sdata = todevice(data, sv)
            @test axisdims(sdata) === sv
            @test stored_partitions(baseimage(sdata), 2) == split_partitions(ndev, ndev)
            back = tohost(sdata, vis)
            @test axisdims(back) === vis
            @test baseimage(back) == baseimage(data)
            pdata = IntensityMap(FieldDimArray{StokesParams}(randn(n, 4)), vis)
            pback = tohost(todevice(pdata, sv; pad = zero(eltype(pdata))), vis)
            @test baseimage(stokes(pback, :U)) == baseimage(stokes(pdata, :U))
            w = todevice(IntensityMap(ones(n), vis), sv; pad = 0.0)
            wd = todevice(DD.DimArray(ones(n), dims(vis)), sv; pad = 0.0)
            @test Array(baseimage(wd)) == valid
            @test Array(baseimage(w)) == valid

            m = BlobTest(4.0)
            svis = @jit(visibilitymap(m, sv))
            @test stored_partitions(baseimage(svis), 2) == split_partitions(ndev, ndev)
            @test baseimage(tohost(svis, vis)) ≈ baseimage(visibilitymap(m, vis))
            @test collectives(repr(@code_xla visibilitymap(m, sv))) == []

            @test_throws "the domain is not placed" todevice(data, vis)
            @test_throws "the domain is not placed" todevice(data, Reactant.to_rarray(vis))
            sdr = visdomain(todevice(DualDomain(g, Reactant.to_rarray(vis)), ShardLayout(mesh; Ti = :d)))
            @test dims(sdr) == dims(sv)
            @test Array(ComradeBase.coords(sdr).U) == Array(ComradeBase.coords(sv).U)
            @test dims(visdomain(todevice(DualDomain(g, sv), ShardLayout(mesh; Ti = :d)))) == dims(sv)
            ndev >= 3 && @test_throws "the image's `Ti` dim has $nt planes, which do not split evenly over its 3 partitions" todevice(DualDomain(spatialgrid(10.0, 10.0, 6, 6) ⊗ frames(Ti, collect(0.0:(nt - 1)), collect(0.0:(nt - 1)) .+ 0.9), vis), ShardLayout(Reactant.Sharding.Mesh(reshape(Reactant.devices()[1:3], 3), (:d,)); Ti = :d))
            @test_throws "use a mesh axis twice" todevice(IntensityMap(rand(8, 8), spatialgrid(10.0, 10.0, 8, 8)), ShardLayout(mesh; X = :d, Y = :d))
        end

        if ndev == 4
            @testset "Dual domains on a 2×2 mesh" begin
                mesh22 = Reactant.Sharding.Mesh(reshape(Reactant.devices(), 2, 2), (:t, :f))
                ti = frames(Ti, [0.0, 1.0, 2.0, 3.0], [0.9, 1.9, 2.9, 3.9])
                t = [0.1, 0.2, 0.3, 2.1, 2.2, 3.5]
                n = length(t)
                fr = Fr([86.0e9, 230.0e9])
                devpartitions(a) = a.sharding.device_to_array_slices

                vis = StructuredDomain((Rec(n), fr); U = 0.1 .* randn(n), V = 0.1 .* randn(n), Ti = t)
                g = spatialgrid(10.0, 10.0, 6, 6) ⊗ ti ⊗ fr
                layout = ShardLayout(mesh22; Ti = :t, Fr = :f)
                sv = visdomain(todevice(DualDomain(g, vis), layout))
                @test size(sv) == (3, 1, 2, 2)
                @test cuts(sv, PT) == [1:3, 4:6]
                @test cuts(sv, PF) == [1:1, 2:2]
                data = todevice(IntensityMap(randn(n, 2), vis), sv)
                img = todevice(IntensityMap(rand(6, 6, 4, 2), g), layout)
                for (ib, db) in zip(devpartitions(baseimage(img)), devpartitions(baseimage(data)))
                    @test cld(last(ib[3]), 2) == last(db[3])
                    @test ib[4] == db[4]
                end
                m = BlobTest(4.0)
                @test baseimage(tohost(@jit(visibilitymap(m, sv)), vis)) ≈ baseimage(visibilitymap(m, vis))
                @test_throws "use a mesh axis twice" todevice(DualDomain(spatialgrid(10.0, 10.0, 6, 6) ⊗ ti, vis), ShardLayout(mesh22; Ti = :t, Fr = :t))
                dfr = todevice(IntensityMap(randn(n, 2), vis), todevice(vis, ShardLayout(mesh22; Fr = :f)))
                @test stored_partitions(baseimage(dfr), 4) == [1:1, 2:2]
                @test stored_partitions(baseimage(dfr), 1) == [1:n]

                vf = StructuredDomain((; U = randn(n), V = randn(n), Ti = t, Fr = [86.0e9, 86.0e9, 230.0e9, 230.0e9, 230.0e9, 230.0e9]))
                @test_throws "`Ti` and `Fr` both split the visibility domain's records over devices, which is not supported" todevice(DualDomain(g, vf), layout)
            end
        end

        @testset "Masked gather from a Ti-sharded stack" begin
            nt = 2ndev
            G = randn(ComplexF64, 16, 16, nt)
            n = 200
            idx = hcat(rand(1:16, n), rand(1:16, n), rand(1:nt, n))
            Gs = Reactant.to_rarray(G; sharding = Reactant.Sharding.DimsSharding(mesh, (3,), (:d,)))
            idxr = Reactant.to_rarray(idx; sharding = Reactant.Sharding.Replicated(mesh))
            gather(G, idx) = Reactant.Ops.gather_getindex(G, idx)
            @test Array(@jit(gather(Gs, idxr))) ≈ [G[idx[p, 1], idx[p, 2], idx[p, 3]] for p in 1:n]
            kinds = first.(collectives(repr(@code_xla gather(Gs, idxr))))
            @test "all-gather" ∉ kinds
            @test "all-reduce" in kinds

            loss(G, idx) = sum(abs2, gather(G, idx))
            function grad!(dG, G, idx)
                Enzyme.autodiff(Reverse, loss, Active, Duplicated(G, dG), Const(idx))
                return dG
            end
            dGs = Reactant.to_rarray(zero(G); sharding = Reactant.Sharding.DimsSharding(mesh, (3,), (:d,)))
            dG = @jit(grad!(dGs, Gs, idxr))
            host = zero(G)
            for p in 1:n
                host[idx[p, 1], idx[p, 2], idx[p, 3]] += 2G[idx[p, 1], idx[p, 2], idx[p, 3]]
            end
            @test Array(dG) ≈ host
            @test stored_partitions(dG, 3) == split_partitions(nt, ndev)
            @test "all-gather" ∉ first.(collectives(repr(@code_xla grad!(dGs, Gs, idxr))))
        end

        @testset "perpartition reads with partition-local indices" begin
            mesh22 = Reactant.Sharding.Mesh(reshape(Reactant.devices(), 2, 2), (:t, :f))
            A = randn(ComplexF64, 7, 3, 2, 2)
            idx = rand(1:7, 5, 2, 2)
            Ad = Reactant.to_rarray(A; sharding = Reactant.Sharding.DimsSharding(mesh22, (3, 4), (:t, :f)))
            idxd = Reactant.to_rarray(idx; sharding = Reactant.Sharding.DimsSharding(mesh22, (2, 3), (:t, :f)))
            # `dropdims` returns a lazy wrapper, which the result must not keep.
            rows(A, idx) = ComradeBase.perpartition((a, i) -> dropdims(sum(a[i, :]; dims = 2); dims = 2), A, idx)
            out = @jit rows(Ad, idxd)
            @test Array(out) ≈ [sum(A[idx[r, t, f], :, t, f]) for r in 1:5, t in 1:2, f in 1:2]
            @test stored_partitions(out, 2) == split_partitions(2, 2)
            @test collectives(repr(@code_xla rows(Ad, idxd))) == []
        end

        @testset "Raw sharding of an IntensityMap records the sharding in the grid" begin
            sh = Reactant.Sharding.DimsSharding(mesh, (1,), (:d,))
            simg = todevice(img0, sh)
            @test dims(axisdims(simg)) == dims(axisdims(img0))
            @test ComradeBase.placement(executor(axisdims(simg))) === sh
            @test Array(baseimage(simg)) == baseimage(img0)
            @test stored_partitions(baseimage(simg), 1) == split_partitions(2ndev, ndev)
        end
    end
end
