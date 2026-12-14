const Shardable = Union{IntensityMap, AbstractRectiGrid, StructuredDomain, AbstractDualDomain}

function ComradeBase.todevice(x::Shardable, layout::ShardLayout; partition = (;))
    _check_layout(x, layout)
    all(in((:Ti, :Fr)), keys(partition)) || throw(
        ArgumentError("`partition` takes a scheme for `Ti` and for `Fr`, got $(keys(partition))")
    )
    return _place(x, layout, partition)
end

function ComradeBase.todevice(xs::Union{Tuple, NamedTuple}, layout::ShardLayout; partition = (;))
    return map(x -> todevice(x, layout; partition), xs)
end

function ComradeBase.todevice(x, sh::Reactant.Sharding.AbstractSharding)
    _check_sharding_supported(sh)
    return Reactant.to_rarray(x; sharding = sh)
end
function ComradeBase.todevice(img::IntensityMap, sh::Reactant.Sharding.AbstractSharding)
    _check_sharding_supported(sh)
    return ComradeBase._rewrap(img, Reactant.to_rarray(baseimage(img); sharding = sh))
end

function _check_runtime()
    runtime = Reactant.XLA.REACTANT_XLA_RUNTIME
    runtime == "IFRT" && return nothing
    throw(
        ArgumentError(
            "sharding requires Reactant's IFRT runtime, but the active runtime is $runtime " *
                "(see EnzymeAD/Reactant.jl#2989). Set the Reactant preference `xla_runtime = \"IFRT\"`, " *
                "e.g. in LocalPreferences.toml, and restart Julia."
        )
    )
end

function _check_mesh(mesh)
    mesh isa Reactant.Sharding.Mesh ||
        throw(ArgumentError("ShardLayout mesh must be a `Reactant.Sharding.Mesh`, got $(typeof(mesh))"))
    length(mesh) > 1 ||
        throw(ArgumentError("single-device meshes are not supported by Reactant; use a mesh with at least 2 devices or do not shard"))
    return nothing
end

# A sharding without a mesh, such as `NoSharding()`, places on one device on any runtime.
function _check_sharding_supported(sh)
    s = Reactant.Sharding.unwrap_shardinfo(sh)
    hasfield(typeof(s), :mesh) || return nothing
    _check_runtime()
    _check_mesh(s.mesh)
    return nothing
end

# The names a layout key may give for `x`: a grid's dims, and `Ti`, `Fr` for visibilities.
_splitnames(x::IntensityMap) = _splitnames(axisdims(x))
_splitnames(g::AbstractRectiGrid) = keys(g)
_splitnames(::StructuredDomain) = (:Ti, :Fr)
_splitnames(d::AbstractDualDomain) = (_splitnames(imgdomain(d))..., _splitnames(visdomain(d))...)

function _check_layout(x, layout::ShardLayout)
    _check_runtime()
    mesh = layout.mesh
    _check_mesh(mesh)
    names = _splitnames(x)
    for dname in keys(layout.axes)
        dname in names || throw(ArgumentError("ShardLayout dimension `$dname` does not split the $(nameof(typeof(x))); dimensions that do are $(Tuple(unique(names)))"))
        for m in ComradeBase.meshaxes(layout, dname)
            m in mesh || throw(ArgumentError("ShardLayout mesh axis `$m` (for dimension `$dname`) is not in the mesh; available mesh axes are $(mesh.axis_names)"))
        end
    end
    return nothing
end

# The sharding of an array whose dims are named `dnames`; layout dims it lacks are ignored.
function _sharding(dnames, layout::ShardLayout)
    ks = filter(in(dnames), keys(layout.axes))
    isempty(ks) && return Reactant.Sharding.Replicated(layout.mesh)
    allunique(mapreduce(k -> ComradeBase.meshaxes(layout, k), (a, b) -> (a..., b...), ks)) || throw(
        ArgumentError("an array with dims $ks would be split over the mesh axes $(NamedTuple{ks}(map(k -> layout.axes[k], ks))), which use a mesh axis twice; each dim of one array needs its own mesh axes")
    )
    positions = map(k -> findfirst(==(k), dnames), ks)
    return Reactant.Sharding.DimsSharding(layout.mesh, positions, map(k -> layout.axes[k], ks))
end

function _place(img::IntensityMap, layout::ShardLayout, partition)
    d, dlayout = _layoutpoints(axisdims(img), layout, partition)
    vals = Reactant.to_rarray(_layoutvalues(img, d); sharding = _sharding(keys(d), dlayout))
    return IntensityMap(vals, _placepoints(d, dlayout), DD.refdims(img), DD.name(img))
end

function _place(d::Union{AbstractRectiGrid, StructuredDomain}, layout::ShardLayout, partition)
    return _placepoints(_layoutpoints(d, layout, partition)...)
end

_layoutpoints(g::AbstractRectiGrid, layout::ShardLayout, partition) = g, layout
function _layoutpoints(d::StructuredDomain, layout::ShardLayout, partition)
    balanced = (Ti = ComradeBase.BalancedPartition(), Fr = ComradeBase.BalancedPartition())
    return _partition(d, layout, merge(balanced, partition))
end

# The visibility domain to place and its layout: the points laid out in partitions, `PT` and
# `PF` split like `Ti` and `Fr`, cut by the partition schemes `schemes`. A domain already
# laid out with the same split keeps its points.
function _partition(vis::StructuredDomain, layout::ShardLayout, schemes)
    ax = layout.axes
    other = NamedTuple{filter(k -> !(k in (:Ti, :Fr)), keys(ax))}(ax)
    vislayout = ShardLayout(layout.mesh, merge(other, haskey(ax, :Ti) ? (; PT = ax.Ti) : (;), haskey(ax, :Fr) ? (; PF = ax.Fr) : (;)))
    if DD.hasdim(dims(vis), PT)
        checkplaced(vis, layout, vislayout, schemes)
        return _onhost(vis), vislayout
    end
    n = map(k -> ComradeBase.npartitions(layout, k), (Ti = :Ti, Fr = :Fr))
    return ComradeBase.partitiondomain(_onhost(vis), n, schemes), vislayout
end

# Throws unless the partitioned domain `vis` is placed on `layout`'s mesh, with `PT` and `PF`
# split as in `vislayout`, and its partitions are those of `schemes`.
function checkplaced(vis::StructuredDomain, layout::ShardLayout, vislayout::ShardLayout, schemes)
    placed = placedlayout(ComradeBase.executor(vis))
    samemesh = all(f -> getfield(placed.mesh, f) == getfield(layout.mesh, f), fieldnames(typeof(layout.mesh)))
    samesplit = map(k -> ComradeBase.meshaxes(placed, k), (:PT, :PF)) == map(k -> ComradeBase.meshaxes(vislayout, k), (:PT, :PF))
    samemesh && samesplit || throw(
        ArgumentError("the domain is already placed on a different mesh or with a different `Ti`/`Fr` split, $(placed.axes); place the host domain instead")
    )
    foreach((:Ti, :Fr), (:PT, :PF)) do k, P
        ComradeBase.checkcuts(vis, k, P, schemes[k], ComradeBase.npartitions(layout, k))
    end
    return nothing
end

# The values of `img` on the points `d`, rearranged when `d` rearranges the points.
_layoutvalues(img::IntensityMap, ::AbstractRectiGrid) = baseimage(img)
function _layoutvalues(img::IntensityMap, d::StructuredDomain)
    dims(axisdims(img)) == dims(d) && return baseimage(img)
    any(a -> a isa Reactant.AbstractConcreteArray, (baseimage(img), parent(baseimage(img)))) && throw(
        ArgumentError("the map's values are on a device but its domain is on the host; bring the map to the host first, e.g. with `tohost`")
    )
    return ComradeBase.partitionvalues(img, d, zero(eltype(img)))
end

# Maps on a domain span all of its dims, so `_sharding` checks the layout against them.
function _placepoints(g::AbstractRectiGrid, layout::ShardLayout)
    _sharding(keys(g), layout)
    return ComradeBase.rebuild(g; executor = ReactantEx(layout))
end

function _placepoints(d::StructuredDomain, layout::ShardLayout)
    _sharding(keys(d), layout)
    cs = map(ComradeBase.coords(d), ComradeBase.coordspans(d)) do c, span
        Reactant.to_rarray(c; sharding = _sharding(span, layout))
    end
    return ComradeBase.rebuild(d; coords = cs, executor = ReactantEx(layout))
end

# The scheme that cuts the key `k` of a visibility domain paired with the image domain `img`:
# by the image's planes when `layout` splits them over devices, otherwise balanced.
function imagescheme(img, layout, k)
    k in keys(img) && ComradeBase.npartitions(layout, k) > 1 || return ComradeBase.BalancedPartition()
    return ComradeBase.PlanePartition(DD.dims(dims(img), k))
end

function _place(d::AbstractDualDomain, layout::ShardLayout, partition)
    img = imgdomain(d)
    schemes = merge((Ti = imagescheme(img, layout, :Ti), Fr = imagescheme(img, layout, :Fr)), partition)
    vis, vislayout = _partition(visdomain(d), layout, schemes)
    withimg = @set d.imgdomain = _place(img, layout, partition)
    placed = @set withimg.visdomain = _placepoints(vis, vislayout)
    return ComradeBase._placederived(placed, vis, layout)
end

# Partitioning reads and rearranges the coordinates on the host.
function _onhost(d::StructuredDomain)
    cs = map(c -> c isa Reactant.AbstractConcreteArray ? Array(c) : c, ComradeBase.coords(d))
    return ComradeBase.rebuild(d; coords = cs)
end

placedlayout(ex::ReactantEx{<:ShardLayout}) = ex.layout
placedlayout(ex) = throw(ArgumentError("the domain is not sharded; place it with `todevice(domain, layout)` first"))

function ComradeBase.todevice(x::DD.AbstractDimArray, d::StructuredDomain; pad = zero(eltype(x)))
    _check_runtime()
    layout = placedlayout(ComradeBase.executor(d))
    vals = Reactant.to_rarray(ComradeBase.partitionvalues(x, d, pad); sharding = _sharding(keys(d), layout))
    return IntensityMap(vals, d, DD.refdims(x), DD.name(x))
end

ComradeBase.placedindex(dims, ::Reactant.Sharding.AbstractSharding) = LinearIndices(map(length, dims))

function ComradeBase.todevice(x::ComradeBase.RectiMap, g::AbstractRectiGrid)
    _check_runtime()
    layout = placedlayout(ComradeBase.executor(g))
    dims(axisdims(x)) == dims(g) || throw(
        DimensionMismatch("the map's dims must equal the grid's dims; got $(dims(axisdims(x))) and $(dims(g))")
    )
    vals = Reactant.to_rarray(baseimage(x); sharding = _sharding(keys(g), layout))
    return IntensityMap(vals, g, DD.refdims(x), DD.name(x))
end
