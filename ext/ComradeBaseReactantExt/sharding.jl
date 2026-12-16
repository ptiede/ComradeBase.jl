const Shardable = Union{IntensityMap, AbstractRectiGrid, StructuredDomain, AbstractDualDomain}
const AnySharding = Reactant.Sharding.AbstractSharding

function ComradeBase.todevice(x::Shardable, layout::ShardLayout; partition = (;))
    _check_layout(x, layout)
    _check_partition(partition)
    return _place(x, layout, partition)
end

function ComradeBase.todevice(x::Shardable, sh::AnySharding; partition = (;))
    _check_sharding_supported(sh)
    _check_partition(partition)
    return _place(x, sh, partition)
end

_check_partition(partition) = all(in((:Ti, :Fr)), keys(partition)) || throw(
    ArgumentError("`partition` takes a scheme for `Ti` and for `Fr`, got $(keys(partition))")
)

function ComradeBase.todevice(xs::Union{Tuple, NamedTuple}, layout::ShardLayout; partition = (;))
    return map(x -> todevice(x, layout; partition), xs)
end

function ComradeBase.todevice(x, sh::AnySharding)
    _check_sharding_supported(sh)
    return Reactant.to_rarray(x; sharding = sh)
end

ComradeBase.placement(ex::ReactantEx{<:Union{ShardLayout, AnySharding}}) = ex.placement
ComradeBase.placement(ex) = throw(ArgumentError("the domain is not placed; place it with `todevice(domain, layout)` first"))

ComradeBase.replicated(layout::ShardLayout) = Reactant.Sharding.Replicated(layout.mesh)
ComradeBase.replicated(sh::AnySharding) = sh

const ConcreteArray = Reactant.AbstractConcreteArray
ComradeBase.readable(a::ConcreteArray) = Array(a)
ComradeBase.readable(a::FieldDimArray{<:Any, <:Any, <:ConcreteArray}) = ComradeBase.hostarray(a)

function ComradeBase.perpartition(f, arrays::AnyTracedRArray...)
    # The partition dims lead in storage order; in the other order XLA copies the arrays.
    lead = map(arrays) do x
        n = ndims(x)
        Reactant.Ops.transpose(Reactant.materialize_traced_array(x), [n, n - 1, (1:(n - 2))...])
    end
    # `Ops.batch` takes the parent of a lazy wrapper such as the result of `dropdims`.
    dense(xs...) = Reactant.materialize_traced_array(f(xs...))
    out = only(Reactant.Ops.batch(dense, TracedRArray[lead...], collect(Int64, size(lead[1])[1:2])))
    return Reactant.Ops.transpose(out, [(3:ndims(out))..., 2, 1])
end

ComradeBase.npartitions(::AnySharding, ::Symbol) = 1
ComradeBase.meshaxes(::AnySharding, ::Symbol) = ()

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

# Layout dims that `dnames` lacks are ignored.
function ComradeBase.arraysharding(dnames, layout::ShardLayout)
    ks = filter(in(dnames), keys(layout.axes))
    isempty(ks) && return Reactant.Sharding.Replicated(layout.mesh)
    allunique(mapreduce(k -> ComradeBase.meshaxes(layout, k), (a, b) -> (a..., b...), ks)) || throw(
        ArgumentError("an array with dims $ks would be split over the mesh axes $(NamedTuple{ks}(map(k -> layout.axes[k], ks))), which use a mesh axis twice; each dim of one array needs its own mesh axes")
    )
    positions = map(k -> findfirst(==(k), dnames), ks)
    return Reactant.Sharding.DimsSharding(layout.mesh, positions, map(k -> layout.axes[k], ks))
end
ComradeBase.arraysharding(dnames, sh::AnySharding) = sh

function _place(img::IntensityMap, p, partition)
    d, dp = _layoutpoints(axisdims(img), p, partition)
    vals = Reactant.to_rarray(_layoutvalues(img, d); sharding = ComradeBase.arraysharding(keys(d), dp))
    return IntensityMap(vals, _placepoints(d, dp), DD.refdims(img), DD.name(img))
end

function _place(d::Union{AbstractRectiGrid, StructuredDomain}, p, partition)
    return _placepoints(_layoutpoints(d, p, partition)...)
end

_layoutpoints(g::AbstractRectiGrid, p, partition) = g, p
function _layoutpoints(d::StructuredDomain, p, partition)
    balanced = (Ti = ComradeBase.BalancedPartition(), Fr = ComradeBase.BalancedPartition())
    return _partition(d, p, merge(balanced, partition))
end

# The placement of a partitioned visibility domain: `PT` and `PF` split like `Ti` and `Fr`.
function visplacement(layout::ShardLayout)
    ax = layout.axes
    other = NamedTuple{filter(k -> !(k in (:Ti, :Fr)), keys(ax))}(ax)
    return ShardLayout(layout.mesh, merge(other, haskey(ax, :Ti) ? (; PT = ax.Ti) : (;), haskey(ax, :Fr) ? (; PF = ax.Fr) : (;)))
end
visplacement(sh::AnySharding) = sh

# The visibility domain to place and its placement: the points laid out in partitions, cut by
# the partition schemes `schemes`. A domain already laid out with the same split keeps its
# points.
function _partition(vis::StructuredDomain, p, schemes)
    visp = visplacement(p)
    if DD.hasdim(dims(vis), PT)
        checkplaced(vis, p, visp, schemes)
        return _onhost(vis), visp
    end
    n = map(k -> ComradeBase.npartitions(p, k), (Ti = :Ti, Fr = :Fr))
    return ComradeBase.partitiondomain(_onhost(vis), n, schemes), visp
end

# Throws unless the partitioned domain `vis` is placed like `visp`, and its partitions are
# those of `schemes`.
function checkplaced(vis::StructuredDomain, p, visp, schemes)
    placed = ComradeBase.placement(ComradeBase.executor(vis))
    sameplacement(placed, visp) || throw(
        ArgumentError("the domain is already placed on a different mesh or with a different `Ti`/`Fr` split, $(placed); place the host domain instead")
    )
    foreach((:Ti, :Fr), (:PT, :PF)) do k, P
        ComradeBase.checkcuts(vis, k, P, schemes[k], ComradeBase.npartitions(p, k))
    end
    return nothing
end

function sameplacement(a::ShardLayout, b::ShardLayout)
    samemesh = all(f -> getfield(a.mesh, f) == getfield(b.mesh, f), fieldnames(typeof(b.mesh)))
    return samemesh && map(k -> ComradeBase.meshaxes(a, k), (:PT, :PF)) == map(k -> ComradeBase.meshaxes(b, k), (:PT, :PF))
end
sameplacement(a, b) = a == b

# The values of `img` on the points `d`, rearranged when `d` rearranges the points.
_layoutvalues(img::IntensityMap, ::AbstractRectiGrid) = baseimage(img)
function _layoutvalues(img::IntensityMap, d::StructuredDomain)
    dims(axisdims(img)) == dims(d) && return baseimage(img)
    any(a -> a isa Reactant.AbstractConcreteArray, (baseimage(img), parent(baseimage(img)))) && throw(
        ArgumentError("the map's values are on a device but its domain is on the host; bring the map to the host first, e.g. with `tohost`")
    )
    return ComradeBase.partitionvalues(img, d, zero(eltype(img)))
end

# Maps on a domain span all of its dims, so `arraysharding` checks the placement against them.
function _placepoints(g::AbstractRectiGrid, p)
    ComradeBase.arraysharding(keys(g), p)
    return ComradeBase.rebuild(g; executor = ReactantEx(p))
end

function _placepoints(d::StructuredDomain, p)
    ComradeBase.arraysharding(keys(d), p)
    cs = map(ComradeBase.coords(d), ComradeBase.coordspans(d)) do c, span
        Reactant.to_rarray(c; sharding = ComradeBase.arraysharding(span, p))
    end
    return ComradeBase.rebuild(d; coords = cs, executor = ReactantEx(p))
end

# The scheme that cuts the key `k` of a visibility domain paired with the image domain `img`:
# by the image's planes when `p` splits them over devices, otherwise balanced.
function imagescheme(img, p, k)
    k in keys(img) && ComradeBase.npartitions(p, k) > 1 || return ComradeBase.BalancedPartition()
    return ComradeBase.PlanePartition(DD.dims(dims(img), k))
end

function _place(d::AbstractDualDomain, p, partition)
    img = imgdomain(d)
    schemes = merge((Ti = imagescheme(img, p, :Ti), Fr = imagescheme(img, p, :Fr)), partition)
    vis, visp = _partition(visdomain(d), p, schemes)
    withimg = @set d.imgdomain = _place(img, p, partition)
    placed = @set withimg.visdomain = _placepoints(vis, visp)
    return ComradeBase._placederived(placed, vis, visp)
end

# Partitioning reads and rearranges the coordinates on the host.
function _onhost(d::StructuredDomain)
    cs = map(c -> c isa Reactant.AbstractConcreteArray ? Array(c) : c, ComradeBase.coords(d))
    return ComradeBase.rebuild(d; coords = cs)
end

function ComradeBase.todevice(x::DD.AbstractDimArray, d::StructuredDomain; pad = zero(eltype(x)))
    p = ComradeBase.placement(ComradeBase.executor(d))
    vals = Reactant.to_rarray(ComradeBase.partitionvalues(x, d, pad); sharding = ComradeBase.arraysharding(keys(d), p))
    return IntensityMap(vals, d, DD.refdims(x), DD.name(x))
end

function ComradeBase.todevice(x::ComradeBase.RectiMap, g::AbstractRectiGrid)
    p = ComradeBase.placement(ComradeBase.executor(g))
    dims(axisdims(x)) == dims(g) || throw(
        DimensionMismatch("the map's dims must equal the grid's dims; got $(dims(axisdims(x))) and $(dims(g))")
    )
    vals = Reactant.to_rarray(baseimage(x); sharding = ComradeBase.arraysharding(keys(g), p))
    return IntensityMap(vals, g, DD.refdims(x), DD.name(x))
end
