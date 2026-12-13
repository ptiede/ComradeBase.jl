module ComradeBaseReactantExt

using ComradeBase
using Reactant
using StaticArrays

import ComradeBase: AbstractSingleDomain, basedim, dims
using ComradeBase: AbstractDualDomain, AbstractRectiGrid, DD, PT, ReactantEx, ShardLayout, StructuredDomain
using Accessors: @set
import Reactant: AnyTracedRArray, TracedRArray, unwrapped_eltype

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

function ComradeBase.todevice(x::ComradeBase.RectiMap, g::AbstractRectiGrid)
    _check_runtime()
    layout = placedlayout(ComradeBase.executor(g))
    dims(axisdims(x)) == dims(g) || throw(
        DimensionMismatch("the map's dims must equal the grid's dims; got $(dims(axisdims(x))) and $(dims(g))")
    )
    vals = Reactant.to_rarray(baseimage(x); sharding = _sharding(keys(g), layout))
    return IntensityMap(vals, g, DD.refdims(x), DD.name(x))
end

# A traced loop cannot carry a lazy reshape or view, so the reshape is materialized.
ComradeBase.planestack(A::Reactant.AnyTracedRArray) = Reactant.materialize_traced_array(reshape(A, size(A, 1), size(A, 2), :))

ComradeBase._isbool(::Type{<:Reactant.TracedRNumber{Bool}}) = true

# Tracing paths into an `IntensityMap` address struct fields, not array elements.
Reactant.traced_getfield(@nospecialize(obj::IntensityMap), field) = getfield(obj, field)

# The element type and dims type of a traced map follow its traced data and domain.
Base.@nospecializeinfer function Reactant.traced_type_inner(
        @nospecialize(M::Type{<:IntensityMap}),
        seen,
        mode::Reactant.TraceMode,
        @nospecialize(track_numbers::Type),
        @nospecialize(ndevices),
        @nospecialize(runtime)
    )
    M isa DataType || return M
    T, N, D, G, A, R, Na = M.parameters
    A2 = Reactant.traced_type_inner(A, seen, mode, track_numbers, ndevices, runtime)
    G2 = Reactant.traced_type_inner(G, seen, mode, track_numbers, ndevices, runtime)
    R2 = Reactant.traced_type_inner(R, seen, mode, track_numbers, ndevices, runtime)
    return IntensityMap{eltype(A2), N, _dimstype(G2), G2, A2, R2, Na}
end

_dimstype(::Type{<:AbstractSingleDomain{D}}) where {D} = D

const RInt = Union{Integer, Reactant.TracedRNumber{<:Integer}}
const TInt = Reactant.TracedRNumber{<:Integer}

Base.@propagate_inbounds function ComradeBase.rgetindex(I::Reactant.AnyTracedRArray, i::RInt...)
    return @allowscalar I[i...]
end

Base.@propagate_inbounds function ComradeBase.rsetindex!(I::Reactant.AnyTracedRArray, v, i::RInt...)
    return @allowscalar I[i...] = v
end

# A *plain* Julia array indexed with a traced index (e.g. a static chain-time table read
# inside an `@trace` loop): Reactant's interpreter promotes the array to a traced
# constant automatically; it only needs the scalar-indexing opt-in. The plain-index
# methods above stay untouched so the CPU fast path never pays for `@allowscalar`.
# (The AnyTracedRArray+traced-index copies below break the vararg specificity ambiguity
# with the RInt methods above.)
Base.@propagate_inbounds function ComradeBase.rgetindex(I::AbstractArray, i::TInt...)
    return @allowscalar I[i...]
end

# Reactant cannot index a `LinRange` at a traced index (EnzymeAD/Reactant.jl#3536).
Base.@propagate_inbounds function ComradeBase.rgetindex(I::AbstractRange, i::TInt)
    return first(I) + (i - one(i)) * step(I)
end

Base.@propagate_inbounds function ComradeBase.rgetindex(I::Reactant.AnyTracedRArray, i::TInt...)
    return @allowscalar I[i...]
end

Base.@propagate_inbounds function ComradeBase.rsetindex!(I::AbstractArray, v, i::TInt...)
    return @allowscalar I[i...] = v
end

Base.@propagate_inbounds function ComradeBase.rsetindex!(I::Reactant.AnyTracedRArray, v, i::TInt...)
    return @allowscalar I[i...] = v
end


# Inside a traced function every domain runs with Reactant; a placed domain keeps its layout.
tracedexecutor(ex) = ReactantEx()
tracedexecutor(ex::ReactantEx) = ex
tracedexecutor(::Type) = ReactantEx{Nothing}
tracedexecutor(E::Type{<:ReactantEx}) = E

# The executor's layout is host data, so a traced domain keeps the executor as it is.
Base.@nospecializeinfer function Reactant.make_tracer(
        seen, @nospecialize(prev::ReactantEx), @nospecialize(path), mode; kwargs...
    )
    if mode == Reactant.TracedToTypes
        push!(path, prev)
        return nothing
    end
    return prev
end

Base.@nospecializeinfer function Reactant.traced_type_inner(
        @nospecialize(T::Type{<:ReactantEx}),
        seen,
        mode::Reactant.TraceMode,
        @nospecialize(track_numbers::Type),
        @nospecialize(ndevices),
        @nospecialize(runtime)
    )
    return T
end

function Base.eltype(d::ComradeBase.AbstractRectiGrid{D, E}) where {D, E <: ReactantEx}
    return Reactant.allowscalar() do
        eltype(basedim(first(dims(d))))
    end
end

function ComradeBase._storage(::ReactantEx, ::Type{T}, sz) where {T}
    return similar(TracedRArray{unwrapped_eltype(T)}, sz)
end

# A StructuredDomain traces its coordinate arrays and runs with `ReactantEx`; its dims,
# coordinate spans and header stay on the host and are compile-time constants of a traced
# function.
Base.@nospecializeinfer function Reactant.traced_type_inner(
        @nospecialize(T::Type{<:StructuredDomain}),
        seen,
        mode::Reactant.TraceMode,
        @nospecialize(track_numbers::Type),
        @nospecialize(ndevices),
        @nospecialize(runtime)
    )
    T isa DataType || return T
    D, S, E, H = T.parameters
    K, _, N, L, SD, R, LD, M, LM = S.parameters
    L2 = Reactant.traced_type_inner(L, seen, mode, track_numbers, ndevices, runtime)
    E2 = tracedexecutor(E)
    T2 = NamedTuple{K, Tuple{map(eltype, fieldtypes(L2))...}}
    return StructuredDomain{D, DD.DimStack{K, T2, N, L2, SD, R, LD, M, LM}, E2, H}
end

Base.@nospecializeinfer function Reactant.make_tracer(
        seen,
        @nospecialize(prev::StructuredDomain),
        @nospecialize(path),
        mode;
        @nospecialize(sharding = Reactant.Sharding.NoSharding()),
        kwargs...
    )
    stack = getfield(prev, :coords)
    cs = ComradeBase.coords(prev)
    ex = tracedexecutor(ComradeBase.executor(prev))
    ci = Base.fieldindex(StructuredDomain, :coords)
    di = Base.fieldindex(DD.DimStack, :data)
    ei = Base.fieldindex(StructuredDomain, :executor)
    csharding = Base.getproperty(Base.getproperty(sharding, ci), di)
    if mode == Reactant.TracedToTypes
        push!(path, Core.Typeof(prev))
        push!(path, map(d -> collect(basedim(d)), dims(prev)))
        push!(path, map(d -> collect(basedim(d)), DD.refdims(prev)))
        push!(path, ComradeBase.coordspans(prev))
        push!(path, ComradeBase.header(prev))
        Reactant.make_tracer(seen, cs, path, mode; sharding = csharding, kwargs...)
        Reactant.make_tracer(seen, ex, path, mode; sharding = Base.getproperty(sharding, ei), kwargs...)
        return nothing
    end
    tcs = Reactant.make_tracer(
        seen, cs, Reactant.append_path(Reactant.append_path(path, ci), di), mode;
        sharding = csharding, kwargs...
    )
    tex = Reactant.make_tracer(
        seen, ex, Reactant.append_path(path, ei), mode;
        sharding = Base.getproperty(sharding, ei), kwargs...
    )
    return StructuredDomain(DD.rebuild(stack; data = tcs), tex, ComradeBase.header(prev))
end

# A traced RectiGrid runs with `ReactantEx`; its dims, header and position angle stay on the host
# and are compile-time constants of a traced function.
Base.@nospecializeinfer function Reactant.traced_type_inner(
        @nospecialize(T::Type{<:RectiGrid}),
        seen,
        mode::Reactant.TraceMode,
        @nospecialize(track_numbers::Type),
        @nospecialize(ndevices),
        @nospecialize(runtime)
    )
    T isa DataType || return T
    D, E, H, P = T.parameters
    return RectiGrid{D, tracedexecutor(E), H, P}
end

Base.@nospecializeinfer function Reactant.make_tracer(
        seen,
        @nospecialize(prev::RectiGrid),
        @nospecialize(path),
        mode;
        @nospecialize(sharding = Reactant.Sharding.NoSharding()),
        kwargs...
    )
    ex = tracedexecutor(ComradeBase.executor(prev))
    ei = Base.fieldindex(RectiGrid, :executor)
    if mode == Reactant.TracedToTypes
        push!(path, Core.Typeof(prev))
        push!(path, dims(prev))
        push!(path, ComradeBase.header(prev))
        push!(path, getfield(prev, :posang))
        Reactant.make_tracer(seen, ex, path, mode; sharding = Base.getproperty(sharding, ei), kwargs...)
        return nothing
    end
    tex = Reactant.make_tracer(
        seen, ex, Reactant.append_path(path, ei), mode;
        sharding = Base.getproperty(sharding, ei), kwargs...
    )
    return RectiGrid(dims(prev); executor = tex, header = ComradeBase.header(prev), posang = getfield(prev, :posang))
end

function ComradeBase.domainpoints(d::RectiGrid{D, <:ComradeBase.ReactantEx}) where {D}
    g = map(Reactant.materialize_traced_array ∘ basedim, named_dims(d))
    rot = rotmat(d)
    return ComradeBase.LazyGrid(g, rot)
end

struct ApplyIT{K, M, R}
    s::M
    rm::R
end
function ApplyIT{K}(s, rm) where {K}
    return ApplyIT{K, typeof(s), typeof(rm)}(s, rm)
end

@inline function giterate(n::ApplyIT{K}, ps...) where {K}
    psnr = ComradeBase.apply_transform(n.rm, ps)
    return n.s(NamedTuple{K}(psnr))
end


# `f` goes in a `Ref`: broadcasting a callable that holds traced values lowers to a
# per-element `while` loop (EnzymeAD/Reactant.jl#3392).
function ComradeBase.pointbroadcasted(f::F, d::RectiGrid{<:Any, <:ReactantEx}) where {F}
    dms = map(Reactant.materialize_traced_array ∘ basedim, named_dims(d))
    itp = ApplyIT{keys(dms)}(f, rotmat(d))
    return Broadcast.broadcasted(giterate, Ref(itp), ComradeBase.shapedims(values(dms))...)
end


function ComradeBase._pointmap!(img, f::F, d, ::ReactantEx) where {F}
    return ComradeBase._broadcast_pointmap!(img, f, d)
end

end
