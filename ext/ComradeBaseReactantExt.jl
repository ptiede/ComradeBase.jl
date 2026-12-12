module ComradeBaseReactantExt

using ComradeBase
using Reactant
using StaticArrays

import ComradeBase: AbstractSingleDomain, basedim, dims
using ComradeBase: AbstractDualDomain, AbstractRectiGrid, DD, ReactantEx, ShardLayout, StructuredDomain
using Accessors: @set
import Reactant: AnyTracedRArray, TracedRArray, unwrapped_eltype

const Shardable = Union{IntensityMap, AbstractRectiGrid, StructuredDomain, AbstractDualDomain}

function ComradeBase.todevice(x::Shardable, layout::ShardLayout)
    _check_layout(x, layout)
    return _place(x, layout)
end

ComradeBase.todevice(xs::Union{Tuple, NamedTuple}, layout::ShardLayout) = map(x -> todevice(x, layout), xs)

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

_meshaxes(v::Symbol) = (v,)
_meshaxes(v::Tuple) = v

_dimnames(x::Union{IntensityMap, AbstractRectiGrid, StructuredDomain}) = map(DD.name, dims(x))
_dimnames(d::AbstractDualDomain) = (_dimnames(imgdomain(d))..., _dimnames(visdomain(d))...)

function _check_layout(x, layout::ShardLayout)
    _check_runtime()
    mesh = layout.mesh
    _check_mesh(mesh)
    dnames = _dimnames(x)
    for (dname, v) in pairs(layout.axes)
        dname in dnames || throw(ArgumentError("ShardLayout dimension `$dname` is not a dimension of the $(nameof(typeof(x))); available dimensions are $(Tuple(unique(dnames)))"))
        for m in _meshaxes(v)
            m in mesh || throw(ArgumentError("ShardLayout mesh axis `$m` (for dimension `$dname`) is not in the mesh; available mesh axes are $(mesh.axis_names)"))
        end
    end
    return nothing
end

# The sharding of an array whose dims are named `dnames`; layout dims it lacks are ignored.
function _sharding(dnames, layout::ShardLayout)
    ks = filter(in(dnames), keys(layout.axes))
    isempty(ks) && return Reactant.Sharding.Replicated(layout.mesh)
    allunique(mapreduce(k -> _meshaxes(layout.axes[k]), (a, b) -> (a..., b...), ks)) || throw(
        ArgumentError("an array with dims $ks would be split over the mesh axes $(NamedTuple{ks}(map(k -> layout.axes[k], ks))), which use a mesh axis twice; each dim of one array needs its own mesh axes")
    )
    positions = map(k -> findfirst(==(k), dnames), ks)
    return Reactant.Sharding.DimsSharding(layout.mesh, positions, map(k -> layout.axes[k], ks))
end

function _place(img::IntensityMap, layout::ShardLayout)
    d = _layoutpoints(axisdims(img), layout)
    vals = Reactant.to_rarray(_layoutvalues(img, d); sharding = _sharding(_dimnames(img), layout))
    return IntensityMap(vals, _placepoints(d, layout), DD.refdims(img), DD.name(img))
end

_place(d::Union{AbstractRectiGrid, StructuredDomain}, layout::ShardLayout) = _placepoints(_layoutpoints(d, layout), layout)

# The host domain to place: a `Rec` split keeps each time stamp on one device, and a domain
# already placed with the same `Rec` split keeps its points.
_layoutpoints(g::AbstractRectiGrid, ::ShardLayout) = g
function _layoutpoints(d::StructuredDomain, layout::ShardLayout)
    haskey(layout.axes, :Rec) || return d
    ex = ComradeBase.executor(d)
    ex isa ReactantEx{<:ShardLayout} || return ComradeBase.partitiondomain(_onhost(d), _nshards(layout, :Rec))
    placed = ex.layout
    samemesh = all(f -> getfield(placed.mesh, f) == getfield(layout.mesh, f), fieldnames(typeof(layout.mesh)))
    samemesh && haskey(placed.axes, :Rec) && _meshaxes(placed.axes.Rec) == _meshaxes(layout.axes.Rec) || throw(
        ArgumentError("the domain is already placed on a different mesh or with a different `Rec` split, $(placed.axes); place the host domain instead")
    )
    return d
end

# The values of `img` on the points `d`, rearranged when `d` rearranges the points.
_layoutvalues(img::IntensityMap, ::AbstractRectiGrid) = baseimage(img)
function _layoutvalues(img::IntensityMap, d::StructuredDomain)
    parent(DD.lookup(first(dims(axisdims(img))))) == parent(DD.lookup(first(dims(d)))) && return baseimage(img)
    any(a -> a isa Reactant.AbstractConcreteArray, (baseimage(img), parent(baseimage(img)))) && throw(
        ArgumentError("the map's values are on a device but its domain is on the host; bring the map to the host first, e.g. with `tohost`")
    )
    return ComradeBase.partitionvalues(img, d, zero(eltype(img)))
end

# Maps on a domain span all of its dims, so `_sharding` checks the layout against them.
function _placepoints(g::AbstractRectiGrid, layout::ShardLayout)
    _sharding(_dimnames(g), layout)
    return ComradeBase.rebuild(g; executor = ReactantEx(layout))
end

function _placepoints(d::StructuredDomain, layout::ShardLayout)
    _sharding(_dimnames(d), layout)
    cs = map(ComradeBase.coords(d), ComradeBase.coordspans(d)) do c, span
        Reactant.to_rarray(c; sharding = _sharding(span, layout))
    end
    return ComradeBase.rebuild(d; coords = cs, executor = ReactantEx(layout))
end

function _place(d::AbstractDualDomain, layout::ShardLayout)
    vis, vislayout = partitionvisibilities(imgdomain(d), visdomain(d), layout)
    d = @set d.imgdomain = _place(imgdomain(d), layout)
    d = @set d.visdomain = _placepoints(vis, vislayout)
    return ComradeBase._placederived(d, vis, layout)
end

# Image plane dims split over devices that the visibility domain matches through a per-point
# coordinate partition its points, and `Rec` is split over the mesh axes of those dims.
function partitionvisibilities(img, vis::StructuredDomain, layout::ShardLayout)
    pdims = filter(DD.otherdims(dims(img), (DD.X, DD.Y))) do pd
        return _nshards(layout, DD.name(pd)) > 1 && !(DD.name(pd) in keys(vis))
    end
    isempty(pdims) && return _layoutpoints(_onhost(vis), layout), layout
    haskey(layout.axes, :Rec) && throw(
        ArgumentError("the layout splits the image's $(map(DD.name, pdims)) planes, which places the visibility points on the devices of their planes; it cannot also split `Rec`")
    )
    recordaxes = mapreduce(pd -> _meshaxes(layout.axes[DD.name(pd)]), (a, b) -> (a..., b...), pdims)
    vislayout = ShardLayout(layout.mesh, merge(layout.axes, (; Rec = recordaxes)))
    npartitions = map(pd -> _nshards(layout, DD.name(pd)), pdims)
    return ComradeBase.partitiondomain(_onhost(vis), pdims, npartitions), vislayout
end
partitionvisibilities(img, vis, layout) = vis, layout

# Partitioning reads and rearranges the coordinates on the host.
function _onhost(d::StructuredDomain)
    cs = map(c -> c isa Reactant.ConcreteRArray ? Array(c) : c, ComradeBase.coords(d))
    return ComradeBase.rebuild(d; coords = cs)
end

# The number of devices the dim `name` is split over.
function _nshards(layout::ShardLayout, name)
    haskey(layout.axes, name) || return 1
    mesh = layout.mesh
    return prod(a -> mesh.axis_sizes[findfirst(==(a), mesh.axis_names)], _meshaxes(layout.axes[name]))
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
    vals = Reactant.to_rarray(baseimage(x); sharding = _sharding(_dimnames(g), layout))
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
