export StructuredDomain, Rec

DD.@dim Rec "record"

"""
    StructuredDomain(dims::Tuple; executor=Serial(), header=ComradeBase.NoHeader(), refdims=(), coords...)
    StructuredDomain(coords::NamedTuple; executor=Serial(), header=ComradeBase.NoHeader())

A visibility domain made of DimensionalData dims and coordinate arrays that each span a
subset of those dims.

`dims` starts with the point index dim `Rec`, followed by optional plane dims such as `Ti`
and `Fr` whose lookups give the plane labels. `Rec(n)` with an integer `n` is the index dim
`Rec(Base.OneTo(n))`.

Each keyword in `coords` is a coordinate array. Its span (the dims it varies along) is
either inferred from its size, when exactly one ordered subset of `dims` matches it, or
given explicitly as `array => (:Rec, :Ti)`, listing dim names in the order they appear in
`dims`. A coordinate's `axes` must equal the axes of the dims it spans, in that order.

The coordinates `U`, `V`, `W` (baselines in wavelengths), `Ti`, `Fr`, `valid` (a `Bool`
mask) have a fixed meaning. Any other coordinate is passed through to
[`domainpoints`](@ref) unchanged.

`refdims` are the dims of the slices the domain was taken from, as in DimensionalData.

The `NamedTuple` form builds the domain `(Rec(n),)` with every coordinate a length-`n`
vector spanning `Rec`.

Properties: every coordinate by name, and `d.Ti`, `d.Fr` as the dim lookups when no
coordinate of that name is given.

# Examples

```julia
d = StructuredDomain((Rec(100),); U = randn(100), V = randn(100))
d = StructuredDomain(
    (Rec(100), Ti([0.0, 1.0, 2.0]), Fr([230e9, 345e9]));
    U = randn(100, 3, 2), V = randn(100, 3, 2), Ti = rand(100, 3)
)
```
"""
struct StructuredDomain{D <: Tuple, S <: DD.DimStack, E, H <: AMeta} <: AbstractSingleDomain{D, E}
    coords::S
    executor::E
    header::H
    function StructuredDomain{D, S, E, H}(coords, executor, header) where {D, S, E, H}
        d = new{D, S, E, H}(coords, executor, header)
        _check_structured(d)
        return d
    end
end

# The stack's dims are the domain's dims; each layer is a coordinate over its layer dims.
function StructuredDomain(coords::DD.DimStack, executor, header)
    return StructuredDomain{typeof(DD.dims(coords)), typeof(coords), typeof(executor), typeof(header)}(
        coords, executor, header
    )
end

function StructuredDomain(dims::Tuple; executor = Serial(), header = NoHeader(), refdims = (), coords...)
    fdims = _format_structured_dims(dims)
    cs = values(coords)
    ks = keys(cs)
    arrays = NamedTuple{ks}(map(_coord_array, values(cs)))
    layerdims = NamedTuple{ks}(map((k, c) -> _layerdims(k, _coord_span(k, c, fdims), fdims), ks, values(cs)))
    stack = DD.DimStack(arrays, fdims, refdims, layerdims, DD.NoMetadata(), map(_ -> DD.NoMetadata(), arrays))
    return StructuredDomain(stack, executor, header)
end

function StructuredDomain(nt::NamedTuple; executor = Serial(), header = NoHeader())
    isempty(nt) && throw(ArgumentError("StructuredDomain needs at least one coordinate"))
    n = length(first(values(nt)))
    return StructuredDomain((Rec(n),); executor, header, map(a -> a => (:Rec,), nt)...)
end

EnzymeRules.inactive_type(::Type{<:StructuredDomain}) = true

function _format_structured_dims(::Tuple{})
    throw(ArgumentError("StructuredDomain needs dims starting with `Rec`"))
end
_format_structured_dims(dims::Tuple) = DD.format(map(_index_lookup, dims))

_index_lookup(d::Rec{<:Integer}) = Rec(Base.OneTo(parent(d)))
_index_lookup(d::DD.Dimension{<:AbstractVector}) = d
function _index_lookup(d::DD.Dimension)
    throw(
        ArgumentError(
            "dim `$(DD.name(d))` needs a vector lookup whose length gives its axis, got $(typeof(parent(d)))"
        )
    )
end
function _index_lookup(d)
    throw(
        ArgumentError(
            "StructuredDomain dims must be DimensionalData dimensions, got a $(typeof(d))"
        )
    )
end

_coord_array(p::Pair) = first(p)
_coord_array(a) = a

_coord_span(k, p::Pair, dims) = _explicit_span(k, last(p))
_coord_span(k, a::AbstractArray, dims) = _infer_span(k, a, dims)
function _coord_span(k, x, dims)
    throw(
        ArgumentError(
            "coordinate `$k` must be an array or `array => (dim names...)`, got a $(typeof(x))"
        )
    )
end

_explicit_span(k, s::Symbol) = (s,)
_explicit_span(k, s::Tuple{Vararg{Symbol}}) = s
function _explicit_span(k, s)
    throw(
        ArgumentError(
            "the span of coordinate `$k` must be a dim name or a tuple of dim names, e.g. `(:Rec, :Ti)`, got $(repr(s))"
        )
    )
end

function _layerdims(k, span, dims)
    names = map(DD.name, dims)
    return map(span) do s
        p = findfirst(==(s), names)
        p === nothing && throw(
            ArgumentError("coordinate `$k` spans `$s`, which is not a dim of this domain; dims are $names")
        )
        return DD.basedims(dims[p])
    end
end

function _infer_span(k, a::AbstractArray, dims)
    candidates = _subspans(size(a), dims)
    names = map(DD.name, dims)
    sizes = map(length, dims)
    isempty(candidates) && throw(
        DimensionMismatch(
            "coordinate `$k` has size $(size(a)), which matches no ordered subset of the dims $names with sizes $sizes"
        )
    )
    length(candidates) > 1 && throw(
        ArgumentError(
            "the span of coordinate `$k` with size $(size(a)) is ambiguous; it could span any of $candidates. Give it explicitly, e.g. `$k = $k => $(first(candidates))`"
        )
    )
    return only(candidates)
end

"""
    _subspans(sz::Tuple, ds::Tuple)

Returns a tuple of every ordered subset of the dims `ds`, as a tuple of dim names, whose
lengths are `sz`.
"""
_subspans(::Tuple{}, ::Tuple) = ((),)
_subspans(::Tuple, ::Tuple{}) = ()
_subspans(::Tuple{}, ::Tuple{}) = ((),)
function _subspans(sz::Tuple, ds::Tuple)
    d = first(ds)
    skip = _subspans(sz, Base.tail(ds))
    first(sz) == length(d) || return skip
    take = map(s -> (DD.name(d), s...), _subspans(Base.tail(sz), Base.tail(ds)))
    return (take..., skip...)
end

function _check_structured(d::StructuredDomain)
    ds = dims(d)
    names = keys(d)
    isempty(ds) && throw(ArgumentError("StructuredDomain needs dims starting with `Rec`"))
    first(ds) isa Rec || throw(
        ArgumentError("the first dim of a StructuredDomain must be `Rec`, got `$(first(names))`")
    )
    allunique(names) || throw(ArgumentError("StructuredDomain dim names must be distinct, got $names"))
    for r in refdims(d)
        length(r) == 1 || throw(
            ArgumentError("a reference dim of a StructuredDomain holds one value, but `$(DD.name(r))` has $(length(r))")
        )
    end
    coords = ComradeBase.coords(d)
    spans = coordspans(d)
    keys(coords) == keys(spans) || throw(
        ArgumentError("coordinate names $(keys(coords)) and span names $(keys(spans)) differ")
    )
    for k in keys(coords)
        _check_coord(k, coords[k], spans[k], ds, names)
    end
    spanned = reduce(union, map(c -> c.pos, values(_columns(d))); init = ())
    for (p, n) in pairs(names)
        p in spanned || throw(
            ArgumentError("no coordinate spans the dim `$n`, so the points would repeat along it; coordinates span $spans")
        )
    end
    if haskey(coords, :valid)
        _isbool(eltype(coords.valid)) || throw(
            ArgumentError("coordinate `valid` must have a Bool element type, got $(eltype(coords.valid))")
        )
    end
    return nothing
end

_isbool(::Type{T}) where {T} = T <: Bool

function _check_coord(k, a, span, ds, names)
    a isa AbstractArray || throw(ArgumentError("coordinate `$k` must be an array, got a $(typeof(a))"))
    Base.require_one_based_indexing(a)
    for s in span
        s in names || throw(
            ArgumentError("coordinate `$k` spans `$s`, which is not a dim of this domain; dims are $names")
        )
    end
    pos = map(s -> findfirst(==(s), names), span)
    issorted(pos; lt = <=) || throw(
        ArgumentError(
            "coordinate `$k` spans $span; list each dim once, in the domain's dim order $names"
        )
    )
    dimaxes = map(p -> axes(parent(ds[p]), 1), pos)
    axes(a) == dimaxes || throw(
        DimensionMismatch(
            "coordinate `$k` has axes $(axes(a)), but the dims $span it spans have axes $dimaxes"
        )
    )
    return nothing
end

DD.dims(d::StructuredDomain) = DD.dims(getfield(d, :coords))
@inline Base.keys(d::StructuredDomain) = map(DD.name, dims(d))
Base.axes(d::StructuredDomain) = map(dm -> axes(parent(dm), 1), dims(d))

"""
    coordspans(d::StructuredDomain)

Returns a `NamedTuple` mapping each coordinate given to `d` to the tuple of dim names it
spans.
"""
coordspans(d::StructuredDomain) = map(ds -> map(DD.name, ds), DD.layerdims(getfield(d, :coords)))

"""
    coords(d::StructuredDomain)

Returns the `NamedTuple` of coordinate arrays given to `d`, without derived coordinates.
"""
coords(d::StructuredDomain) = DD.data(getfield(d, :coords))

"""
    refdims(d::StructuredDomain)

Returns the dims removed from `d` by indexing with a scalar, each holding the one value
indexed.
"""
DD.refdims(d::StructuredDomain) = DD.refdims(getfield(d, :coords))

function DD.rebuild(
        d::StructuredDomain; dims = dims(d), coords = coords(d), refdims = refdims(d),
        executor = executor(d), header = header(d)
    )
    stack = DD.rebuild(getfield(d, :coords); data = coords, dims = _format_structured_dims(dims), refdims)
    return StructuredDomain(stack, executor, header)
end

function Base.:(==)(a::StructuredDomain, b::StructuredDomain)
    return a === b || (
        getfield(a, :coords) == getfield(b, :coords) && refdims(a) == refdims(b) &&
            executor(a) == executor(b) && header(a) == header(b)
    )
end

function Base.isequal(a::StructuredDomain, b::StructuredDomain)
    return a === b || (
        isequal(getfield(a, :coords), getfield(b, :coords)) && isequal(refdims(a), refdims(b)) &&
            isequal(executor(a), executor(b)) && isequal(header(a), header(b))
    )
end

function Base.hash(d::StructuredDomain, h::UInt)
    lookups = map(x -> (DD.name(x), basedim(x)), (dims(d)..., refdims(d)...))
    return hash((lookups, coords(d), coordspans(d), executor(d), header(d)), hash(StructuredDomain, h))
end

struct CoordColumn{A, P}
    data::A
    pos::P
end

Base.@propagate_inbounds _value(c::CoordColumn, I) = c.data[map(p -> I[p], c.pos)...]

_coleltype(c::CoordColumn) = eltype(c.data)

"""
    eltype(d::StructuredDomain)

Returns the promoted element type of the baseline coordinates `U` and `V`. A domain without
baselines but with image coordinates `X` and `Y` returns their promoted element type.
"""
function Base.eltype(d::StructuredDomain)
    cs = coords(d)
    if haskey(cs, :U) || haskey(cs, :V) || !(haskey(cs, :X) || haskey(cs, :Y))
        return promote_type(_baseline_eltype(cs, :U), _baseline_eltype(cs, :V))
    end
    return promote_type(_image_eltype(cs, :X), _image_eltype(cs, :Y))
end

function _baseline_eltype(cs::NamedTuple, K::Symbol)
    haskey(cs, K) && return eltype(cs[K])
    throw(
        ArgumentError(
            "the element type of a StructuredDomain is that of its baselines `U`, `V` or of its image coordinates `X`, `Y`, but it has no `$K`; coordinates are $(keys(cs))"
        )
    )
end

function _image_eltype(cs::NamedTuple, K::Symbol)
    haskey(cs, K) && return eltype(cs[K])
    throw(
        ArgumentError(
            "the element type of a StructuredDomain with image coordinates needs both `X` and `Y`, but `$K` is missing; coordinates are $(keys(cs))"
        )
    )
end

function _columns(d::StructuredDomain)
    ds = dims(d)
    cs = coords(d)
    pos = map(ld -> DD.dimnum(ds, ld), values(DD.layerdims(getfield(d, :coords))))
    rds = refdims(d)
    return merge(
        NamedTuple{keys(cs)}(map(CoordColumn, values(cs), pos)),
        _lookup_column(Val(:Ti), cs, ds, rds), _lookup_column(Val(:Fr), cs, ds, rds)
    )
end

# A dim gives its lookup as a column; a reference dim gives its one value at every point.
function _lookup_column(::Val{K}, cs::NamedTuple, ds, rds) where {K}
    D = DD.name2dim(K)
    haskey(cs, K) && return (;)
    DD.hasdim(ds, D) && return NamedTuple{(K,)}((CoordColumn(basedim(DD.dims(ds, D)), (DD.dimnum(ds, D),)),))
    DD.hasdim(rds, D) && return NamedTuple{(K,)}((CoordColumn(basedim(DD.dims(rds, D)), ()),))
    return (;)
end

function _shaped(c::CoordColumn, target, sz)
    return reshape(c.data, map(t -> t in c.pos ? sz[t] : 1, target))
end

function _slice_domain(f, d::StructuredDomain, I::Tuple)
    length(I) == ndims(d) || throw(
        ArgumentError("indexing a map over a StructuredDomain needs $(ndims(d)) indices, got $(length(I))")
    )
    stack = getfield(d, :coords)
    return StructuredDomain(f(stack, map(rebuild, dims(stack), I)...), executor(d), header(d))
end

Base.propertynames(d::StructuredDomain) = keys(_columns(d))
Base.@constprop :aggressive function Base.getproperty(d::StructuredDomain, p::Symbol)
    cols = _columns(d)
    haskey(cols, p) || throw(
        ArgumentError("StructuredDomain has no property `$p`; properties are $(keys(cols))")
    )
    return cols[p].data
end

"""
    StructuredPoints

The lazy array of points returned by `domainpoints(::StructuredDomain)`. Element `I` is a
`NamedTuple` of the coordinates at that point, each read from its array at the indices
of the dims it spans.
"""
struct StructuredPoints{T, N, C <: NamedTuple} <: AbstractArray{T, N}
    columns::C
    size::Dims{N}
    function StructuredPoints(columns::NamedTuple, size::Dims{N}) where {N}
        T = NamedTuple{keys(columns), Tuple{map(_coleltype, values(columns))...}}
        return new{T, N, typeof(columns)}(columns, size)
    end
end

Base.size(p::StructuredPoints) = p.size

Base.@propagate_inbounds function Base.getindex(
        p::StructuredPoints{T, N}, I::Vararg{Int, N}
    ) where {T, N}
    @boundscheck checkbounds(p, I...)
    return map(c -> _value(c, I), p.columns)
end

"""
    domainpoints(d::StructuredDomain)

Returns a lazy array with `size(d)` whose element `I` is a `NamedTuple` of the point's
coordinates, with `Ti` and `Fr` the lookup values when no coordinate of that name is given.
A `Ti` or `Fr` dim removed by indexing with a scalar gives its value at every point.
"""
domainpoints(d::StructuredDomain) = StructuredPoints(_columns(d), size(d))

"""
    shapedcoords(d::StructuredDomain)

Returns a `NamedTuple` with the same names as the elements of `domainpoints(d)`, holding
each coordinate reshaped to `ndims(d)` dims with singleton dims where the coordinate does
not vary. Broadcasting over its values gives the full grid of points.
"""
function shapedcoords(d::StructuredDomain)
    target = ntuple(identity, ndims(d))
    return map(c -> _shaped(c, target, size(d)), _columns(d))
end
EnzymeRules.inactive(::typeof(shapedcoords), args...) = nothing

function Base.summary(io::IO, d::StructuredDomain)
    return print(io, "StructuredDomain with dims $(keys(d)) and size $(size(d))")
end

function Base.show(io::IO, mime::MIME"text/plain", d::StructuredDomain)
    println(io, "StructuredDomain(")
    println(io, "executor: $(executor(d))")
    println(io, "header: $(header(d))")
    println(io, "Dimensions: ")
    show(io, mime, dims(d))
    println(io)
    println(io, "Coordinates: ")
    for (k, s) in pairs(coordspans(d))
        println(io, "  $k :: $(summary(coords(d)[k])) spanning $s")
    end
    return print(io, ")")
end

# `f` goes in a `Ref`: under Reactant, broadcasting a callable that holds traced values
# lowers to a per-element `while` loop (EnzymeAD/Reactant.jl#3392).
function pointbroadcasted(f::F, d::StructuredDomain) where {F}
    sc = shapedcoords(d)
    return Broadcast.broadcasted(_applynamed, Ref(NamedPointFn{keys(sc)}(f)), values(sc)...)
end
