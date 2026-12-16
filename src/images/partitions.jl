DD.@dim PT "Ti partition"
DD.@dim PF "Fr partition"

# `a` cut along its dim `d` into `ranges`, each padded to the longest with its entry of
# `pads`; the partitions form a new last dim. One range is all of the dim.
function cutpad(a, d, ranges, pads)
    Base.require_one_based_indexing(a)
    whole = length(ranges) == 1
    M = whole ? size(a, d) : maximum(length, ranges)
    out = similar(a, ntuple(i -> i == d ? M : size(a, i), ndims(a))..., length(ranges))
    for (p, r) in pairs(ranges)
        piece = selectdim(out, ndims(out), p)
        fill!(piece, pads[p])
        selectdim(piece, d, whole ? Colon() : (1:length(r))) .= selectdim(a, d, whole ? Colon() : r)
    end
    return out
end

# The inverse of `cutpad`: the partitions in the last dim of `a` joined along its dim `d`.
function joincuts(a, d, ranges)
    Base.require_one_based_indexing(a)
    whole = length(ranges) == 1
    out = similar(a, ntuple(i -> i == d && !whole ? sum(length, ranges) : size(a, i), ndims(a) - 1))
    for (p, r) in pairs(ranges)
        selectdim(out, d, whole ? Colon() : r) .= selectdim(selectdim(a, ndims(a), p), d, whole ? Colon() : (1:length(r)))
    end
    return out
end

"""
    AbstractPartitionScheme

A rule for where a `ShardLayout` key (`Ti` or `Fr`) cuts a visibility domain into
partitions. [`todevice`](@ref) takes one per key in its `partition` keyword.

A scheme `S <: AbstractPartitionScheme` implements

- [`cutranges`](@ref)`(::S, v, n)`: the host index range of each of the `n` partitions.

and optionally

- [`padvalues`](@ref)`(::S, c, n)`: the key coordinate's value in the padding of each
  partition. It defaults to the coordinate's first value.
- [`requiresvalues`](@ref)`(::S)`: whether the scheme needs the key's values. It defaults to
  `true`.

The schemes of ComradeBase are [`BalancedPartition`](@ref) and [`PlanePartition`](@ref).
"""
abstract type AbstractPartitionScheme end

"""
    cutranges(scheme::AbstractPartitionScheme, v, n)

Return a `Vector{UnitRange{Int}}` with the range of host indices of each of the `n`
partitions that `scheme` cuts the values `v` into. `v` holds the key's values along the dim
it cuts, in host order: the key's coordinate, else its dim's lookup, else the record numbers
when `requiresvalues(scheme)` is `false`. The ranges must not overlap and must cover the
indices of `v`; a partition may be empty.
"""
function cutranges end

"""
    padvalues(scheme::AbstractPartitionScheme, c, n)

Return the `n` values that the key coordinate `c` holds in the padding of each partition.
"""
padvalues(::AbstractPartitionScheme, c, n) = fill(first(c), n)

"""
    requiresvalues(scheme::AbstractPartitionScheme)

Whether `scheme` needs the key's values. A scheme that does not is given the record numbers
when the domain has neither a coordinate nor a dim of the key's name.
"""
requiresvalues(::AbstractPartitionScheme) = true

"""
    BalancedPartition()

Cuts the entries into partitions of nearly equal size, keeping equal values (a time stamp)
together. The values must be in increasing or decreasing order.
"""
struct BalancedPartition <: AbstractPartitionScheme end

requiresvalues(::BalancedPartition) = false

# A value goes to the partition its middle entry falls in when the entries are split evenly.
function cutranges(::BalancedPartition, v, n)
    rev = !issorted(v)
    rev && !issorted(v; rev) && throw(
        ArgumentError("`BalancedPartition` needs the values it cuts in increasing or decreasing order; sort the data by them")
    )
    N = length(v)
    partition = map(t -> (n * (searchsortedfirst(v, t; rev) - 1 + searchsortedlast(v, t; rev))) ÷ (2N) + 1, v)
    return UnitRange{Int}[searchsorted(partition, p) for p in 1:n]
end

"""
    PlanePartition(planes::DimensionalData.Dimension)

Cuts the entries by the image planes they lie in (see [`frameindex`](@ref)): the planes are
split evenly into runs, one per partition, and an entry belongs to the run of its plane.
The number of planes must be a multiple of the number of partitions, and the entries must
be ordered so that each run's entries are contiguous. `todevice` uses it for a dual domain
whose image has planes along a key that the layout splits.
"""
struct PlanePartition{D <: DD.Dimension} <: AbstractPartitionScheme
    planes::D
end

function cutranges(s::PlanePartition, v, n)
    pd = s.planes
    length(pd) % n == 0 || throw(
        ArgumentError("the image's `$(DD.name(pd))` dim has $(length(pd)) planes, which do not split evenly over its $n partitions")
    )
    partition = cld.(frameindex(pd, v), length(pd) ÷ n)
    rev = !issorted(partition)
    rev && !issorted(partition; rev) && throw(
        ArgumentError("`PlanePartition` needs the values it cuts and the image's `$(DD.name(pd))` planes in increasing or decreasing order")
    )
    return UnitRange{Int}[searchsorted(partition, p; rev) for p in 1:n]
end

# A value inside the first plane of each partition's run.
padvalues(s::PlanePartition, c, n) = _insideplanes(s.planes)[1:(length(s.planes) ÷ n):end]

"""
    partitiondomain(vis::StructuredDomain, nparts::NamedTuple, schemes::NamedTuple)

Return the host domain `vis` laid out in partitions as described in [`todevice`](@ref).
`nparts.Ti` and `nparts.Fr` are the numbers of partitions of the two keys, and
`schemes.Ti`, `schemes.Fr` their [`AbstractPartitionScheme`](@ref)s.
"""
function partitiondomain(vis::StructuredDomain, nparts::NamedTuple{(:Ti, :Fr)}, schemes::NamedTuple{(:Ti, :Fr)})
    names = keys(vis)
    cut = map(k -> cutdim(names, k), (Ti = :Ti, Fr = :Fr))
    cut.Ti === cut.Fr && nparts.Ti > 1 && nparts.Fr > 1 && throw(
        ArgumentError("`Ti` and `Fr` both split the visibility domain's records over devices, which is not supported; split one of them, or give the domain an `Fr` dim")
    )
    cuts = map((k, n, scheme) -> partitioncuts(vis, k, n, scheme), (Ti = :Ti, Fr = :Fr), nparts, schemes)
    localdims = map(dims(vis)) do dm
        k = findfirst(k -> cut[k] === DD.name(dm) && nparts[k] > 1, (:Ti, :Fr))
        return isnothing(k) ? dm : DD.basetypeof(dm)(Base.OneTo(maximum(length, cuts[k])))
    end
    # A cut dim's lookup becomes local, so its values move to a coordinate.
    keyed = filter(k -> cut[k] === k && nparts[k] > 1 && !haskey(coords(vis), k), (:Ti, :Fr))
    keycoords = NamedTuple{keyed}(map(k -> parent(DD.lookup(DD.dims(dims(vis), k))) => (k,), keyed))
    cs = merge(map(Pair, coords(vis), coordspans(vis)), keycoords, (; valid = validcoord(vis, values(cut))))
    # Each coordinate is cut along the cut dims it spans, and gains the partition dim of each.
    placed = map(keys(cs), values(cs)) do name, (c, span)
        for (k, P) in pairs((Ti = :PT, Fr = :PF))
            d = findfirst(==(cut[k]), span)
            isnothing(d) && continue
            pads = name === k ? padvalues(schemes[k], c, nparts[k]) : fill(padvalue(name, c), nparts[k])
            c = cutpad(c, d, cuts[k], pads)
            span = (span..., P)
        end
        return c => span
    end
    pdims = (localdims..., PT(cuts.Ti), PF(cuts.Fr))
    return StructuredDomain(
        pdims; executor = executor(vis), header = header(vis), refdims = refdims(vis), NamedTuple{keys(cs)}(placed)...
    )
end

# The value the coordinate `c` named `name` holds in padding.
function padvalue(name, c)
    name in (:U, :V, :W) && return zero(eltype(c))
    name === :valid && return false
    return first(c)
end

# The dim that the key `k` cuts in a domain with dims `names`: the dim `k`, or else `Rec`.
cutdim(names, k) = k in names ? k : :Rec
cutposition(names, k) = findfirst(==(cutdim(names, k)), names)::Int

partitionranges(pdims::Tuple, P) = parent(DD.lookup(DD.dims(pdims, P)))

# The host index range of each of the `n` partitions that `scheme` cuts `vis` into along the
# key `k`.
function partitioncuts(vis::StructuredDomain, k, n, scheme)
    N = length(DD.dims(dims(vis), cutdim(keys(vis), k)))
    isone(n) && return UnitRange{Int}[1:N]
    ranges = convert(Vector{UnitRange{Int}}, cutranges(scheme, cutvalues(vis, k, scheme), n))
    length(ranges) == n && sort!(reduce(vcat, ranges)) == 1:N || throw(
        ArgumentError("the `$k` partitions $ranges of `$(nameof(typeof(scheme)))` are not $n ranges that cover the $N entries once")
    )
    return ranges
end

# The values the key `k` orders along the dim it cuts: its coordinate, its dim's lookup, or
# without either, the record numbers.
function cutvalues(vis::StructuredDomain, k, scheme)
    cs = coords(vis)
    a = cutdim(keys(vis), k)
    if haskey(cs, k)
        coordspans(vis)[k] == (a,) || throw(
            ArgumentError("splitting `$k` over devices needs the visibility domain's `$k` coordinate to span only `$a`, got $(coordspans(vis)[k])")
        )
        return cs[k]
    end
    a === k && return parent(DD.lookup(DD.dims(dims(vis), k)))
    requiresvalues(scheme) && throw(
        ArgumentError("`$(nameof(typeof(scheme)))` cuts `$k` by its values, but the visibility domain has no `$k` coordinate")
    )
    return Base.OneTo(length(DD.dims(dims(vis), :Rec)))
end

# The coordinate `name` of the partitioned domain `vis` on the host, in host order.
function hostcoord(vis::StructuredDomain, name)
    c = Array(coords(vis)[name])
    span = coordspans(vis)[name]
    names = keys(vis)[1:(end - 2)]
    for (k, P) in ((:Fr, :PF), (:Ti, :PT))
        P in span || continue
        c = joincuts(c, findfirst(==(cutdim(names, k)), span)::Int, partitionranges(dims(vis), P))
    end
    return c
end

# Throws unless the partitioned domain `vis` is cut along the key `k`, with partition dim
# `P`, as `scheme` cuts it into `n` partitions.
function checkcuts(vis::StructuredDomain, k, P, scheme, n)
    ranges = partitionranges(dims(vis), P)
    mismatch = ArgumentError("the visibility domain's `$k` partitions are not those of `$(nameof(typeof(scheme)))`; place the host domain instead")
    length(ranges) == n || throw(mismatch)
    isone(n) && return nothing
    haskey(coords(vis), k) || !requiresvalues(scheme) || throw(mismatch)
    v = haskey(coords(vis), k) ? hostcoord(vis, k) : Base.OneTo(sum(length, ranges))
    ranges == cutranges(scheme, v, n) || throw(mismatch)
    return nothing
end

# Any cut serves where a balanced one is asked for.
checkcuts(vis::StructuredDomain, k, P, ::BalancedPartition, n) = nothing

# For each plane of the dim `pd`, a coordinate inside it and no other: the midpoint of its
# interval, or its value.
_insideplanes(pd) = _insideplanes(DD.Lookups.sampling(DD.lookup(DD.format(pd))), DD.lookup(DD.format(pd)))
_insideplanes(::DD.Lookups.Intervals, l) = map(b -> sum(b) / 2, DD.Lookups.intervalbounds(l))
_insideplanes(::Any, l) = collect(l)

# `d`'s `valid` coordinate, or all `true`, repeated along the dims `along` it does not span,
# with its span.
function validcoord(d::StructuredDomain, along)
    old = haskey(coords(d), :valid) ? coordspans(d).valid : ()
    span = filter(n -> n in along || n in old, keys(d))
    sz = map(n -> length(DD.dims(dims(d), n)), span)
    valid = Array{Bool}(undef, sz)
    valid .= isempty(old) ? true : reshape(coords(d).valid, map((n, l) -> n in old ? l : 1, span, sz))
    return valid => span
end

function tohost(x::RectiMap, g::AbstractRectiGrid)
    dims(axisdims(x)) == dims(g) || throw(
        DimensionMismatch("the map's dims must equal the grid's dims; got $(dims(axisdims(x))) and $(dims(g))")
    )
    return IntensityMap(hostarray(baseimage(x)), g, refdims(x), DD.name(x))
end

function tohost(x::StructuredMap, d::StructuredDomain)
    pdims = dims(axisdims(x))
    DD.hasdim(pdims, PT) || throw(
        ArgumentError("the map is not laid out in partitions; `tohost(x, d)` takes a map placed with `todevice` and a `ShardLayout`")
    )
    vals = joinpartitions(hostarray(baseimage(x)), pdims)
    size(vals) == size(d) || throw(DimensionMismatch("the map was placed from a domain of size $(size(vals)), not $(size(d))"))
    return IntensityMap(vals, d, refdims(x), DD.name(x))
end

# The values `a` over the dims `pdims` of a placed domain joined in host order.
function joinpartitions(a, pdims::Tuple)
    names = map(DD.name, pdims)
    channels = joincuts(a, cutposition(names, :Fr), partitionranges(pdims, PF))
    return joincuts(channels, cutposition(names, :Ti), partitionranges(pdims, PT))
end

"""
    PartitionedArray(values, pdims)

The array `values` over the dims `pdims` of a [`StructuredDomain`](@ref) placed by
[`todevice`](@ref), read over the dims of the host domain it was placed from: in host order and
without padding. `parent(x)` is `values`, and [`hostorder`](@ref)`(x)` an ordinary array of the
elements.
"""
struct PartitionedArray{T, N, A <: AbstractArray{T}, I <: AbstractArray{Int, N}} <: AbstractArray{T, N}
    parent::A
    index::I
end

function PartitionedArray(values::AbstractArray, pdims::Tuple)
    size(values) == map(length, pdims) || throw(
        DimensionMismatch("the values have size $(size(values)), but the placed dims have size $(map(length, pdims))")
    )
    return PartitionedArray(values, joinpartitions(LinearIndices(values), pdims))
end

Base.parent(x::PartitionedArray) = x.parent
Base.size(x::PartitionedArray) = size(x.index)
Base.getindex(x::PartitionedArray, I...) = readhost(x, to_indices(x, I)...)
readhost(x::PartitionedArray, i::Int...) = x.parent[x.index[i...]]
readhost(x::PartitionedArray, I...) = hostorder(x)[I...]
Base.Broadcast.broadcastable(x::PartitionedArray) = hostorder(x)
Base.Array(x::PartitionedArray) = Array(hostorder(x))

"""
    hostview(values, dims)

`values` over the dims `dims` of a domain, read in host order: a [`PartitionedArray`](@ref) when
the domain is laid out in partitions, else `values`.
"""
hostview(values, dims::Tuple) = DD.hasdim(dims, PT) ? PartitionedArray(values, dims) : values

"""
    hostorder(x)

The elements of a [`PartitionedArray`](@ref) as an ordinary array in host order; any other `x`
is returned as it is.
"""
hostorder(x) = x
hostorder(x::PartitionedArray) = reorder(readable(x.parent), x.index)

reorder(a, index) = a[index]
function reorder(a::FieldDimArray{T}, index) where {T}
    dense = reshape(parent(a), length(a), :)[vec(index), :]
    return FieldDimArray{T}(reshape(dense, size(index)..., size(parent(a))[(ndims(a) + 1):end]...))
end

# `a`, or a host copy of it if `a` cannot be indexed where it is.
readable(a) = a

# A host copy of `v`; a `FieldDimArray` keeps its layout.
hostarray(v) = Array(v)
hostarray(v::FieldDimArray{T}) where {T} = FieldDimArray{T}(hostarray(parent(v)))

# The values of `x` laid out on the points of `d`, with `pad` in the padding.
function partitionvalues(x::DD.AbstractDimArray, d::StructuredDomain, pad)
    names = map(DD.name, dims(x))
    tr = partitionranges(dims(d), PT)
    fr = partitionranges(dims(d), PF)
    keys(d) == (names..., :PT, :PF) || throw(
        DimensionMismatch("the domain's dims $(keys(d)) must be the map's dims $names followed by `PT` and `PF`")
    )
    td = cutposition(names, :Ti)
    fd = cutposition(names, :Fr)
    iscut(i) = (i == td && length(tr) > 1) || (i == fd && length(fr) > 1)
    all(i -> iscut(i) || DD.lookup(dims(x, i)) == DD.lookup(dims(d)[i]), 1:ndims(x)) || throw(
        DimensionMismatch("the map's dims $(dims(x)) are not the dims the domain was placed from")
    )
    sum(length, tr) == size(x, td) && sum(length, fr) == size(x, fd) || throw(
        DimensionMismatch("the domain was placed from $(sum(length, tr)) entries along `$(names[td])` and $(sum(length, fr)) along `$(names[fd])`, but the map has size $(size(x))")
    )
    records = cutpad(parent(x), td, tr, fill(pad, length(tr)))
    return cutpad(records, fd, fr, fill(pad, length(fr)))
end

# For each entry of a host array with dims `dims`, its index in an array laid out on the
# partitioned domain `d`.
function placedindex(dims, d::StructuredDomain)
    host = LinearIndices(map(length, dims))
    value = partitionvalues(DD.DimArray(collect(host), dims), d, 0)
    placed = similar(host, CartesianIndex{ndims(value)})
    for I in CartesianIndices(value)
        iszero(value[I]) || (placed[value[I]] = I)
    end
    return placed
end
