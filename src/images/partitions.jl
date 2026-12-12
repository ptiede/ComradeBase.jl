"""
    partitiondomain(vis::StructuredDomain, pdims::Tuple, npartitions::Tuple)
    partitiondomain(vis::StructuredDomain, npartitions::Integer)

Return the host domain `vis` grouped into partitions as described in [`todevice`](@ref): by
image plane, plane dim `pdims[k]` split into `npartitions[k]` runs of planes with partitions numbered
row-major, or into `npartitions` partitions of whole time stamps.
"""
function partitiondomain(vis::StructuredDomain, pdims::Tuple, npartitions::Tuple)
    cs = coords(vis)
    sp = coordspans(vis)
    Base.require_one_based_indexing(map(DD.lookup, pdims)...)
    perpartition = map(pdims, npartitions) do pd, n
        k = DD.name(pd)
        haskey(cs, k) || throw(
            ArgumentError("the image's `$k` planes are split over devices, but the visibility domain has no `$k` coordinate to assign its points to them")
        )
        sp[k] == (:Rec,) || throw(
            ArgumentError("the image's `$k` planes are split over devices, so the visibility domain's `$k` coordinate must span only `Rec`, got $(sp[k])")
        )
        length(pd) % n == 0 || throw(
            ArgumentError("the image's `$k` dim has $(length(pd)) planes, which do not split evenly over its $n shards")
        )
        length(pd) ÷ n
    end
    # Row-major over `pdims`: `Rec` is split over their mesh axes in this order, the first slowest.
    C = CartesianIndices(reverse(npartitions))
    L = LinearIndices(C)
    planepartition = map((pd, q) -> cld.(frameindex(pd, cs[DD.name(pd)]), q), pdims, perpartition)
    partition = map(j -> L[reverse(map(b -> b[j], planepartition))...], eachindex(first(planepartition)))
    inside = map(_insideplanes, pdims)
    padding = map(vec(C)) do I
        firstplanes = map((v, q, i) -> v[(i - 1) * q + 1], inside, perpartition, reverse(Tuple(I)))
        return NamedTuple{map(DD.name, pdims)}(firstplanes)
    end
    return layoutpartitions(vis, partition, padding)
end

function partitiondomain(vis::StructuredDomain, npartitions::Integer)
    cs = coords(vis)
    haskey(cs, :Ti) && coordspans(vis).Ti != (:Rec,) && throw(
        ArgumentError("`Rec` is split over devices with each time stamp on one device, so the visibility domain's `Ti` coordinate must span only `Rec`, got $(coordspans(vis).Ti)")
    )
    stamps = haskey(cs, :Ti) ? cs.Ti : Base.OneTo(first(size(vis)))
    sorted = sort(stamps)
    N = length(sorted)
    # A stamp goes to the partition its middle point falls in when the sorted points are split evenly.
    partition = map(t -> (npartitions * (searchsortedfirst(sorted, t) - 1 + searchsortedlast(sorted, t))) ÷ (2N) + 1, stamps)
    return layoutpartitions(vis, partition, fill((;), npartitions))
end

# `vis` with point `j` in partition `partition[j]`; the padding of partition `b` takes the coordinates `padding[b]`.
function layoutpartitions(vis::StructuredDomain, partition, padding)
    records = parent(DD.lookup(first(dims(vis))))
    any(iszero, records) && throw(
        ArgumentError("the visibility domain's `Rec` lookup contains 0, which marks padding slots; partitioning needs a domain whose points are all real")
    )
    allunique(records) || throw(ArgumentError("the visibility domain's `Rec` lookup repeats values; partitioning needs one `Rec` value per point"))
    vis = _recordvalid(vis)
    cs = coords(vis)
    sp = coordspans(vis)
    Base.require_one_based_indexing(records, partition, values(cs)...)
    order = sortperm(partition)
    sortedpartitions = partition[order]
    members = map(b -> view(order, searchsorted(sortedpartitions, b)), eachindex(padding))
    Mb = maximum(length, members)
    filled = vec([i <= length(m) for i in 1:Mb, m in members])
    # Padding rereads its partition's last point.
    src = vec([isempty(m) ? 1 : m[min(i, end)] for i in 1:Mb, m in members])
    pads = findall(!, filled)
    newcs = map(keys(cs), values(cs), values(sp)) do k, c, span
        p = findfirst(==(:Rec), span)
        p === nothing && return c
        a = c[ntuple(i -> i == p ? src : Colon(), ndims(c))...]
        if k in (:U, :V, :W)
            fill!(selectdim(a, p, pads), zero(eltype(a)))
        elseif k === :valid
            fill!(selectdim(a, p, pads), false)
        elseif haskey(first(padding), k)
            for s in pads
                a[s] = padding[cld(s, Mb)][k]
            end
        end
        return a
    end
    recorddim = Rec(ifelse.(filled, records[src], zero(eltype(records))))
    spanned = map(Pair, NamedTuple{keys(cs)}(newcs), sp)
    partitioned = StructuredDomain((recorddim, Base.tail(dims(vis))...); executor = executor(vis), header = header(vis), spanned...)
    return rebuild(partitioned; refdims = refdims(vis))
end

# For each plane of the dim `pd`, a coordinate inside it and no other: the midpoint of its
# interval, or its value.
_insideplanes(pd) = _insideplanes(DD.Lookups.sampling(DD.lookup(DD.format(pd))), DD.lookup(DD.format(pd)))
_insideplanes(::DD.Lookups.Intervals, l) = map(b -> sum(b) / 2, DD.Lookups.intervalbounds(l))
_insideplanes(::Any, l) = collect(l)

# `d` with a `valid` coordinate spanning `Rec` and the dims the given one spans: the given
# one, repeated along `Rec`, or all `true`.
function _recordvalid(d::StructuredDomain)
    cs = coords(d)
    old = haskey(cs, :valid) ? coordspans(d).valid : ()
    :Rec in old && return d
    span = filter(n -> n === :Rec || n in old, keys(d))
    sz = map(n -> size(d)[findfirst(==(n), keys(d))], span)
    valid = Array{Bool}(undef, sz)
    valid .= haskey(cs, :valid) ? reshape(cs.valid, map((n, l) -> n in old ? l : 1, span, sz)) : true
    spanned = merge(map(Pair, cs, coordspans(d)), (; valid = valid => span))
    withvalid = StructuredDomain(dims(d); executor = executor(d), header = header(d), spanned...)
    return rebuild(withvalid; refdims = refdims(d))
end

# The slot of the `Rec` dim `partitioned` that holds each record of the `Rec` dim `host`; 0 in the
# lookup of `partitioned` marks padding.
function hostslots(partitioned, host)
    at = Dict(r => s for (s, r) in pairs(parent(DD.lookup(partitioned))) if !iszero(r))
    records = parent(DD.lookup(host))
    all(r -> haskey(at, r), records) || throw(
        ArgumentError("the `Rec` lookup laid out in partitions must hold each `Rec` value of the host domain; it lacks $(filter(r -> !haskey(at, r), records))")
    )
    return map(r -> at[r], records)
end

# The linear index in values laid out on the points of `d` of each value over the dims `points`
# of the domain `d` was placed from.
function _slots(points::Tuple, d::StructuredDomain)
    Base.tail(map(length, points)) == Base.tail(size(d)) || throw(
        DimensionMismatch("the dims after `Rec` must have equal lengths; got $(map(length, points)) and $(size(d))")
    )
    L = LinearIndices(size(d))
    return L[hostslots(first(dims(d)), first(points)), ntuple(_ -> Colon(), ndims(L) - 1)...]
end

function tohost(x::RectiMap, g::AbstractRectiGrid)
    dims(axisdims(x)) == dims(g) || throw(
        DimensionMismatch("the map's dims must equal the grid's dims; got $(dims(axisdims(x))) and $(dims(g))")
    )
    return IntensityMap(hostarray(baseimage(x)), g, refdims(x), DD.name(x))
end

function tohost(x::StructuredMap, d::StructuredDomain)
    xd = axisdims(x)
    keys(xd) == keys(d) && Base.tail(dims(xd)) == Base.tail(dims(d)) || throw(
        DimensionMismatch("the map's dims $(keys(xd)) must equal the domain's dims $(keys(d)), apart from the `Rec` lookup")
    )
    vals = hostarray(baseimage(x))
    slot = hostslots(first(dims(xd)), first(dims(d)))
    return IntensityMap(vals[slot, ntuple(_ -> Colon(), ndims(vals) - 1)...], d, refdims(x), DD.name(x))
end

# A host copy of `v`; a `FieldDimArray` keeps its layout.
hostarray(v) = Array(v)
hostarray(v::FieldDimArray{T}) where {T} = FieldDimArray{T}(hostarray(parent(v)))

# The values of `x` laid out on the points of `d`, with `pad` in the padding slots.
function partitionvalues(x::DD.AbstractDimArray, d::StructuredDomain, pad)
    xdims = dims(x)
    map(DD.name, xdims) == keys(d) && Base.tail(xdims) == Base.tail(dims(d)) || throw(
        DimensionMismatch("the map's dims $(map(DD.name, xdims)) must equal the domain's dims $(keys(d)), apart from the `Rec` lookup")
    )
    slot = hostslots(first(dims(d)), first(xdims))
    allunique(slot) && length(slot) == count(!iszero, DD.lookup(first(dims(d)))) || throw(
        ArgumentError("the map is not defined on the points of the domain: its `Rec` lookup must hold each of the domain's `Rec` values other than 0 (padding) once")
    )
    v = parent(x)
    y = fill!(similar(v, (first(size(d)), Base.tail(size(v))...)), pad)
    y[slot, ntuple(_ -> Colon(), ndims(v) - 1)...] = v
    return y
end
