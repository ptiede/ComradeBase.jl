"""
    _blockdomain(vis::StructuredDomain, pdims::Tuple, nblocks::Tuple)

Returns `vis` laid out for image planes split into blocks: plane dim `pdims[k]` into
`nblocks[k]` blocks of consecutive planes. Each point belongs to the block of the planes its
coordinate named like `pdims[k]` falls in. Blocks are numbered row-major over `pdims`, and
the points of block `b` fill the `b`-th of `prod(nblocks)` equal ranges of `Rec`, in their
order in `vis`, with padding slots at the end of each range. The `Rec` lookup holds each
slot's original `Rec` value, `0` for padding. The `valid` coordinate spans `Rec` and is
`false` in padding slots, which also have zero baselines and a block coordinate inside the
block's first plane.
"""
function _blockdomain(vis::StructuredDomain, pdims::Tuple, nblocks::Tuple)
    records = parent(DD.lookup(first(dims(vis))))
    any(iszero, records) && throw(
        ArgumentError("the visibility domain's `Rec` lookup contains 0, which marks padding slots; blocking needs a domain whose points are all real")
    )
    vis = _recordvalid(vis)
    cs = coords(vis)
    Base.require_one_based_indexing(records, values(cs)..., map(DD.lookup, pdims)...)
    sp = coordspans(vis)
    names = map(DD.name, pdims)
    perblock = map(pdims, nblocks) do pd, n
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
    planeblocks = map((pd, q) -> cld.(frameindex(pd, cs[DD.name(pd)]), q), pdims, perblock)
    L = LinearIndices(reverse(nblocks))
    block = map(j -> L[reverse(map(b -> b[j], planeblocks))...], eachindex(first(planeblocks)))
    order = sortperm(block)

    counts = zeros(Int, length(L))
    for b in block
        counts[b] += 1
    end
    Mb = maximum(counts)
    slots = zeros(Int, Mb * length(L))
    k = firstindex(order)
    for b in eachindex(counts), i in 1:counts[b]
        slots[(b - 1) * Mb + i] = order[k]
        k += 1
    end
    pads = findall(==(0), slots)
    src = copy(slots)
    prev = first(order)
    for s in eachindex(src)
        src[s] == 0 ? (src[s] = prev) : (prev = src[s])
    end
    blockindex = CartesianIndices(reverse(nblocks))
    # The offset of the first plane of the block holding slot `s`, along plane dim `q`.
    firstplane(s, q) = (reverse(Tuple(blockindex[cld(s, Mb)]))[q] - 1) * perblock[q]

    newcs = map(keys(cs), values(cs), values(sp)) do k, c, span
        p = findfirst(==(:Rec), span)
        p === nothing && return c
        a = c[ntuple(i -> i == p ? src : Colon(), ndims(c))...]
        if k in (:U, :V, :W)
            fill!(selectdim(a, p, pads), zero(eltype(a)))
        elseif k === :valid
            fill!(selectdim(a, p, pads), false)
        elseif k in names
            q = findfirst(==(k), names)
            l = DD.lookup(DD.format(pdims[q]))
            inside = _insideplanes(DD.Lookups.sampling(l), l)
            for s in pads
                a[s] = inside[firstplane(s, q) + 1]
            end
        end
        return a
    end
    recorddim = Rec([s == 0 ? zero(eltype(records)) : records[s] for s in slots])
    newdims = (recorddim, Base.tail(dims(vis))...)
    spanned = map(Pair, NamedTuple{keys(cs)}(newcs), sp)
    blocked = StructuredDomain(newdims; executor = executor(vis), header = header(vis), spanned...)
    return rebuild(blocked; refdims = refdims(vis))
end

# For each plane of `l`, a coordinate inside it and no other: the midpoint of its interval,
# or its value.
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

# The linear index in values laid out on the points of `d` of each value over the dims `points`
# of the domain `d` was placed from.
function _slots(points::Tuple, d::StructuredDomain)
    blocked = parent(DD.lookup(first(dims(d))))
    at = Dict(v => s for (s, v) in pairs(blocked) if !iszero(v))
    records = parent(DD.lookup(first(points)))
    L = LinearIndices(size(d))
    return map(I -> L[at[records[I[1]]], Base.tail(Tuple(I))...], CartesianIndices(map(length, points)))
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
    at = Dict(v => s for (s, v) in pairs(parent(DD.lookup(first(dims(xd))))) if !iszero(v))
    records = parent(DD.lookup(first(dims(d))))
    all(n -> haskey(at, n), records) || throw(
        ArgumentError("the map is not defined on the points of the domain: its `Rec` lookup must hold each of the domain's `Rec` values")
    )
    vals = hostarray(baseimage(x))
    Base.require_one_based_indexing(vals)
    rest = ntuple(_ -> Colon(), ndims(vals) - 1)
    return IntensityMap(vals[map(n -> at[n], records), rest...], d, refdims(x), DD.name(x))
end

# A host copy of `v`; a `FieldDimArray` keeps its layout.
hostarray(v) = Array(v)
hostarray(v::FieldDimArray{T}) where {T} = FieldDimArray{T}(hostarray(parent(v)))

# The values of `x` laid out on the points of `d`, with `pad` in the padding slots.
function _blockvalues(x::DD.AbstractDimArray, d::StructuredDomain, pad)
    xdims = dims(x)
    map(DD.name, xdims) == keys(d) && Base.tail(xdims) == Base.tail(dims(d)) || throw(
        DimensionMismatch("the map's dims $(map(DD.name, xdims)) must equal the domain's dims $(keys(d)), apart from the `Rec` lookup")
    )
    slots = parent(DD.lookup(first(dims(d))))
    real = findall(!=(0), slots)
    records = parent(DD.lookup(first(xdims)))
    at = Dict(v => i for (i, v) in pairs(records))
    length(at) == length(records) == length(real) && all(s -> haskey(at, slots[s]), real) || throw(
        ArgumentError("the map is not defined on the points of the domain: its `Rec` lookup must hold each of the domain's `Rec` values other than 0 (padding) once")
    )
    v = parent(x)
    Base.require_one_based_indexing(v)
    y = similar(v, (length(slots), Base.tail(size(v))...))
    copyto!(selectdim(y, 1, real), selectdim(v, 1, map(s -> at[slots[s]], real)))
    fill!(selectdim(y, 1, findall(==(0), slots)), pad)
    return y
end
