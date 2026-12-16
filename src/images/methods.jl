"""
    domainpoints(k::IntensityMap)

Returns the grid the `IntensityMap` is defined as. Note that this is nonallocating
since it lazily computes the grid.
This is useful for broadcasting a model across an abritrary grid.
"""
domainpoints(img::IntensityMap) = domainpoints(axisdims(img))


"""
    basedim(x)

Returns the plain values underneath a dim or lookup, and `x` itself for anything else.
"""
@inline basedim(x::DD.Dimension) = basedim(parent(x))
@inline basedim(x::DD.Lookups.LookupArray) = basedim(parent(x))
@inline basedim(x) = x

"""
    phasecenter(img::IntensityMap)

Computes the phase center of an intensity map. Note this is the pixels that is in
the middle of the image.
"""
function phasecenter(dims::AbstractRectiGrid)
    (; X, Y) = dims
    x0 = -(last(X) + first(X)) / 2
    y0 = -(last(Y) + first(Y)) / 2
    return (X = x0, Y = y0)
end
phasecenter(img::RectiMap) = phasecenter(axisdims(img))

# ChainRulesCore.@non_differentiable pixelsizes(img::IntensityMap)

"""
    spatialgrid(fovx, fovy, nx, ny, x0=0, y0=0; posang=0, executor=Serial(), header=NoHeader())

Constructs the `(X, Y)` grid of `nx × ny` pixels spanning a field of view `fovx × fovy`.
The points are the pixel centers, and the field of view runs from the outer edge of the
first pixel to the outer edge of the last. The image origin is shifted by (`x0`, `y0`).
Non-spatial dims (frequency, time) are appended with [`gridproduct`](@ref), e.g.
`spatialgrid(fov, fov, 64, 64) ⊗ Fr([230e9, 345e9])`.

## Arguments
 - `fovx`, `fovy`: the field of view along `X` and `Y`
 - `nx`, `ny`: the number of pixels along `X` and `Y`
 - `x0`, `y0`: the offset of the image origin

## Keyword Arguments
 - `posang=0`: the position angle of the grid, relative to the RA = 0 axis
 - `executor=Serial()`: the executor of the grid
 - `header=NoHeader()`: the header of the grid

```julia
julia> g = spatialgrid(μas2rad(250), μas2rad(250), 64, 64)

julia> gfr = g ⊗ Fr([230e9, 345e9])                          # dims (X, Y, Fr)

julia> gtifr = g ⊗ Ti([1.0, 2.0, 3.0]) ⊗ Fr([230e9, 345e9])   # dims (X, Y, Ti, Fr)
```
"""
function spatialgrid(
        fovx::Real, fovy::Real, nx::Integer, ny::Integer,
        x0::Number = zero(fovx), y0::Number = zero(fovy);
        posang::Number = zero(fovx),
        executor = Serial(), header = NoHeader()
    )
    (nx > 0 && ny > 0) || throw(ArgumentError("the number of pixels must be positive, got nx = $nx, ny = $ny"))

    psizex = fovx / nx
    psizey = fovy / ny

    xs = LinRange(-fovx / 2 + psizex / 2 - x0, fovx / 2 - psizex / 2 - x0, nx)
    ys = LinRange(-fovy / 2 + psizey / 2 - y0, fovy / 2 - psizey / 2 - y0, ny)
    return RectiGrid((X(_pixellookup(xs, psizex)), Y(_pixellookup(ys, psizey))); executor, header, posang)
end

# A fully specified lookup: `DD.format` cannot infer the traits of a bare range.
_pixellookup(r::AbstractRange, psize) = DD.Lookups.Sampled(
    r; order = DD.Lookups.ForwardOrdered(), span = DD.Lookups.Regular(psize),
    sampling = DD.Lookups.Points()
)

"""
    fieldofview(img::IntensityMap)
    fieldofview(grid::AbstractRectiGrid)

Returns a named tuple with the field of view of the image.
"""
function fieldofview(img::RectiMap)
    return fieldofview(axisdims(img))
end

pixelsizes(img::RectiMap) = pixelsizes(axisdims(img))

"""
    fluxdensity(im::IntensityMap)

Computes the flux density of an intensity map: the sum over `X` and `Y`, a map over the other
dims if there are any.
"""
fluxdensity(im::RectiMap) = sum(im; dims = (:X, :Y))
fluxdensity(im::SpatialIntensityMap) = sum(im)

"""
    centroid(im::IntensityMap)

Computes the image centroid aka the center of light of the image. Positions are the grid's
[`domainpoints`](@ref), so a grid with a position angle gives the centroid in the rotated frame.

A map on an `X`×`Y` grid gives an `SVector` `[x, y]`. A map with more dims, such as `Fr`,
gives a map of such vectors over them, with `X` and `Y` of length 1 as in [`fluxdensity`](@ref).

For polarized maps we return the centroid for Stokes I only.
"""
function centroid(im::RectiMap{<:Number})
    return eachplane(centroidof, SVector{2}, im)
end
centroid(im::StokesMap) = centroid(stokes(im, :I))

"""
    second_moment(im::IntensityMap; center=true)

Computes the image second moment tensor of the image.
By default we really return the second **cumulant** or centered
second moment, which is specified by the `center` argument. Like [`centroid`](@ref), it uses
the grid's [`domainpoints`](@ref), so a grid with a position angle gives the rotated frame.

A map with more dims than `X` and `Y` gives a map of the 2×2 tensors over them, with `X`
and `Y` of length 1 as in [`fluxdensity`](@ref).

For polarized maps we return the second moment for Stokes I only.
"""
function second_moment(im::RectiMap{<:Number}; center = true)
    return eachplane(center ? centered : uncentered, SMatrix{2, 2}, im)
end
second_moment(im::StokesMap; center = true) = second_moment(stokes(im, :I); center)

centroidof(c, M) = c
centered(c, M) = M - c * c'
uncentered(c, M) = M

# `f(c, M)` of the centroid `c` and the second moment `M` about the origin of each `X`×`Y`
# plane of `im`, in the frame of the grid's `domainpoints`, from one pass over the image: the
# one result of type `E` for an `X`×`Y` map, else a map of them over the other dims, with `X`
# and `Y` of length 1 as in `fluxdensity`.
function eachplane(f::F, ::Type{E}, im::RectiMap) where {F, E}
    g = axisdims(im)
    # A traced loop cannot carry a range: Reactant traces its integer fields.
    x = collect(basedim(dims(g)[1]))
    y = collect(basedim(dims(g)[2]))
    # In units of `l`: the squares of coordinates in radians can underflow in Float32.
    l = max(maximum(abs, x), maximum(abs, y))
    l = iszero(l) ? one(l) : l
    x, y = x / l, y / l
    I = planestack(baseimage(im))
    Base.require_one_based_indexing(I)
    R = convert(SMatrix{2, 2, eltype(I)}, rotmat(g))
    out = similar(I, size(I, 3), ncomponents(E))
    @trace track_numbers = false for k in 1:size(I, 3)
        c, M = planemoments(I, k, x, y, R)
        r = components(f(convert(eltype(I), l) * c, convert(eltype(I), l^2) * M))
        for m in eachindex(r)
            rsetindex!(out, r[m], k, m)
        end
    end
    return planeresult(E, out, im)
end

# The centroid and the second moment about the origin of the plane `I[:, :, k]`, whose
# points are `R * [x[i], y[j]]`, from one pass over it.
function planemoments(I, k, x, y, R)
    s00 = zero(eltype(I))
    s10 = zero(eltype(I))
    s01 = zero(eltype(I))
    s20 = zero(eltype(I))
    s11 = zero(eltype(I))
    s02 = zero(eltype(I))
    @trace track_numbers = false for j in 1:size(I, 2)
        a0 = zero(eltype(I))
        a1 = zero(eltype(I))
        a2 = zero(eltype(I))
        @trace track_numbers = false for i in 1:size(I, 1)
            v = rgetindex(I, i, j, k)
            xi = convert(eltype(I), rgetindex(x, i))
            a0 += v
            a1 += v * xi
            a2 += v * xi^2
        end
        yj = convert(eltype(I), rgetindex(y, j))
        s00 += a0
        s10 += a1
        s01 += a0 * yj
        s20 += a2
        s11 += a1 * yj
        s02 += a0 * yj^2
    end
    c = R * SVector(s10, s01) / s00
    M = R * SMatrix{2, 2}(s20, s11, s11, s02) * R' / s00
    return c, M
end

# `A` as an array of its leading two dims by all the others.
planestack(A) = reshape(A, size(A, 1), size(A, 2), :)

function planeresult(::Type{E}, out, ::RectiMap{<:Any, 2}) where {E}
    return fromcomponents(E, ntuple(m -> rgetindex(out, 1, m), Val(ncomponents(E))))
end

function planeresult(::Type{E}, out, im::RectiMap) where {E}
    rdims = DD.reducedims(im, (:X, :Y))
    data = reshape(out, map(length, rdims)..., size(out, 2))
    return DD.rebuild(im, FieldDimArray{E, ndims(im)}(data), rdims)
end
