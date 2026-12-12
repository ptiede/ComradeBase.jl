export Serial, ThreadsEx, ReactantEx, ShardLayout, todevice, tohost

"""
    Serial()

Uses serial execution when computing the intensitymap or visibilitymap
"""
struct Serial end

"""
    ThreadsEx(scheduler::Symbol = :dynamic)

Uses Julia's Threads @threads macro when computing the intensitymap or visibilitymap.
You can choose from Julia's various schedulers by passing the scheduler as a parameter.
The default is :dynamic, but it isn't considered part of the stable API and may change
at any moment.
"""
struct ThreadsEx{S} end
ThreadsEx() = ThreadsEx(:dynamic)
ThreadsEx(s) = ThreadsEx{s}()

"""
    ReactantEx()
    ReactantEx(layout::ShardLayout)

Uses Reactant.jl for execution when computing the intensitymap or visibilitymap. Specifying
this is usually unnecessary, since ComradeBase switches to this backend automatically
when it detects that it is inside a Reactant tracing context.

A domain placed on devices with [`todevice`](@ref) has the second form, which records the
layout it was placed with; `todevice(map, domain)` places maps on the domain with it.
"""
struct ReactantEx{L}
    layout::L
end
ReactantEx() = ReactantEx(nothing)

"""
    ShardLayout(mesh; axes...)

Describes how to place an object on a device `mesh`. Each keyword maps a dimension name of
the object (`X`, `Y`, `Ti`, `Fr`, ...) to the name of a mesh axis, or to a tuple of mesh-axis
names, along which that dimension is split. Dimensions that are not named are replicated.
The `mesh` is not inspected here; [`todevice`](@ref) requires it to be a
`Reactant.Sharding.Mesh`.

```julia
layout = ShardLayout(mesh; Ti = :t, Fr = :f)
```
"""
struct ShardLayout{M, A <: NamedTuple}
    mesh::M
    axes::A
    function ShardLayout{M, A}(mesh, axes) where {M, A <: NamedTuple}
        isempty(axes) && throw(ArgumentError("ShardLayout requires at least one dimension => mesh-axis assignment, e.g. `ShardLayout(mesh; X = :x)`"))
        for (k, v) in pairs(axes)
            _ismeshaxes(v) || throw(ArgumentError("ShardLayout: the value for dimension `$k` must be a `Symbol` or a tuple of `Symbol`s naming mesh axes, got $(repr(v))"))
        end
        return new{M, A}(mesh, axes)
    end
end
ShardLayout(mesh, axes::NamedTuple) = ShardLayout{typeof(mesh), typeof(axes)}(mesh, axes)
ShardLayout(mesh; axes...) = ShardLayout(mesh, NamedTuple(axes))

_ismeshaxes(::Symbol) = true
_ismeshaxes(v::Tuple) = !isempty(v) && all(x -> x isa Symbol, v)
_ismeshaxes(_) = false

"""
    todevice(x, layout::ShardLayout)
    todevice(x::AbstractDimArray, d::StructuredDomain; pad = zero(eltype(x)))
    todevice(x::IntensityMap, g::RectiGrid)
    todevice(x, sharding::Reactant.Sharding.AbstractSharding)

Return a copy of `x` whose arrays are placed on the device mesh, split along the dimensions
named in `layout` and replicated along the rest. Dim lookups stay on the host.

With a `ShardLayout`, `x` is an `IntensityMap`, a `RectiGrid`, a `StructuredDomain`, an
`AbstractDualDomain`, or a `Tuple` or `NamedTuple` of these, which is sharded element by
element. Every dimension named in `layout` must be a dimension of `x` (of either domain, for
a dual domain); for a collection, of every element.

- `IntensityMap`: its values, and its domain.
- `StructuredDomain`: each coordinate along the dims it spans; the executor becomes
  `ReactantEx(layout)`.
- `RectiGrid`: the executor becomes `ReactantEx(layout)`; the dims stay on the host.
- `AbstractDualDomain`: both domains, rebuilt with `Accessors.@set` on the fields
  `imgdomain` and `visdomain`. Dual domains that hold more device data add a method to
  `ComradeBase._placederived`.

When the layout splits `Rec`, or an image plane dim such as `Ti` that the visibility domain
matches through a per-point coordinate rather than a dim, the points of a `StructuredDomain`
(alone, under an `IntensityMap`, or in a dual domain) are grouped into one partition per device:

- a `Rec` split groups whole time stamps (equal `Ti`; without `Ti`, consecutive points), with
  partition sizes equal to within one stamp;
- a plane split groups the points of each device's planes (see [`frameindex`](@ref)), and
  `Rec` is split over the plane dims' mesh axes in the image's dim order.

Each partition is a contiguous range of `Rec`, padded to the longest partition, and keeps its points'
order; the visibility domain's executor records the layout. The `Rec` lookup holds each slot's
original `Rec` value and `0` for padding. Padding slots have zero baselines and
`valid = false`, copy their partition's last point otherwise, and for a plane split lie in the
device's first plane. A domain already placed with the same mesh and `Rec` split keeps its
points, even if the requested split would group them differently.

The second form places `x`, an `IntensityMap` or other `AbstractDimArray` over the dims of
`d` before sharding, the way `d` is laid out: padding slots, filled with `pad`, are inserted
where `d` has them, and the values are split by the layout of `d`'s executor. Values are
matched to slots by `Rec`. [`tohost`](@ref) returns the placed map to the host domain.

The third form places the map `x`, defined on a grid with the dims of `g`, the way `g` is
laid out.

The fourth form passes `sharding` directly to `Reactant.to_rarray`. A dimension whose
length is not a multiple of the number of devices along its mesh axes is padded.

Requires Reactant to be loaded with its IFRT runtime (the Reactant preference
`xla_runtime = "IFRT"`) and a mesh of at least two devices.
"""
function todevice end

"""
    tohost(x, placed)
    tohost(x::StructuredMap, d::StructuredDomain)
    tohost(x::RectiMap, g::RectiGrid)

Return `x`, a value laid out on the devices like `placed`, as host arrays in the layout it
had before `todevice` placed it. Packages whose `todevice(x, placed)` gives values a device
layout of their own add methods.

The second form returns `x`, a map on a domain placed from `d`, as a map on `d`: padding
slots are dropped and the values follow `d`'s `Rec` order. The third form returns `x`, a
map on a grid placed from `g`, as a map on `g`.
"""
function tohost end

"""
    _placederived(d::AbstractDualDomain, hostvis, layout::ShardLayout)

Returns the dual domain `d`, whose domains `todevice(d, layout)` has placed, with the data it
derives from its visibility points placed too. `hostvis` is the placed visibility domain
with its coordinates on the host, so the data can be built there and placed directly. The
default returns `d`.
"""
_placederived(d::AbstractDualDomain, hostvis, layout) = d


@static if VERSION ≥ v"1.11"
    const schedulers = (:dynamic, :static, :greedy)
else
    const schedulers = (:dynamic, :static)
end

"""
    @threaded executor expr

Threads the for-loop expression `expr` using the specified `executor`, which must be `Serial()`
or a `ThreadsEx` with one of Julia's `Threads.@threads` schedulers; any other executor throws an
`ArgumentError`. When `Threads.nthreads() == 1` the loop runs as a regular for-loop.
"""
macro threaded(executor, expr)
    ex = gensym(:executor)
    threaded = nothing
    for s in schedulers
        threaded = :(
            if $ex === $(ThreadsEx){$(QuoteNode(s))}()
                Base.Threads.@threads $(QuoteNode(s)) $expr
            else
                $threaded
            end
        )
    end
    return esc(
        quote
            $ex = $(_check_threaded)($executor)
            if $ex === $(Serial)() || Base.Threads.nthreads() == 1
                $expr
            else
                $threaded
            end
        end
    )
end

macro threaded(expr)
    return esc(:($(@__MODULE__).@threaded $(ThreadsEx)() $expr))
end

_check_threaded(ex::Serial) = ex
_check_threaded(ex::ThreadsEx{S}) where {S} = S in schedulers ? ex : _throw_threaded(ex)
_check_threaded(ex) = _throw_threaded(ex)

@noinline function _throw_threaded(ex)
    throw(
        ArgumentError(
            "@threaded does not handle the executor $ex; use `Serial()` or `ThreadsEx(s)` with `s` one of $schedulers"
        )
    )
end

"""
    _pointmap!(img::IntensityMap, f, d::AbstractSingleDomain, executor)

Writes `f(domainpoints(d)[I])` into the map `img` at every index `I` of `d`, using `executor`.
Executor extensions add methods for their executor type; an executor without one throws an
`ArgumentError`.
"""
function _pointmap!(img, f, d, ::Serial)
    dest = baseimage(img)
    g = domainpoints(d)
    for I in _pointindices(dest, g)
        dest[I] = f(g[I])
    end
    return nothing
end

"""
    _pointindices(dest, g)

Returns `CartesianIndices(g)` after checking that the map data `dest` has the axes of the
points `g`.
"""
function _pointindices(dest, g)
    axes(dest) == axes(g) || throw(
        DimensionMismatch("map data with axes $(axes(dest)) does not have the axes $(axes(g)) of the domain")
    )
    return CartesianIndices(g)
end

function _pointmap!(img, f, d, ::ThreadsEx{S}) where {S}
    return _threads_pointmap!(baseimage(img), f, domainpoints(d), Val(S))
end

_pointmap!(img, f, d, executor) = _throw_executor(executor)

"""
    _threads_pointmap!(dest, f, points, ::Val{S})

The loop of [`_pointmap!`](@ref) for `ThreadsEx{S}`. `S` is one of Julia's `Threads.@threads`
schedulers or `:Enzyme` when Enzyme is loaded.
"""
_threads_pointmap!(dest, f, g, ::Val{S}) where {S} = _throw_executor(ThreadsEx(S))

@noinline function _throw_executor(executor)
    throw(
        ArgumentError(
            "the executor $executor cannot run a loop; use `Serial()`, `ThreadsEx(s)` with `s` one of $schedulers, `ThreadsEx(:Enzyme)` with Enzyme loaded, or an OhMyThreads scheduler with OhMyThreads loaded"
        )
    )
end

for s in schedulers
    @eval function _threads_pointmap!(dest, f, g, ::Val{$(QuoteNode(s))})
        Threads.@threads $(QuoteNode(s)) for I in _pointindices(dest, g)
            dest[I] = f(g[I])
        end
        return nothing
    end
end

"""
    NamedPointFn{K}(f)

Holds a point function `f`; `_applynamed(p, xs...)` applies `f` to `NamedTuple{K}(xs)` for the
positional values `xs`, so that `f` can be broadcast over coordinate arrays.
"""
struct NamedPointFn{K, F}
    f::F
end
NamedPointFn{K}(f) where {K} = NamedPointFn{K, typeof(f)}(f)
@inline _applynamed(p::NamedPointFn{K}, xs...) where {K} = p.f(NamedTuple{K}(xs))

"""
    pointbroadcasted(f, d::AbstractSingleDomain)

Returns the lazy broadcast of `f` over the points of `d`, with the axes of `d`. Use it to
map a point function over a domain on any executor, including inside Reactant.
"""
pointbroadcasted(f::F, d::AbstractSingleDomain) where {F} = Broadcast.broadcasted(f, domainpoints(d))

"""
    _broadcast_pointmap!(img::IntensityMap, f, d::AbstractSingleDomain)

The broadcasting form of [`_pointmap!`](@ref), for executors that compile array expressions
(KernelAbstractions, Reactant).
"""
function _broadcast_pointmap!(img, f::F, d) where {F}
    img .= pointbroadcasted(f, d)
    return nothing
end
