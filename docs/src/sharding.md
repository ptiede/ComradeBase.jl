# Sharding with Reactant

```@meta
CurrentModule = ComradeBase
```

With [Reactant.jl](https://github.com/EnzymeAD/Reactant.jl) loaded, [`todevice`](@ref) places
maps and domains on a mesh of devices, split along named dims. Code compiled with
`Reactant.@jit` then runs as one SPMD program across the mesh. The examples on this page
are not run when the docs are built, because they need several devices.

## Requirements

- Reactant's IFRT runtime. Set the preference in the `LocalPreferences.toml` of the active
  environment:

  ```toml
  [Reactant]
  xla_runtime = "IFRT"
  ```

  The PJRT runtime cannot return wrapped arrays from a sharded `@jit` call.
- A mesh of at least two devices; `todevice` throws on a single-device mesh. On a machine
  without several accelerators, the CPU can be split into simulated devices for testing by
  setting `XLA_FLAGS=--xla_force_host_platform_device_count=4` before Julia starts and
  calling `Reactant.set_default_backend("cpu")`.

## Layouts

A [`ShardLayout`](@ref) maps dim names of the object to mesh axes. Dims that are not
named are replicated. Every dim named in a layout must split the object `todevice` is
called on: a dim of a grid, or `Ti` or `Fr` for a visibility domain. A name that splits
nothing is an error, not a no-op.

```julia
using ComradeBase, Reactant

mesh = Reactant.Sharding.Mesh(reshape(Reactant.devices(), 2, 2), (:t, :f))
layout = ShardLayout(mesh; Ti = :t, Fr = :f)
```

What `todevice` places for each object:

- `IntensityMap`: its storage. The trailing Stokes or feed dims of the storage of a
  polarized map are always replicated. A map over a `StructuredDomain` also has its domain
  coordinates placed.
- `StructuredDomain`: split only along `Ti` and `Fr`. The points are laid out in partitions,
  one per device along each key (see [Partitioned visibility domains](@ref)), and each
  coordinate array is split along the partition dims it spans and replicated along the rest.
  The executor records the layout of the partition dims.
- `RectiGrid`: the executor records the layout. Dim lookups always stay on the host.
- `AbstractDualDomain`: both domains. The layout names image dims, and `Ti` and `Fr` also
  partition the visibilities, cut by the image's planes when the image has planes along
  the key.
- `Tuple` or `NamedTuple`: each element, checked against the layout on its own.

An image dim whose length is not a multiple of the number of devices along its mesh axes
is padded by the IFRT runtime.

A Reactant sharding in place of a layout, such as `Reactant.Sharding.NoSharding()` for one
device, places every array with that sharding and lays out domains as a layout that splits
nothing would: a `StructuredDomain` becomes one partition, with `PT` and `PF` of length 1, so
maps on it are read on the host with [`tohost`](@ref) like those of a sharded domain. A
sharding without a mesh needs neither the IFRT runtime nor several devices.

## Movies across devices

A multi-frequency movie is an image stack `(X, Y, Ti, Fr)`. It is sharded along `Ti` and
`Fr`. The data stay in their natural layout: one `(Rec, Fr)` domain whose points carry an
observation time in a `Ti` coordinate. Splitting `Fr` cuts the domain's channels into one
partition per device on the same mesh axis as the image's `Fr` dim, and every device holds
every record:

```julia
npt = 200
frs = Fr([86.0e9, 230.0e9])
d = StructuredDomain(
    (Rec(npt), frs);
    U = 1.0e9 .* randn(npt), V = 1.0e9 .* randn(npt), Ti = 4 .* rand(npt),
)
sd = todevice(d, ShardLayout(mesh; Fr = :f))

nx = 16
fov = 1.0e-9
g = spatialgrid(fov, fov, nx, nx) ⊗ Ti([0.0, 1.0, 2.0, 3.0]) ⊗ frs
img = IntensityMap(rand(nx, nx, 4, 2), g)
simg = todevice(img, layout)
```

The domain is placed without a `Ti` split, so its records are not grouped by the image's
frames. Sharding a dual domain that pairs an image with `d` instead places each point on
the device of its frame; see [Partitioned visibility domains](@ref).

An analytic model `m` is evaluated on the sharded domain directly; the result is split along
the `Fr` partitions:

```julia
vis = @jit visibilitymap(m, sd)
```

The step from image planes to visibilities needs each point's frame. Assigning frames from
the `Ti` coordinate and the image's `Ti` lookup is up to the caller; here a point belongs to
the last frame that starts at or before its time:

```julia
frame = searchsortedlast.(Ref(collect(g.Ti)), d.Ti)
mask = frame .== (1:4)'
```

Each device then transforms only the frames it holds, for every point, and masks out the
points that belong to other frames. Summing over `Ti` becomes a single all-reduce of the
per-point values; the stack itself is never gathered onto one device. This example uses a
direct Fourier transform written with broadcasting:

```julia
xs = vec(collect(g.X) .+ 0 .* collect(g.Y)')
ys = vec(0 .* collect(g.X) .+ collect(g.Y)')
A = cis.(-2π .* (reshape(d.U, npt, 1, 2) .* xs' .+ reshape(d.V, npt, 1, 2) .* ys'))

function movievis(P, A, mask)
    nx, ny, nt, nf = size(P)
    planes = reshape(P, 1, nx * ny, nt, nf)
    vt = sum(reshape(A, size(A, 1), nx * ny, 1, nf) .* planes; dims = 2)
    return dropdims(sum(reshape(mask, size(mask, 1), 1, nt) .* vt; dims = (2, 3)); dims = (2, 3))
end

Ar = Reactant.to_rarray(A; sharding = Reactant.Sharding.DimsSharding(mesh, (3,), (:f,)))
maskr = Reactant.to_rarray(mask; sharding = Reactant.Sharding.Replicated(mesh))
v = @jit movievis(baseimage(simg), Ar, maskr)
```

A gather from a gridded Fourier transform at each point's frame index partitions the same
way: a local gather on each device, then one all-reduce. Every device still evaluates every
point, so the per-device cost grows with the number of points.

## Partitioned visibility domains

Replicating the points costs every device the work for every point. A layout that splits
`Ti` or `Fr` gives each device its own points instead; a key that is not split has one
partition. A key cuts the dim it names, or `Rec`
when the domain has no such dim, so a `Ti` coordinate over `Rec` groups records by time and
an `Fr` dim is cut into channels. In a dual domain whose image has planes along the key,
each device's run of planes sets the cut, and the planes must split evenly over the devices. Otherwise the cut balances the entries and keeps
equal values (a time stamp) together; see [Partition schemes](@ref) for other cuts. The values a key cuts must be in increasing or decreasing
order, so sort the data by time first. The two keys cannot both cut `Rec`. Here `dual` pairs `g` with `vis`, for example VLBISkyModels'
`FourierDualDomain(g, vis, NFFTAlg())`:

```julia
using DimensionalData: lookup
using ComradeBase: PT, PF

ti = frames(Ti, [0.0, 1.0, 2.0, 3.0], [0.9, 1.9, 2.9, 3.9])
t = [0.1, 0.2, 0.3, 1.5, 2.1, 2.2, 2.3, 2.4, 2.5, 3.5]
vis = StructuredDomain((Rec(10), frs); U = 1.0e9 .* randn(10), V = 1.0e9 .* randn(10), Ti = t)
g = spatialgrid(fov, fov, nx, nx) ⊗ ti ⊗ frs
sdual = todevice(dual, ShardLayout(mesh; Ti = :t, Fr = :f))
sv = visdomain(sdual)
keys(sv)                    # (:Rec, :Fr, :PT, :PF)
collect(lookup(dims(sv), PT))  # [1:4, 5:10]
collect(lookup(dims(sv), PF))  # [1:1, 2:2]
```

The placed domain has the host dims followed by one partition dim per key: `PT` for `Ti`
and `PF` for `Fr`, of length 1 for a key that is not split. Their lookups hold each
partition's range of host entries. The first `Ti` partition holds frames 1 and 2 with four
records, the second frames 3 and 4 with six. A cut dim is local to its partition, `Rec` here
with lookup `1:6`, so the first partition has two padding slots after its records. The cut
`Fr` dim gets an `Fr` coordinate spanning `(Fr, PF)` with the channel frequencies.
Coordinates span the partition dims of the dims they span, so `U` spans `(Rec, PT)` and `Ti`
spans `(Rec, PT)`. The executor holds `ShardLayout(mesh; PT = :t, PF = :f)`.

The `valid` coordinate spans every cut dim and both partition dims, and is `false` in
padding. Padding has zero baselines. For a plane cut its time lies in its partition's first
frame, so evaluating it is harmless. Any other coordinate holds its first value there. Leave padding out when comparing to data.

A domain that is already placed keeps its points when placed again with the same mesh and
split. Inside a dual domain its partitions must follow the image's planes.

Data, weights and other per-point quantities are maps on the host visibility domain.
`todevice(map, sv)` lays them out like `sv`, filling the padding with `pad` (zero by default,
so store weights rather than noise):

```julia
data = todevice(IntensityMap(vdata, vis), sv)
w = todevice(IntensityMap(1 ./ σ, vis), sv)
chi2(m, dual, data, w) = sum(abs2, (baseimage(visibilitymap(m, dual)) .- baseimage(data)) .* baseimage(w))
@jit chi2(m, sdual, data, w)
```

`tohost` drops the padding and joins the partitions in host order:

```julia
vmodel = tohost(@jit(visibilitymap(m, sdual)), vis)
```

### Partition schemes

A partition scheme sets where a key cuts. `todevice` picks [`ComradeBase.PlanePartition`](@ref)
for a key along which the layout splits the image's planes, and
[`ComradeBase.BalancedPartition`](@ref) otherwise. The `partition` keyword overrides the
choice for `Ti`, `Fr` or both:

```julia
todevice(dual, layout; partition = (; Ti = ComradeBase.BalancedPartition()))
```

A scheme of your own subtypes [`ComradeBase.AbstractPartitionScheme`](@ref) and implements
[`ComradeBase.cutranges`](@ref), which returns each partition's range of host entries. The
ranges must cover the entries once. This scheme cuts at given times:

```julia
struct CutAt{T} <: ComradeBase.AbstractPartitionScheme
    edges::Vector{T}    # one fewer than the number of partitions
end

function ComradeBase.cutranges(s::CutAt, t, n)
    stops = [0; map(e -> searchsortedlast(t, e), s.edges); length(t)]
    return [(stops[p] + 1):stops[p + 1] for p in 1:n]
end

todevice(vis, ShardLayout(mesh; Ti = :t); partition = (; Ti = CutAt([1.0])))
```

`cutranges` receives the key's coordinate, or its dim's lookup when the domain has no such
coordinate. A scheme that can also cut a domain with neither, by record number, sets
[`ComradeBase.requiresvalues`](@ref) to `false`. [`ComradeBase.padvalues`](@ref) sets what
the key coordinate holds in each partition's padding; by default it is the coordinate's
first value, and `PlanePartition` uses a value in the partition's first plane.

## Gradients

Pass a gradient shadow that is already sharded like the primal. A shadow created inside
the compiled function, for example with `zero`, comes back replicated
([EnzymeAD/Reactant.jl#3398](https://github.com/EnzymeAD/Reactant.jl/issues/3398)).

```julia
using Enzyme

loss(P, A, mask) = sum(abs2, movievis(P, A, mask))
function grad!(dP, P, A, mask)
    Enzyme.autodiff(Reverse, loss, Active, Duplicated(P, dP), Const(A), Const(mask))
    return dP
end

dP = baseimage(todevice(zero(img), layout))
@jit grad!(dP, baseimage(simg), Ar, maskr)
```

The gradient stays split along `Ti` and `Fr`.

## Several datasets

Several datasets, for example two arrays observing the same movie, are a `Tuple` or
`NamedTuple` of domains, each with its own image grid. `todevice` places each element and
checks the layout against each one:

```julia
sds = todevice((; eht = d1, ngeht = d2), ShardLayout(mesh; Fr = :f))
```

## Known limitations

- Keep a whole computation inside one `@jit` call. Passing a sharded map over a
  `StructuredDomain` returned by one `@jit` call into a second one currently fails with
  Reactant's `TODO(#2234)` error, because the returned coordinates lose their replicated
  sharding ([EnzymeAD/Reactant.jl#3399](https://github.com/EnzymeAD/Reactant.jl/issues/3399)).
- A gather of a window of pixels around each point all-reduces the whole window instead of
  the interpolated value
  ([EnzymeAD/Reactant.jl#3396](https://github.com/EnzymeAD/Reactant.jl/issues/3396)).
