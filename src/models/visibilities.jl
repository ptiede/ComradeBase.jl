export visibilitymap, visibilitymap!,
    logclosure_amplitude, logclosure_amplitudemap,
    amplitude, amplitudemap,
    closure_phase, closure_phasemap,
    bispectrum, bispectrummap

"""
    visibilitymap(m, p)

Computes the visibilities of the model `m` using the coordinates `p`. The coordinates `p`
are expected to have the properties `U`, `V`, and sometimes `T` and `F`.
"""
@inline function visibilitymap(m::M, p::AbstractDomain) where {M <: AbstractModel}
    return create_vismap(_visibilitymap(visanalytic(M), m, p), p)
end
@inline _visibilitymap(::IsAnalytic, m::AbstractModel, p) = visibilitymap_analytic(m, p)
@inline _visibilitymap(::NotAnalytic, m::AbstractModel, p) = visibilitymap_numeric(m, p)

"""
    visibilitymap!(vis, m)

Computes the visibilities of the model `m` in place, overwriting `vis`, at the locations given
by the domain of `vis`, which has the properties `U`, `V`, and sometimes `Ti` and `Fr`.
"""
@inline function visibilitymap!(vis, m::M) where {M <: AbstractModel}
    return _visibilitymap!(visanalytic(M), vis, m)
end
@inline _visibilitymap!(::IsAnalytic, vis, m::AbstractModel) = visibilitymap_analytic!(
    vis,
    m
)
@inline _visibilitymap!(::NotAnalytic, vis, m::AbstractModel) = visibilitymap_numeric!(
    vis,
    m
)

function visibilitymap_analytic(m::AbstractModel, p::AbstractSingleDomain)
    vis = allocate_vismap(m, p)
    visibilitymap_analytic!(vis, m)
    return vis
end

function visibilitymap_analytic!(vis, m::AbstractModel)
    visibilitymap_analytic_executor!(vis, m, executor(vis))
    return nothing
end

function visibilitymap_analytic_executor!(vis, m::AbstractModel, executor)
    _pointmap!(vis, Base.Fix1(visibility_point, m), axisdims(vis), executor)
    return nothing
end


"""
    visibility(mimg, p)

Computes the complex visibility of model `m` at coordinates `p`. `p` corresponds to
the coordinates of the model. These need to have the properties `U`, `V` and sometimes
`Ti` for time and `Fr` for frequency.

# Notes
If you want to compute the visibilities at a large number of positions
consider using the [`visibilitymap`](@ref visibilitymap).

# Warn
This is only defined for analytic models. If you want to compute the visibility for a
single point for a non-analytic model, please use the `visibilitymap` function
with a [`StructuredDomain`](@ref) of a single point.

"""
@inline function visibility(mimg::M, p) where {M}
    return _visibility(visanalytic(M), mimg, p)
end

@inline function _visibility(::IsAnalytic, mimg, p)
    return visibility_point(mimg, p)
end

"""
    amplitude(model, p)

Computes the visibility amplitude of model `m` at the coordinate `p`.
The coordinate `p`
is expected to have the properties `U`, `V`, and sometimes `Ti` and `Fr`.

If you want to compute the amplitudemap at a large number of positions
consider using the `amplitudemap` function.
"""
@inline function amplitude(model, p)
    return abs(visibility(model, p))
end

"""
    bispectrum(model, p1, p2, p3)

Computes the complex bispectrum of model `m` at the uv-triangle
p1 -> p2 -> p3

If you want to compute the bispectrum over a number of triangles
consider using the `bispectrummap` function.
"""
@inline function bispectrum(model, p1, p2, p3)
    return visibility(model, p1) * visibility(model, p2) * visibility(model, p3)
end

"""
    closure_phase(model, p1, p2, p3)

Computes the closure phase of model `m` at the uv-triangle
u1,v1 -> u2,v2 -> u3,v3

If you want to compute closure phases over a number of triangles
consider using the `closure_phasemap` function.
"""
@inline function closure_phase(model, p1, p2, p3)
    return angle(bispectrum(model, p1, p2, p3))
end

"""
    logclosure_amplitude(model, p1, p2, p3, p4)

Computes the log-closure amplitude of model `m` at the uv-quadrangle
u1,v1 -> u2,v2 -> u3,v3 -> u4,v4 using the formula

```math
C = \\log\\left|\\frac{V(u1,v1)V(u2,v2)}{V(u3,v3)V(u4,v4)}\\right|
```

If you want to compute log closure amplitudemap over a number of triangles
consider using the `logclosure_amplitudemap` function.
"""
@inline function logclosure_amplitude(model, p1, p2, p3, p4)
    a1 = amplitude(model, p1)
    a2 = amplitude(model, p2)
    a3 = amplitude(model, p3)
    a4 = amplitude(model, p4)

    return log(a1 * a2 / (a3 * a4))
end

"""
    amplitudemap(m::AbstractModel, p)

Computes the visibility amplitudemap of the model `m` at the coordinates `p`.
The coordinates `p` are expected to have the properties `U`, `V`,
and sometimes `Ti` and `Fr`.
"""
function amplitudemap(m, p)
    return create_map(_amplitudemap(m, p), p)
end

function _amplitudemap(m::S, p) where {S}
    return _amplitudemap(visanalytic(S), m, p)
end

function _amplitudemap(::IsAnalytic, m, p::AbstractSingleDomain)
    g = domainpoints(p)
    return abs.(visibility_point.(Ref(m), g))
end

function _amplitudemap(::NotAnalytic, m, p::AbstractSingleDomain)
    return abs.(visibilitymap_numeric(m, p))
end

"""
    bispectrummap(m, p1::StructuredDomain, p2::StructuredDomain, p3::StructuredDomain)

Computes the bispectra of the model `m` at the triangles p1, p2, p3, where `pi` are domains
of the same size. The result is a map over the dims of `p1` whose coordinates `p1`, `p2`, `p3`
hold the points of each domain.
"""
function bispectrummap(m, p1::StructuredDomain, p2::StructuredDomain, p3::StructuredDomain)
    _checksamesize(p1, p2, p3)
    return create_map(_bispectrummap(m, p1, p2, p3), _closure_domain(p1, p2, p3))
end

function _checksamesize(p1, ps...)
    all(p -> size(p) == size(p1), ps) ||
        throw(DimensionMismatch("closure domains must have the same size, got $(map(size, (p1, ps...)))"))
    return nothing
end
EnzymeRules.inactive(::typeof(_checksamesize), args...) = nothing

# internal method used for trait dispatch
function _bispectrummap(
        m::M,
        p1,
        p2,
        p3
    ) where {M}
    return _bispectrummap(visanalytic(M), m, p1, p2, p3)
end

# internal method used for trait dispatch for analytic visibilities
function _bispectrummap(::IsAnalytic, m, p1, p2, p3)
    g1 = domainpoints(p1)
    g2 = domainpoints(p2)
    g3 = domainpoints(p3)
    return bispectrum.(Ref(m), g1, g2, g3)
end

# internal method used for trait dispatch for non-analytic visibilities
function _bispectrummap(::NotAnalytic, m, p1, p2, p3)
    # Legs can have different `Node` lookups, so combine plain values.
    vis1 = baseimage(visibilitymap(m, p1))
    vis2 = baseimage(visibilitymap(m, p2))
    vis3 = baseimage(visibilitymap(m, p3))
    return @. vis1 * vis2 * vis3
end

"""
    closure_phasemap(m, p1::StructuredDomain, p2::StructuredDomain, p3::StructuredDomain)

Computes the closure phases of the model `m` at the
triangles p1, p2, p3, where `pi` are domains of the same size. The result is a map over
the dims of `p1` whose coordinates `p1`, `p2`, `p3` hold the points of each domain.
"""
@inline function closure_phasemap(
        m::AbstractModel, p1::StructuredDomain, p2::StructuredDomain, p3::StructuredDomain
    )
    _checksamesize(p1, p2, p3)
    return create_map(_closure_phasemap(m, p1, p2, p3), _closure_domain(p1, p2, p3))
end

# internal method used for trait dispatch
@inline function _closure_phasemap(m::M, p1, p2, p3) where {M <: AbstractModel}
    return _closure_phasemap(visanalytic(M), m, p1, p2, p3)
end

# internal method used for trait dispatch for analytic visibilities
@inline function _closure_phasemap(::IsAnalytic, m, p1, p2, p3)
    g1 = domainpoints(p1)
    g2 = domainpoints(p2)
    g3 = domainpoints(p3)
    return closure_phase.(Ref(m), g1, g2, g3)
end

# internal method used for trait dispatch for non-analytic visibilities
function _closure_phasemap(::NotAnalytic, m, p1, p2, p3)
    return angle.(_bispectrummap(m, p1, p2, p3))
end

"""
    logclosure_amplitudemap(m::AbstractModel, p1::StructuredDomain, p2::StructuredDomain, p3::StructuredDomain, p4::StructuredDomain)

Computes the log closure amplitudemap of the model `m` at the
quadrangles p1, p2, p3, p4, where `pi` are domains of the same size. The result is a map
over the dims of `p1` whose coordinates `p1`, ..., `p4` hold the points of each domain.
"""
function logclosure_amplitudemap(
        m::AbstractModel,
        p1::StructuredDomain, p2::StructuredDomain, p3::StructuredDomain, p4::StructuredDomain
    )
    _checksamesize(p1, p2, p3, p4)
    glc = _closure_domain(p1, p2, p3, p4)
    return create_map(_logclosure_amplitudemap(m, p1, p2, p3, p4), glc)
end

"""
    _closure_domain(ps::StructuredDomain...)

Returns a `StructuredDomain` with the dims of the first domain whose coordinates `p1`, `p2`,
... are the points of each domain in `ps`.
"""
function _closure_domain(ps::StructuredDomain...)
    d = first(ps)
    names = ntuple(i -> Symbol(:p, i), length(ps))
    points = NamedTuple{names}(map(p -> domainpoints(p) => keys(d), ps))
    return StructuredDomain(dims(d); executor = executor(d), header = header(d), points...)
end

# internal method used for trait dispatch
@inline function _logclosure_amplitudemap(
        m::M,
        p1,
        p2,
        p3,
        p4
    ) where {M <: AbstractModel}
    return _logclosure_amplitudemap(visanalytic(M), m, p1, p2, p3, p4)
end

# internal method used for trait dispatch for analytic visibilities
@inline function _logclosure_amplitudemap(::IsAnalytic, m, p1, p2, p3, p4)
    g1 = domainpoints(p1)
    g2 = domainpoints(p2)
    g3 = domainpoints(p3)
    g4 = domainpoints(p4)
    return logclosure_amplitude.(Ref(m), g1, g2, g3, g4)
end

# internal method used for trait dispatch for non-analytic visibilities
@inline function _logclosure_amplitudemap(::NotAnalytic, m, p1, p2, p3, p4)
    amp1 = baseimage(_amplitudemap(m, p1))
    amp2 = baseimage(_amplitudemap(m, p2))
    amp3 = baseimage(_amplitudemap(m, p3))
    amp4 = baseimage(_amplitudemap(m, p4))
    return @. log(amp1 * amp2 * inv(amp3 * amp4))
end
