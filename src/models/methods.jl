export centroid, fluxdensity, second_moment, dualmap, DualMap

function centroid(m::AbstractModel, g::AbstractDomain)
    img = intensitymap(m, g)
    return centroid(img)
end

"""
    fluxdensity(m::AbstractModel, p::NamedTuple)
    fluxdensity(m::AbstractModel)

The total flux density of the model `m` at the point `p`, a `NamedTuple` holding the
frequency `Fr` and time `Ti` that the model's parameters depend on, e.g. `(; Fr = 230e9)`.
The one-argument form evaluates at the empty point `(;)`, so it works only for a model that
does not vary with frequency or time.

A model defines the two-argument method; one that does not vary ignores `p`.
"""
fluxdensity(m::AbstractModel) = fluxdensity(m, (;))

"""
    fluxdensity(m::AbstractModel, g::AbstractDomain)

The flux density of `m` rasterized on the grid `g`, i.e. `fluxdensity(intensitymap(m, g))`.
"""
function fluxdensity(m::AbstractModel, g::AbstractDomain)
    img = intensitymap(m, g)
    return fluxdensity(img)
end

function second_moment(m::AbstractModel, g::AbstractDomain; center = true)
    return second_moment(intensitymap(m, g); center)
end
