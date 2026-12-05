export centroid, fluxdensity, second_moment, dualmap, DualMap

function centroid(m::AbstractModel, g::AbstractDomain)
    img = intensitymap(m, g)
    return centroid(img)
end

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
