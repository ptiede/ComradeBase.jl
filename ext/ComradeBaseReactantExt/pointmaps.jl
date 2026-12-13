function Base.eltype(d::ComradeBase.AbstractRectiGrid{D, E}) where {D, E <: ReactantEx}
    return Reactant.allowscalar() do
        eltype(basedim(first(dims(d))))
    end
end

function ComradeBase.domainpoints(d::RectiGrid{D, <:ComradeBase.ReactantEx}) where {D}
    g = map(Reactant.materialize_traced_array ∘ basedim, named_dims(d))
    rot = rotmat(d)
    return ComradeBase.LazyGrid(g, rot)
end

struct ApplyIT{K, M, R}
    s::M
    rm::R
end
function ApplyIT{K}(s, rm) where {K}
    return ApplyIT{K, typeof(s), typeof(rm)}(s, rm)
end

@inline function giterate(n::ApplyIT{K}, ps...) where {K}
    psnr = ComradeBase.apply_transform(n.rm, ps)
    return n.s(NamedTuple{K}(psnr))
end


# `f` goes in a `Ref`: broadcasting a callable that holds traced values lowers to a
# per-element `while` loop (EnzymeAD/Reactant.jl#3392).
function ComradeBase.pointbroadcasted(f::F, d::RectiGrid{<:Any, <:ReactantEx}) where {F}
    dms = map(Reactant.materialize_traced_array ∘ basedim, named_dims(d))
    itp = ApplyIT{keys(dms)}(f, rotmat(d))
    return Broadcast.broadcasted(giterate, Ref(itp), ComradeBase.shapedims(values(dms))...)
end


function ComradeBase._pointmap!(img, f::F, d, ::ReactantEx) where {F}
    return ComradeBase._broadcast_pointmap!(img, f, d)
end
