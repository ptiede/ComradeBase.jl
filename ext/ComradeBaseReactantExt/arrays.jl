# A traced loop cannot carry a lazy reshape or view, so the reshape is materialized.
ComradeBase.planestack(A::Reactant.AnyTracedRArray) = Reactant.materialize_traced_array(reshape(A, size(A, 1), size(A, 2), :))

ComradeBase._isbool(::Type{<:Reactant.TracedRNumber{Bool}}) = true

const RInt = Union{Integer, Reactant.TracedRNumber{<:Integer}}
const TInt = Reactant.TracedRNumber{<:Integer}

Base.@propagate_inbounds function ComradeBase.rgetindex(I::Reactant.AnyTracedRArray, i::RInt...)
    return @allowscalar I[i...]
end

Base.@propagate_inbounds function ComradeBase.rsetindex!(I::Reactant.AnyTracedRArray, v, i::RInt...)
    return @allowscalar I[i...] = v
end

# A *plain* Julia array indexed with a traced index (e.g. a static chain-time table read
# inside an `@trace` loop): Reactant's interpreter promotes the array to a traced
# constant automatically; it only needs the scalar-indexing opt-in. The plain-index
# methods above stay untouched so the CPU fast path never pays for `@allowscalar`.
# (The AnyTracedRArray+traced-index copies below break the vararg specificity ambiguity
# with the RInt methods above.)
Base.@propagate_inbounds function ComradeBase.rgetindex(I::AbstractArray, i::TInt...)
    return @allowscalar I[i...]
end

# Reactant cannot index a `LinRange` at a traced index (EnzymeAD/Reactant.jl#3536).
Base.@propagate_inbounds function ComradeBase.rgetindex(I::AbstractRange, i::TInt)
    return first(I) + (i - one(i)) * step(I)
end

Base.@propagate_inbounds function ComradeBase.rgetindex(I::Reactant.AnyTracedRArray, i::TInt...)
    return @allowscalar I[i...]
end

Base.@propagate_inbounds function ComradeBase.rsetindex!(I::AbstractArray, v, i::TInt...)
    return @allowscalar I[i...] = v
end

Base.@propagate_inbounds function ComradeBase.rsetindex!(I::Reactant.AnyTracedRArray, v, i::TInt...)
    return @allowscalar I[i...] = v
end

function ComradeBase._storage(::ReactantEx, ::Type{T}, sz) where {T}
    return similar(TracedRArray{unwrapped_eltype(T)}, sz)
end

# Resolves the ambiguity with Reactant's method for wrapped arrays.
function Base.getindex(
        x::PartitionedArray{Reactant.TracedRNumber{T}, N}, i::Vararg{Union{Int, Reactant.TracedRNumber{Int}}, N}
    ) where {T, N}
    return ComradeBase.hostorder(x)[i...]
end
