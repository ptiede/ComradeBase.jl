# Tracing paths into an `IntensityMap` address struct fields, not array elements.
Reactant.traced_getfield(@nospecialize(obj::IntensityMap), field) = getfield(obj, field)

# The element type and dims type of a traced map follow its traced data and domain.
Base.@nospecializeinfer function Reactant.traced_type_inner(
        @nospecialize(M::Type{<:IntensityMap}),
        seen,
        mode::Reactant.TraceMode,
        @nospecialize(track_numbers::Type),
        @nospecialize(ndevices),
        @nospecialize(runtime)
    )
    M isa DataType || return M
    T, N, D, G, A, R, Na = M.parameters
    A2 = Reactant.traced_type_inner(A, seen, mode, track_numbers, ndevices, runtime)
    G2 = Reactant.traced_type_inner(G, seen, mode, track_numbers, ndevices, runtime)
    R2 = Reactant.traced_type_inner(R, seen, mode, track_numbers, ndevices, runtime)
    return IntensityMap{eltype(A2), N, _dimstype(G2), G2, A2, R2, Na}
end

_dimstype(::Type{<:AbstractSingleDomain{D}}) where {D} = D

# The element type of a `PartitionedArray` follows its traced values; the host indices into them
# are constants.
Reactant.traced_getfield(@nospecialize(x::PartitionedArray), field) = getfield(x, field)
Base.@nospecializeinfer function Reactant.traced_type_inner(
        @nospecialize(P::Type{<:PartitionedArray}),
        seen,
        mode::Reactant.TraceMode,
        @nospecialize(track_numbers::Type),
        @nospecialize(ndevices),
        @nospecialize(runtime)
    )
    P isa DataType || return P
    T, N, A, I = P.parameters
    A2 = Reactant.traced_type_inner(A, seen, mode, track_numbers, ndevices, runtime)
    return PartitionedArray{eltype(A2), N, A2, I}
end

# Inside a traced function every domain runs with Reactant; a placed domain keeps its layout.
tracedexecutor(ex) = ReactantEx()
tracedexecutor(ex::ReactantEx) = ex
tracedexecutor(::Type) = ReactantEx{Nothing}
tracedexecutor(E::Type{<:ReactantEx}) = E

# The executor's layout is host data, so a traced domain keeps the executor as it is.
Base.@nospecializeinfer function Reactant.make_tracer(
        seen, @nospecialize(prev::ReactantEx), @nospecialize(path), mode; kwargs...
    )
    if mode == Reactant.TracedToTypes
        push!(path, prev)
        return nothing
    end
    return prev
end

Base.@nospecializeinfer function Reactant.traced_type_inner(
        @nospecialize(T::Type{<:ReactantEx}),
        seen,
        mode::Reactant.TraceMode,
        @nospecialize(track_numbers::Type),
        @nospecialize(ndevices),
        @nospecialize(runtime)
    )
    return T
end

# A StructuredDomain traces its coordinate arrays and runs with `ReactantEx`; its dims,
# coordinate spans and header stay on the host and are compile-time constants of a traced
# function.
Base.@nospecializeinfer function Reactant.traced_type_inner(
        @nospecialize(T::Type{<:StructuredDomain}),
        seen,
        mode::Reactant.TraceMode,
        @nospecialize(track_numbers::Type),
        @nospecialize(ndevices),
        @nospecialize(runtime)
    )
    T isa DataType || return T
    D, S, E, H = T.parameters
    K, _, N, L, SD, R, LD, M, LM = S.parameters
    L2 = Reactant.traced_type_inner(L, seen, mode, track_numbers, ndevices, runtime)
    E2 = tracedexecutor(E)
    T2 = NamedTuple{K, Tuple{map(eltype, fieldtypes(L2))...}}
    return StructuredDomain{D, DD.DimStack{K, T2, N, L2, SD, R, LD, M, LM}, E2, H}
end

Base.@nospecializeinfer function Reactant.make_tracer(
        seen,
        @nospecialize(prev::StructuredDomain),
        @nospecialize(path),
        mode;
        @nospecialize(sharding = Reactant.Sharding.NoSharding()),
        kwargs...
    )
    stack = getfield(prev, :coords)
    cs = ComradeBase.coords(prev)
    ex = tracedexecutor(ComradeBase.executor(prev))
    ci = Base.fieldindex(StructuredDomain, :coords)
    di = Base.fieldindex(DD.DimStack, :data)
    ei = Base.fieldindex(StructuredDomain, :executor)
    csharding = Base.getproperty(Base.getproperty(sharding, ci), di)
    if mode == Reactant.TracedToTypes
        push!(path, Core.Typeof(prev))
        push!(path, map(d -> collect(basedim(d)), dims(prev)))
        push!(path, map(d -> collect(basedim(d)), DD.refdims(prev)))
        push!(path, ComradeBase.coordspans(prev))
        push!(path, ComradeBase.header(prev))
        Reactant.make_tracer(seen, cs, path, mode; sharding = csharding, kwargs...)
        Reactant.make_tracer(seen, ex, path, mode; sharding = Base.getproperty(sharding, ei), kwargs...)
        return nothing
    end
    tcs = Reactant.make_tracer(
        seen, cs, Reactant.append_path(Reactant.append_path(path, ci), di), mode;
        sharding = csharding, kwargs...
    )
    tex = Reactant.make_tracer(
        seen, ex, Reactant.append_path(path, ei), mode;
        sharding = Base.getproperty(sharding, ei), kwargs...
    )
    return StructuredDomain(DD.rebuild(stack; data = tcs), tex, ComradeBase.header(prev))
end

# A traced RectiGrid runs with `ReactantEx`; its dims, header and position angle stay on the host
# and are compile-time constants of a traced function.
Base.@nospecializeinfer function Reactant.traced_type_inner(
        @nospecialize(T::Type{<:RectiGrid}),
        seen,
        mode::Reactant.TraceMode,
        @nospecialize(track_numbers::Type),
        @nospecialize(ndevices),
        @nospecialize(runtime)
    )
    T isa DataType || return T
    D, E, H, P = T.parameters
    return RectiGrid{D, tracedexecutor(E), H, P}
end

Base.@nospecializeinfer function Reactant.make_tracer(
        seen,
        @nospecialize(prev::RectiGrid),
        @nospecialize(path),
        mode;
        @nospecialize(sharding = Reactant.Sharding.NoSharding()),
        kwargs...
    )
    ex = tracedexecutor(ComradeBase.executor(prev))
    ei = Base.fieldindex(RectiGrid, :executor)
    if mode == Reactant.TracedToTypes
        push!(path, Core.Typeof(prev))
        push!(path, dims(prev))
        push!(path, ComradeBase.header(prev))
        push!(path, getfield(prev, :posang))
        Reactant.make_tracer(seen, ex, path, mode; sharding = Base.getproperty(sharding, ei), kwargs...)
        return nothing
    end
    tex = Reactant.make_tracer(
        seen, ex, Reactant.append_path(path, ei), mode;
        sharding = Base.getproperty(sharding, ei), kwargs...
    )
    return RectiGrid(dims(prev); executor = tex, header = ComradeBase.header(prev), posang = getfield(prev, :posang))
end
