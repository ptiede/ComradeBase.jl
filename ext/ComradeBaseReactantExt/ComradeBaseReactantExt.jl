module ComradeBaseReactantExt

using ComradeBase
using Reactant
using StaticArrays

import ComradeBase: AbstractSingleDomain, basedim, dims
using ComradeBase: AbstractDualDomain, AbstractRectiGrid, DD, PT, ReactantEx, ShardLayout, StructuredDomain
using Accessors: @set
import Reactant: AnyTracedRArray, TracedRArray, unwrapped_eltype

include("sharding.jl")
include("tracing.jl")
include("arrays.jl")
include("pointmaps.jl")

end
