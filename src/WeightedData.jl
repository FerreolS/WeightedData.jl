module WeightedData
import ZippedArrays: ZippedArray
import StructuredArrays: MutableUniformArray

import TypeUtils
import Statistics: mean, std, var
import StatsAPI: loglikelihood

export WeightedArray,
    WeightedVector,
    WeightedMatrix,
    WeightedValue,
    loglikelihood,
    mean, std, var

if VERSION >= v"1.11"
    Core.eval(
        @__MODULE__, Expr(
            :public,
            :L2Loss,
            :ScaledL2Loss,
            :filterbaddata,
            :filterbaddata!,
            :get_value,
            :get_precision,
            :get_weights,
            :weightedresidual
        )
    )
else
    @eval begin
        export ScaledL2Loss,
            filterbaddata,
            filterbaddata!,
            get_precision,
            get_value,
            get_weights,
            weightedresidual
    end
end

include("WeightedValue.jl")
include("WeightedArray.jl")
include("utils.jl")
include("likelihood.jl")

# `false`: exporting them would shadow `Base.precision` in user code
@deprecate value(args...; kwargs...) get_value(args...; kwargs...) false
@deprecate precision(args...; kwargs...) get_precision(args...; kwargs...) false

import Adapt: adapt, adapt_structure
"""
    adapt_structure(to, wd::WeightedArray)

Adapt a `WeightedArray` structure to a target backend using `Adapt.jl`.

Both value and precision arrays are adapted consistently and wrapped back into
`WeightedArray`.
"""
adapt_structure(to, wd::WeightedArray) =
    _WeightedArray(adapt(to, get_value(wd)), adapt(to, get_precision(wd)))


"""
    oncpu(::AbstractArray) -> Bool

Trait to determine whether an array is stored on the CPU.

Returns `true` if the array is located on CPU memory, `false` otherwise.

# Arguments
- `::AbstractArray`: An abstract array to check.

# Returns
- `Bool`: `true` if the array is on CPU, `false` if on other devices (e.g., GPU).
"""
oncpu(::AbstractArray) = true

end
