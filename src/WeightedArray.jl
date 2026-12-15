## Array of WeightedValue

"""
    get_value(x::AbstractArray{<:WeightedValue})

Extract an array with the values of each `WeightedValue` element.
"""
get_value(x::AbstractArray{<:WeightedValue}) = map(x -> x.value, x)

"""
    get_precision(x::AbstractArray{<:WeightedValue})

Extract an array with the precisions of each `WeightedValue` element.
"""
get_precision(x::AbstractArray{<:WeightedValue}) = map(x -> x.precision, x)

"""
    var(x::AbstractArray{<:WeightedValue})

Return the element-wise variance array of `x`, defined as the inverse
precision at each position:

`var(x) = 1 ./ get_precision(x)`.
"""
var(x::AbstractArray{<:WeightedValue}) = inv.(get_precision(x))

"""
    std(x::AbstractArray{<:WeightedValue})

Return the element-wise standard deviation array of `x`, defined as:

`std(x) = sqrt.(var(x))`.
"""
std(x::AbstractArray{<:WeightedValue}) = sqrt.(var(x))

WeightedValue(A::AbstractArray{T1, N}, B::AbstractArray{T2, N}) where {T1, T2, N} = map((a, b) -> WeightedValue(a, b), A, B)


"""
    WeightedArray{T,N}

`N`-dimensional array of `WeightedValue{T}`.

`WeightedArray` stores observations and precisions side-by-side and behaves like
an `AbstractArray{WeightedValue{T},N}`.

- `T` is the numeric storage type used for both values and precisions.
- Precision is interpreted as inverse variance.
- Internally this is an alias of a `ZippedArray` over two arrays with the same shape.

Typical ways to build a `WeightedArray`:

- `WeightedArray(values, precisions)`
- `WeightedArray(array_of_weighted_values)`
- `WeightedArray(existing_weighted_array)` (identity)

See the constructor docstring below for conversion and sanitization rules.
"""
const WeightedArray{T, N} = ZippedArray{WeightedValue{T}, N, 2, I, Tuple{A, B}} where {A <: AbstractArray{T, N}, B <: AbstractArray{T, N}, I}

"""
    WeightedVector{T}

One-dimensional `WeightedArray` with value and precision element type `T`.
"""
const WeightedVector{T} = WeightedArray{T, 1}

"""
    WeightedMatrix{T}

Two-dimensional `WeightedArray` with value and precision element type `T`.
"""
const WeightedMatrix{T} = WeightedArray{T, 2}

WeightedVector(A::AbstractVector, B) = WeightedArray(A, B)
WeightedVector(A::AbstractVector) = WeightedArray(A)

WeightedMatrix(A::AbstractMatrix, B) = WeightedArray(A, B)
WeightedMatrix(A::AbstractMatrix) = WeightedArray(A)


"""
    _WeightedArray(A::AbstractArray{T, N}, B::AbstractArray{T, N}) where {T <: Real, N}

Inner constructor for `WeightedArray` that builds a zipped array of `WeightedValue{T}` from value and precision arrays of the same shape. This method assumes that the inputs
have already been sanitized and converted to a common real type `T` by `filterbaddata`. This method is not exported and is not intended to be called directly by users. See the `WeightedArray` constructor for the public API.
"""
_WeightedArray(A::AbstractArray{T, N}, B::AbstractArray{T, N}) where {T <: Real, N} = ZippedArray{WeightedValue{T}}(A, B)

"""
    WeightedArray(values::AbstractArray, precision::AbstractArray)

Build a weighted array from value and precision arrays of the same shape.

Rules:

- `size(values) == size(precision)` is required.
- `values` and `precision` may have different real element types (for example
    `Int`, `Float32`, `Float64`, or `Union{Missing,<:Real}`), and are promoted to
    a common real type `T`.
- Missing entries in either input are sanitized to `value=0` and `precision=0`.
- Non-finite precision (`NaN`, `Inf`, `-Inf`) is sanitized to `precision=0`.
- Non-finite values are sanitized to `value=0`.
- If `values` and `precision` have different element types, or if sanitization is needed
    (missing/non-finite entries), the constructor may allocate new arrays of type
    `Array{T,N}`.
- In those cases, the result is not guaranteed to be a simple wrapper around the
    original array storage (for example custom backends such as fixed-size or GPU
    arrays).
- To maximize storage preservation, provide inputs with the same concrete real
    element type and no missing/non-finite entries.
- If you need to target a specific backend after construction, use `Adapt` to
    adapt the resulting `WeightedArray` (e.g., `Adapt.adapt(FixedSizeArrayDefault, A)`).
Additional constructors:

- `WeightedArray(x::AbstractArray{<:WeightedValue})`
- `WeightedArray(x::WeightedArray)`
- `WeightedArray(x::AbstractArray{Missing})`

## Example
```julia
values = [1.0, missing, 3.0]
prec = [2, 4f0, NaN]
A = WeightedArray(values, prec)
```
"""
function WeightedArray(
        A::AbstractArray{<:Union{Missing, Real}, N},
        B::AbstractArray{<:Union{Missing, Real}, N}
    ) where {N}
    size(A) == size(B) || throw(DimensionMismatch("WeightedArray: value and precision arrays must have the same shape"))
    A, B = filterbaddata(A, B)
    return _WeightedArray(A, B)
end

WeightedArray(x::AbstractArray{<:WeightedValue}) = WeightedArray(get_value(x), get_precision(x))
WeightedArray(x::WeightedArray) = x

WeightedArray(x::AbstractArray{Missing}) = _WeightedArray(zeros(size(x)), zeros(size(x)))

function WeightedArray(x::AbstractArray{U}) where {U <: Union{Missing, Real}}
    T = Base.nonmissingtype(U)
    return WeightedArray(x, one(T))
end

function WeightedArray(x::AbstractArray{U}, w::Real) where {U <: Union{Missing, Real}}
    T = Base.nonmissingtype(U)
    return WeightedArray(x, T(w) * ones(T, size(x)))
end

WeightedArray(x::AbstractArray{<:Real}, w::Real) = WeightedArray(x, MutableUniformArray(w, size(x)))

function WeightedArray(x::AbstractArray{T}, w::MutableUniformArray) where {T <: Real}
    ifnt = isfinite.(x)
    if all(ifnt)
        return _WeightedArray(x, w)
    end

    w0 = T(first(w))
    prec = map(good -> good ? w0 : zero(T), ifnt)
    vals = map((good, xi) -> good ? xi : zero(T), ifnt, x)

    return _WeightedArray(vals, prec)
end

"""
    filterbaddata(val, pre)

Private helper used by `WeightedArray` constructors to sanitize value/precision
inputs and return cleaned arrays `(vals, prec)`.

This method accepts arrays that may contain `Missing` values. Entries where
either value or precision is missing are mapped to `(0, 0)` before delegating
to the real-valued implementation.

"""
function filterbaddata(
        val::AbstractArray{<:Union{Missing, Real}, N},
        pre::AbstractArray{<:Union{Missing, Real}, N}
    ) where {N}
    Tv = Base.nonmissingtype(eltype(val))
    Tp = Base.nonmissingtype(eltype(pre))
    T = promote_type(Tv, Tp)
    T <: Real || throw(ArgumentError("filterbaddata: value and precision arrays must have a real element type"))

    if length(val) == 0
        return similar(val, T), similar(pre, T)
    end
    prec = map((v, p) -> ismissing(v) || ismissing(p) ? zero(T) : T(p), val, pre)
    vals = map((v, p) -> ismissing(v) || ismissing(p) ? zero(T) : T(v), val, pre)
    vals, prec = filterbaddata(vals, prec)
    return vals, prec
end

"""
    filterbaddata(val, pre)

Private helper used by `WeightedArray` constructors to sanitize real-valued
inputs and return cleaned arrays `(vals, prec)`.

Behavior:
- Promotes values and precisions to a common real type.
- Replaces non-finite values with zero values.
- Replaces non-finite precisions with zero precision.

"""
function filterbaddata(
        val::AbstractArray{Tv, N},
        pre::AbstractArray{Tp, N}
    ) where {N, Tv <: Real, Tp <: Real}
    T = promote_type(Tv, Tp)
    T <: Real || throw(ArgumentError("filterbaddata: value and precision arrays must have a real element type"))

    vals = T.(val)
    prec = T.(pre)
    return filterbaddata(vals, prec)
end

function filterbaddata(
        val::AbstractArray{T, N},
        pre::AbstractArray{T, N}
    ) where {N, T <: Real}

    if length(val) == 0
        return val, pre
    end
    #=   if VERSION < v"1.11"
        vals = T.(val)
        prec = T.(pre)
        valid = isfinite.(vals) .& isfinite.(prec)
        z = zero(T)
        vals = ifelse.(valid, vals, z)
        prec = ifelse.(valid, prec, z)
        return vals, prec
    else =#
    pre = map!((v, p) -> !isfinite(v) || !isfinite(p) ? zero(T) : p, pre, val, pre)
    val = map!((v, p) -> !isfinite(v) || !isfinite(p) ? zero(T) : v, val, val, pre)
    return val, pre
    #   end

end

"""
    filterbaddata!(data::WeightedArray, goodmask::AbstractArray{Bool})

Mask bad entries in-place by setting precision to zero where `goodmask` is `false`.
Entries where `goodmask` is `true` keep their original precision. Values are left
unchanged. `goodmask` must have the same shape as `data`.

Returns `data`.
"""
function filterbaddata!(data::WeightedArray{T}, goodmask::AbstractArray{Bool}) where {T <: Real}
    size(goodmask) == size(data) || throw(DimensionMismatch("filterbaddata!: mask must have the same size as data"))
    prec = get_precision(data)
    map!((p, good) -> good ? p : zero(T), prec, prec, goodmask)
    return data
end

"""
    filterbaddata(data::WeightedArray, goodmask::AbstractArray{Bool})

Non-mutating counterpart of `filterbaddata!`.

Returns a new `WeightedArray` where precision is set to zero at entries where
`goodmask` is `false`, while leaving the input `data` unchanged.
"""
function filterbaddata(data::WeightedArray, goodmask::AbstractArray{Bool})
    return filterbaddata!(WeightedArray(copy(get_value(data)), copy(get_precision(data))), goodmask)
end


TypeUtils.get_precision(::Type{<:WeightedArray{T}}) where {T} = T


Base.zeros(::Type{WeightedValue{T1}}, dims::Int...) where {T1 <: Real} = WeightedArray(zeros(T1, dims...), fill(T1(+Inf), dims...))

Base.:+(A::WeightedArray, B::WeightedArray) = WeightedArray(A.value .+ B.value, inv.(inv.(A.precision) .+ inv.(B.precision)))
Broadcast.broadcasted(::typeof(+), A::WeightedArray, B::WeightedArray) = A + B
Base.:-(A::WeightedArray, B::WeightedArray) = WeightedArray(A.value .- B.value, inv.(inv.(A.precision) .+ inv.(B.precision)))
Broadcast.broadcasted(::typeof(-), A::WeightedArray, B::WeightedArray) = A - B

# same result as reducing with `+`, but sums variances: one division per element instead of three
function Base.sum(A::WeightedArray; dims = :)
    v = sum(get_value(A); dims)
    p = inv.(sum(inv, get_precision(A); dims, init = zero(eltype(get_precision(A)))))
    return dims isa Colon ? WeightedValue(v, p) : _WeightedArray(v, p)
end

Base.:+((; value, precision)::WeightedArray, B::Union{T, AbstractArray{T}}) where {T <: Real} = WeightedArray(value .+ B, precision)
Broadcast.broadcasted(::typeof(+), A::WeightedArray, B::Union{T, AbstractArray{T}}) where {T <: Real} = A + B
Base.:+(A::Union{T, AbstractArray{T}}, B::WeightedArray) where {T <: Real} = B + A
Broadcast.broadcasted(::typeof(+), A::Union{T, AbstractArray{T}}, B::WeightedArray) where {T <: Real} = B + A
Base.:-((; value, precision)::WeightedArray, B::Union{T, AbstractArray{T}}) where {T <: Real} = WeightedArray(value .- B, precision)
Broadcast.broadcasted(::typeof(-), A::WeightedArray, B::Union{T, AbstractArray{T}}) where {T <: Real} = A - B
Base.:-(A::Union{T, AbstractArray{T}}, (; value, precision)::WeightedArray) where {T <: Real} = WeightedArray(A .- value, precision)
Broadcast.broadcasted(::typeof(-), A::Union{T, AbstractArray{T}}, B::WeightedArray) where {T <: Real} = A - B

Base.:/((; value, precision)::WeightedArray, B::Number) = WeightedArray(value ./ B, B^2 .* precision)
Broadcast.broadcasted(::typeof(/), A::WeightedArray, B::Number) = A / B
Broadcast.broadcasted(::typeof(/), (; value, precision)::WeightedArray, B::AbstractArray{<:Real}) = WeightedArray(value ./ B, B .^ 2 .* precision)
Base.:/(A::Number, (; value, precision)::WeightedArray) = WeightedArray(A ./ value, inv.(precision) ./ A .^ 2)
Broadcast.broadcasted(::typeof(/), A::Number, B::WeightedArray) = A / B
Broadcast.broadcasted(::typeof(/), A::AbstractArray{<:Real}, (; value, precision)::WeightedArray) = WeightedArray(A ./ value, inv.(precision) ./ A .^ 2)

Base.:*(B::Number, (; value, precision)::WeightedArray) = WeightedArray(value .* B, precision ./ B .^ 2)
Broadcast.broadcasted(::typeof(*), B::Number, A::WeightedArray) = B * A
Broadcast.broadcasted(::typeof(*), B::AbstractArray{<:Real}, (; value, precision)::WeightedArray) = WeightedArray(value .* B, precision ./ B .^ 2)
Base.:*(A::WeightedArray, B::Number) = B * A
Broadcast.broadcasted(::typeof(*), A::WeightedArray, B::Number) = B * A
Broadcast.broadcasted(::typeof(*), A::WeightedArray, B::AbstractArray{<:Real}) = B .* A

Base.:*(::WeightedArray, ::WeightedArray) = throw(ArgumentError("multiplication of WeightedArray objects is not supported"))
Base.:/(::WeightedArray, ::WeightedArray) = throw(ArgumentError("division of WeightedArray objects is not supported"))

Base.view(A::WeightedArray, I...) = _WeightedArray(view(get_value(A), I...), view(get_precision(A), I...))

get_value(x::WeightedArray) = x.args[1]
get_precision(x::WeightedArray) = x.args[2]

Base.reshape(A::WeightedArray, dims::Union{Colon, Int64}...) = _WeightedArray(reshape(get_value(A), dims...), reshape(get_precision(A), dims...))
Base.reshape(A::WeightedArray, ::Colon) = _WeightedArray(reshape(get_value(A), :), reshape(get_precision(A), :))

Base.propertynames(::WeightedArray) = (:value, :precision)
function Base.getproperty(A::WeightedArray, s::Symbol)
    if s == :value
        return get_value(A)
    elseif s == :precision
        return get_precision(A)
    else
        getfield(A, s)
    end
end


function Base.summary(io::IO, A::WeightedArray{T, N}) where {T, N}
    shape = N == 1 ? "$(length(A))-element" : Base.dims2string(size(A))
    return print(io, shape, " WeightedArray{", T, ", ", N, "} (alias of ", typeof(A), "):")
end
