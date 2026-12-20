struct L2Loss end

"""
    (loss::L2Loss)((; data, precision)::WeightedValue, model::Number)

Calculate the loss (negloglikelihood) for a weighted data point under a Gaussian model.

## Arguments
- `data`: The observed value in the weighted point.
- `precision`: The precision (inverse variance) associated with the observation.
- `model`: The predicted value from the model.

## Returns
The loss contribution: `(data - model)^2 * precision / 2`
"""
function (::L2Loss)((; value, precision)::WeightedValue, model::Number)
    return (value - model)^2 * precision / 2
end

function (::L2Loss)(value::T, precision::T, model::T) where {T <: Number}
           return (value - model)^2 * precision / 2
end

"""
    loglikelihood(data::WeightedValue, model; loss=L2Loss())

Calculate the negative log-likelihood for a weighted data point.

## Arguments
- `data`: The observed value in the weighted point.
- `model`: The predicted value from the model.
- `loss`: The loss function to use (default: L2 loss).

## Returns
The neg log likelihood value.

## Deprecation note
`likelihood(data, model; loss=...)` is deprecated and forwards to this method.
"""
function loglikelihood(data::WeightedValue, model; loss = L2Loss())
    return loglikelihood(loss, data, model)
end


loglikelihood(loss, data::WeightedValue, model::Number) = loss(data, model)


"""
    get_weights(data::WeightedValue, model; loss=L2Loss())

Calculate the equivalent weight for a given the loss function for IRLS.

## Arguments
- `data`: The observed value in the weighted point.
- `model`: The predicted value from the model.
- `loss`: The loss function to use (default: L2 loss).

## Returns
The equivalent weight.
"""
function get_weights(data::WeightedValue, model; loss = L2Loss())
    return get_weights(loss, data, model)
end

get_weights(_, data::WeightedValue, _::Number) = get_precision(data)


"""
    loglikelihood(data::AbstractArray{<:WeightedValue}, model::AbstractArray; loss=L2Loss())

Calculate the negative log-likelihood for an array of weighted data points.

## Arguments
- `data`: The observed values in the weighted points.
- `model`: The predicted values from the model.
- `loss`: The loss function to use (default: L2 loss).

## Returns
The neg log likelihood value.

## Deprecation note
`likelihood(data, model; loss=...)` is deprecated and forwards to this method.
"""
function loglikelihood(data::AbstractArray{<:WeightedValue}, model::AbstractArray; loss = L2Loss())
    return loglikelihood(loss, data, model)
end

function loglikelihood(loss, data::AbstractArray{WeightedValue{T1}, N}, model::AbstractArray{T2, N}) where {T1, T2, N}
    size(data) == size(model) || throw(DimensionMismatch("loglikelihood: size(data) != size(model)"))
    oncpu(model) || return mapreduce(loss, +, data, model)  # GPU: no scalar indexing
    # branch, not a method: a (::L2Loss, ::WeightedArray) method would be ambiguous with the GPU ext
    loss isa L2Loss && data isa WeightedArray && return _l2loglikelihood(get_value(data), get_precision(data), model)
    return sum(loss(d, m) for (d, m) in zip(data, model))  # mapreduce over 2 arrays materialises the map
end

# reads value/precision arrays directly: getindex on a WeightedArray runs the WeightedValue checks, which block SIMD
function _l2loglikelihood(v, p, m)
    s = zero(promote_type(eltype(v), eltype(m)))
    @inbounds @simd for i in eachindex(v, p, m)
        s += (v[i] - m[i])^2 * p[i]
    end
    return s / 2
end

function get_weights(data::AbstractArray{<:WeightedValue}, model::AbstractArray; loss = L2Loss())
    return get_weights(loss, data, model)
end

function get_weights(_, data::AbstractArray{WeightedValue{T1}, N}, model::AbstractArray{T2, N}) where {T1, T2, N}
    size(data) == size(model) || throw(DimensionMismatch("get_weights: size(data) != size(model)"))
    return get_precision(data)
end

"""
    ScaledL2Loss(; dims=1, nonnegative=false)

Loss object for a scaled least-squares likelihood where the model is multiplied
by a per-slice scaling factor estimated along dimension `dims`.

If `nonnegative=true`, negative or non-finite scale factors are clamped to zero.
"""
struct ScaledL2Loss
    dims::Int
    nonnegative::Bool
end
ScaledL2Loss(; dims = 1, nonnegative = false) = ScaledL2Loss(dims, nonnegative)

function loglikelihood((; dims, nonnegative)::ScaledL2Loss, weighteddata::AbstractArray{WeightedValue{T1}, N}, model::AbstractArray{T2, N}) where {T1, T2, N}
    size(weighteddata) == size(model) || throw(DimensionMismatch("scaledL2loss: size(data) != size(model)"))
    data = get_value(weighteddata)
    p = get_precision(weighteddata)


    a = similar(data, promote_type(T1, T2))  # not similar(data): the model may be wider (Float64, ForwardDiff.Dual)
    b = similar(a)
    @inbounds @simd for i in eachindex(data, model)
        b[i] = model[i] .* p[i] .* data[i]
        a[i] = model[i] .* p[i] .* model[i]
    end

    α = sum(b, dims = dims) ./ sum(a, dims = dims)

    @inbounds @simd for i in eachindex(α)
        if (nonnegative && α[i] < 0) || !isfinite(α[i])
            α[i] = T2(0)
        end
    end
    res = @. (α * model - data)^2 * p
    return sum(res) / 2
end

@deprecate likelihood(args...; kwargs...) loglikelihood(args...; kwargs...) false
