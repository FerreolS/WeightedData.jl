@testset "WeightedArray.jl" begin
    A = [WeightedValue(1.0, 0.5), WeightedValue(2.0, 0.5)]

    A_summary = WeightedArray([1.0, 2.0], [0.5, 0.2])
    @test A_summary isa WeightedVector{Float64}
    @test WeightedArray{Float64, 1} === WeightedVector{Float64}
    @test WeightedArray(ones(2, 2), ones(2, 2)) isa WeightedMatrix{Float64}
    @test WeightedArray{Float64, 2} === WeightedMatrix{Float64}
    @test WeightedVector([1.0, 2.0], [0.5, 0.2]) == A_summary
    @test WeightedMatrix(ones(2, 2), ones(2, 2)) isa WeightedMatrix{Float64}
    s_summary = sprint(summary, A_summary)
    @test startswith(s_summary, "2-element WeightedArray{Float64, 1} (alias of ZippedArrays.ZippedVector{WeightedValue{Float64}")
    @test endswith(s_summary, "):")


    @test WeightedData.get_value(A) == [1.0, 2.0]
    @test WeightedData.get_precision(A) == [0.5, 0.5]


    B = deepcopy(A)
    @test B == WeightedArray(A)
    @test B == WeightedArray(WeightedArray(A))

    @test WeightedArray([1.0, missing], ones(2)) == WeightedArray([WeightedValue(1.0, 1.0), WeightedValue(0.0, 0.0)])
    #@test WeightedArray(ones(2, 3)) == WeightedArray(ones(2, 3), ones(2, 3))
    @test WeightedArray([missing, 1.0], ones(2)) == WeightedArray([WeightedValue(0.0, 0.0), WeightedValue(1.0, 1.0)])
    @test WeightedVector([missing, missing]) == zeros(WeightedValue{Float64}, 2)

    z = zeros(WeightedValue{Float64}, 2, 3)
    @test z isa WeightedArray
    @test eltype(z) == WeightedValue{Float64}
    @test TypeUtils.get_precision(z) == Float64

    @test size(z) == (2, 3)
    @test all(wv -> wv == WeightedValue(0.0, 0.0), z)


    A = [1.0, 2.0, 3.0]
    B = [0.1, 0.2, 0.3]
    weighted_array = WeightedArray(A, B)
    @test get_value(weighted_array) == A
    @test get_precision(weighted_array) == B
    @test propertynames(weighted_array) == (:value, :precision)
    @test weighted_array.value == A
    @test weighted_array.precision == B


    @test size(weighted_array) == (3,)
    @test @inferred(get_value(weighted_array)) == A
    @test @inferred(get_precision(weighted_array)) == B

    @test reshape(weighted_array, 3, 1) == WeightedArray(reshape(A, 3, 1), reshape(B, 3, 1))
    @test reshape(weighted_array, :) == WeightedArray(reshape(A, :), reshape(B, :))

    C = WeightedArray([1.0, 2.0, 3.0], [1, 1, 0.5])
    @test @inferred(mean(C)) == WeightedValue{Float64}(1.8, 2.5)
    @test @inferred(mean(C, C)) == WeightedArray([1.0, 2.0, 3.0], [2, 2, 1])
    @test_throws DimensionMismatch mean(WeightedArray(ones(1, 3)), WeightedArray(ones(2, 3)))
    @test @inferred(var(C)) == [1.0, 1.0, 2.0]
    @test @inferred(std(C)) == [1.0, 1.0, sqrt(2.0)]

    D = WeightedArray(ones(Float32, 2, 2), ones(Float32, 2, 2))
    E = WeightedArray(ones(Float32, 2, 2), ones(Float32, 2, 2))
    @test @inferred(mean(D; dims = 2)) == WeightedArray(ones(Float32, 2, 1), 2 * ones(2, 1))
    @test @inferred(mean(D, E; dims = 2)) == WeightedArray(ones(Float32, 2, 1), 4 * ones(Float32, 2, 1))
    @test mean(D, E; dims = 2) isa WeightedArray
    @test dropdims(mean(D; dims = 2); dims = 2) isa WeightedArray
    @test reshape(D, 4) isa WeightedArray && reshape(D, :) isa WeightedArray && reshape(D, (1, 4)) isa WeightedArray
    @test @inferred(var(D)) == ones(Float32, 2, 2)
    @test @inferred(std(D)) == ones(Float32, 2, 2)
    @test TypeUtils.get_precision(D) == Float32


end

@testset "WeightedArray constructor coverage" begin
    @test WeightedArray([1.0, missing]) == WeightedArray([1.0, 0.0], [1.0, 0.0])

    A = WeightedArray([1.0, missing], 2.0)
    @test get_value(A) == [1.0, 0.0]
    @test get_precision(A) == [2.0, 0.0]

    B = WeightedArray([1.0, 2.0], 3.0)
    @test get_value(B) == [1.0, 2.0]
    @test get_precision(B) == [3.0, 3.0]

    C = WeightedArray([1.0, Inf], 4.0)
    @test get_value(C) == [1.0, 0.0]
    @test get_precision(C) == [4.0, 0.0]

    @test WeightedArray([1.0, 2.0], 1) == WeightedArray([1.0, 2.0], [1.0, 1.0])
    @test_throws ArgumentError WeightedArray([1.0, 2.0], -1.0)
    @test_throws ArgumentError WeightedArray([1.0, 2.0], NaN)
    @test_throws ArgumentError WeightedArray([1.0, 2.0], [1.0, -1.0])
    @test_throws ArgumentError WeightedArray([1.0, NaN], [1.0, -1.0])     # slow (sanitizing) path too
    @test_throws ArgumentError WeightedArray([1.0, missing], [-1, 1.0f0])  # missing / promoting path too
    @test get_precision(WeightedArray([1.0, 2.0], [1.0, -Inf])) == [1.0, 0.0]  # non-finite is still sanitized
    # a uniform precision is an ordinary array, so it can be masked in place
    @test get_precision(WeightedData.filterbaddata!(WeightedArray([1.0, 2.0]), [true, false])) == [1.0, 0.0]
end

@testset "WeightedArray arithmetic operations" begin
    A = WeightedArray([1.0, 2.0], [0.5, 0.2])
    B = WeightedArray([3.0, 4.0], [0.5, 0.8])

    # Test addition
    C = A + B
    @test C isa WeightedArray
    @test get_value(C) ≈ [4.0, 6.0]
    @test get_precision(C) ≈ [0.25, 0.16] # inv(inv(0.5)+inv(0.5)) = 0.25, inv(inv(0.2)+inv(0.8)) = 0.16
    @test C == A .+ B

    # Test subtraction
    D = A - B
    @test D isa WeightedArray
    @test D == A .- B
    @test get_value(D) ≈ [-2.0, -2.0]
    @test get_precision(D) ≈ [0.25, 0.16]

    # Test WeightedArray + Number
    E = A + 2.0
    @test E isa WeightedArray
    @test E == A .+ 2.0
    @test get_value(E) ≈ [3.0, 4.0]
    @test get_precision(E) == [0.5, 0.2]

    # Test Number + WeightedArray
    F = 2.0 + A
    @test F isa WeightedArray
    @test F == 2.0 .+ A
    @test get_value(F) ≈ [3.0, 4.0]
    @test get_precision(F) == [0.5, 0.2]

    # Test WeightedArray - Number
    G = A - 1.0
    @test G isa WeightedArray
    @test G == A .- 1.0
    @test get_value(G) ≈ [0.0, 1.0]
    @test get_precision(G) == [0.5, 0.2]

    # Test Number - WeightedArray
    H = 5.0 - A
    @test H isa WeightedArray
    @test H == 5.0 .- A
    @test get_value(H) ≈ [4.0, 3.0]
    @test get_precision(H) == [0.5, 0.2]

    # Test WeightedArray / Number
    I = A / 2.0
    @test I isa WeightedArray
    @test I == A ./ 2.0
    @test get_value(I) ≈ [0.5, 1.0]
    @test get_precision(I) ≈ [2.0, 0.8] # 2^2 * precision

    # Test Number / WeightedArray
    J = 2.0 / A
    @test J isa WeightedArray
    @test J == 2.0 ./ A
    @test get_value(J) ≈ [2.0, 1.0]
    @test get_precision(J) ≈ [0.5 * 1.0^4 / 2.0^2, 0.2 * 2.0^4 / 2.0^2] # precision * value^4 / 2^2

    # Test Number * WeightedArray
    K = 3.0 * A
    @test K isa WeightedArray
    @test K == 3.0 .* A
    @test get_value(K) ≈ [3.0, 6.0]
    @test get_precision(K) ≈ [0.5 / 9.0, 0.2 / 9.0] # precision / 3^2

    # Test WeightedArray * Number
    L = A * 3.0
    @test L isa WeightedArray
    @test L == A .* 3.0
    @test get_value(L) ≈ [3.0, 6.0]
    @test get_precision(L) ≈ [0.5 / 9.0, 0.2 / 9.0]

    # Test unsupported WeightedArray * WeightedArray
    @test_throws ArgumentError A * B

    # Test unsupported WeightedArray / WeightedArray
    @test_throws ArgumentError A / B
end

@testset "WeightedArray arithmetic with   arrays" begin
    A = WeightedArray([1.0, 2.0], [0.5, 0.2])


    # WeightedArray + Array
    arr = [2.0, 3.0]
    res = A + arr
    @test get_value(res) == [3.0, 5.0]
    @test get_precision(res) == [0.5, 0.2]


    # Array + WeightedArray
    @test get_value(arr + A) == [3.0, 5.0]
    @test get_precision(arr + A) == [0.5, 0.2]
    @test (arr + A) == arr .+ A

    # WeightedArray - Array
    @test get_value(A - arr) == [-1.0, -1.0]
    @test get_precision(A - arr) == [0.5, 0.2]
    @test (A - arr) == A .- arr

    # Array - WeightedArray
    @test get_value(arr - A) == [1.0, 1.0]
    @test get_precision(arr - A) == [0.5, 0.2]
    @test (arr - A) == arr .- A

    # WeightedArray / Array
    arr2 = [2.0, 4.0]
    res2 = A ./ arr2
    @test get_value(res2) == [0.5, 0.5]
    @test get_precision(res2) ≈ [2.0, 3.2]

    # Array / WeightedArray
    arr3 = [2.0, 4.0]
    res3 = arr3 ./ A
    @test get_value(res3) == [2.0, 2.0]
    @test get_precision(res3) ≈ [0.5 * 1.0^4 / 2.0^2, 0.2 * 2.0^4 / 4.0^2] # precision * value^4 / arr^2

    # Array * WeightedArray
    arr4 = [2.0, 4.0]
    res4 = arr4 .* A
    @test get_value(res4) == [2.0, 8.0]
    @test get_precision(res4) ≈ [0.125, 0.0125]

    # WeightedArray * Array
    arr5 = [2.0, 4.0]
    res5 = A .* arr5
    @test get_value(res5) == [2.0, 8.0]
    @test get_precision(res5) ≈ [0.125, 0.0125]
end

@testset "filterbaddata!" begin
    data = WeightedArray([1.0, 2.0, 3.0], [4.0, 5.0, 6.0])
    values_before = copy(get_value(data))
    precisions_ref = get_precision(data)

    out = WeightedData.filterbaddata!(data, Bool[true, false, true])
    @test out === data
    @test get_precision(out) === precisions_ref
    @test get_value(data) == values_before
    @test get_precision(data) == [4.0, 0.0, 6.0]

    @test_throws DimensionMismatch WeightedData.filterbaddata!(data, Bool[true, false])
end

@testset "filterbaddata" begin
    data = WeightedArray([1.0, 2.0, 3.0], [4.0, 5.0, 6.0])
    out = WeightedData.filterbaddata(data, Bool[true, false, true])

    @test out !== data
    @test get_value(out) == [1.0, 2.0, 3.0]
    @test get_precision(out) == [4.0, 0.0, 6.0]
    @test get_precision(data) == [4.0, 5.0, 6.0]

    @test_throws DimensionMismatch WeightedData.filterbaddata(data, Bool[true, false])
end

@testset "deprecated names are not exported" begin
    # exporting them would make `precision(Float64)` ambiguous after `using WeightedData`
    @test !Base.isexported(WeightedData, :precision)
    @test !Base.isexported(WeightedData, :value)
    @test !Base.isexported(WeightedData, :likelihood)
end

@testset "WeightedValue extra coverage" begin
    @test WeightedValue(missing, 1.0) == WeightedValue(0.0, 0.0)
    @test WeightedValue(missing) == WeightedValue(0, 0)

    @test WeightedValue(NaN, 1.0) == WeightedValue(0.0, 0.0)
    @test WeightedValue(Inf, 1.0) == WeightedValue(0.0, 0.0)

    w = WeightedValue(1.0, 9.0)
    s = sprint(io -> show(IOContext(io, :error_digits => 1), w))
    @test s == "1.0 ± 0.3"
end

@testset "sum" begin
    W = WeightedArray([1.0 2.0; 3.0 4.0], [1.0 0.0; 4.0 2.0])
    ref(x) = reduce(+, collect(x))  # pairwise `+` on WeightedValue
    same(a, b) = get_value(a) ≈ get_value(b) && get_precision(a) ≈ get_precision(b)
    @test same(sum(W), ref(W))
    @test same(sum(W; dims = 1), [ref(W[:, 1]) ref(W[:, 2])])
    @test same(sum(W; dims = 2), reshape([ref(W[1, :]), ref(W[2, :])], 2, 1))
    @test sum(WeightedArray(Float64[], Float64[])) == zero(WeightedValue{Float64})
end

@testset "constructor does not modify its inputs" begin
    v = [1.0, NaN, 3.0]
    p = [1.0, 2.0, Inf]
    W = WeightedArray(v, p)
    @test isequal(v, [1.0, NaN, 3.0]) && isequal(p, [1.0, 2.0, Inf])
    @test get_value(W) == [1.0, 0.0, 3.0] && get_precision(W) == [1.0, 0.0, 0.0]
    clean = [1.0, 2.0]
    @test get_value(WeightedArray(clean, [1.0, 1.0])) === clean  # no copy when nothing to clean
end
