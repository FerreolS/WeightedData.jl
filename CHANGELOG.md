# Changelog

All notable changes to this project are documented in this file.

## [Unreleased]

## [0.5.0] - 2026-12-20

### Fixed

- `a / x` and `a ./ X` for a number or real array `a` returned `inv(precision) / a^2` as the precision; it is now `precision * x^4 / a^2`.
- `using WeightedData` no longer exports the deprecated `value`, `precision` and `likelihood`, so `precision(Float64)` works again in user code.
- `WeightedArray(x, w)` with a scalar `w` accepts any real `w` (e.g. `WeightedArray([1.0], 1)`), throws on a negative or NaN `w`, and stores the precision as an ordinary array, so `filterbaddata!` works on it.
- `WeightedArray(values, precision)` throws `ArgumentError` on a finite negative precision, as `WeightedValue` does; non-finite precisions are still sanitized to zero.
- `WeightedValue(1, 0.5)` promotes value and precision instead of throwing `InexactError`.
- `reshape` and `dropdims` of a `WeightedArray` return a `WeightedArray` for every form of `dims`.

### Changed

- `mean(A, B, ...; dims)` keeps the reduced dimensions with size 1, like `mean(A; dims)`.

### Removed

- The `StructuredArrays` dependency and the `WeightedArray(x, w::MutableUniformArray)` method.

## [0.4.0] - 2026-12-15

### Changed

- `loglikelihood` on CPU no longer allocates a temporary array; with `L2Loss` on a `WeightedArray` it now uses a SIMD loop (~3x faster).
- `sum(::WeightedArray)` (including `dims`) sums variances, with one division per element instead of three (~8x faster).
- Element-wise `mean(A, B, ...)` no longer stacks its inputs with `cat` (~3x faster, less than half the memory); it returns a `WeightedArray` and throws `DimensionMismatch` on arrays of different sizes.
- `mean(A, B, ...; dims)` combines per-array means instead of stacking with `cat` (~1.7x faster, ~150x less memory); `dims` beyond `ndims` is no longer accepted.
- The `ScaledL2Loss` reverse-mode rule uses in-place broadcasts (~1.8x faster, half the memory, no index copy on GPU).
- `view` and `reshape` of a `WeightedArray` no longer re-sanitize the data, so they no longer write to the parent array and are much cheaper.

### Fixed

- `WeightedArray(values, precision)` (and `filterbaddata`) no longer overwrite non-finite entries in the caller's arrays; clean inputs are still wrapped without copying, otherwise sanitized copies are made.
- `ScaledL2Loss` no longer truncates a model with a wider element type (e.g. `Float64` or `ForwardDiff.Dual` on `Float32` data).

## [0.3.7] - 2026-11-18

### Added

- Added conversions between arrays of `Measurements.Measurement` and `WeightedArray`.
- Added unary negation for `WeightedValue`, preserving its precision.

## [0.3.6] - 2026-10-14

### Added

- Add `weightedresidual` to compute the residual for weighted observations.

## [0.3.5] - 2026-09-22

### Added

- Added `WeightedVector{T}` and `WeightedMatrix{T}` aliases for one- and two-dimensional weighted arrays.
- Added dimension-specific constructors for `WeightedVector` and `WeightedMatrix`.

### Changed

- Updated the `Statistics` compatibility bound to support the current release configuration.

## [0.3.4] - 2026-07-01

### Added

- Added public non-mutating `filterbaddata(data::WeightedArray, goodmask)` as a counterpart to `filterbaddata!`.
- Added `dims` keyword support to `mean(A, B, C...; dims=...)` for multi-array weighted means.

### Changed

- Dimension mismatch paths were normalized to explicit `throw(...)` error handling across core and extension likelihood/weighting code paths.
- Enhanced type handling in `loglikelihood` functions for weighted data.
- Relaxed `TypeUtils` compatibility from `1` to `1, 2.0`.

### Fixed

- Fixed type checks in `mean` to enforce correct dimensionality validation for weighted arrays.

### CI

- Bumped `julia-actions/setup-julia` from `v2` to `v3`.
- Bumped `codecov/codecov-action` from `v5` to `v7`.
- Bumped `actions/checkout` from `v6` to `v7`.
- Added Dependabot automerge automation.

## [0.3.3] - 2026-03-20

### Added

- Added constructor coverage tests for `WeightedArray` missing/scalar-weight paths.
- Add `WeightedArray(x)` and `WeightedArray(x, w::MutableUniformArray)` for constant weights

### Fixed

- Fixed `WeightedArray` constructors handling `AbstractArray{<:Union{Missing,Real}}` and scalar weights.
- Fixed Aqua unbound type-parameter diagnostics by binding constructor element type parameters explicitly.

## [0.3.2] - 2026-03-05

### Added

- Improved GPU support for `loglikelihood`, including using robust losses with  additional  tests.

### Changed

- GPU execution path refactored to use an `oncpu` dispatch strategy for the appropriate `mapreduce` behavior.
- `Adapt` moved from weak dependency to regular dependency.
- Dependency and extension wiring around GPU `loglikelihood`/rrule support was revised.
- API documentation updated.

### Fixed

- Fixed `loglikelihood` rrule behavior for `ScaledL2Loss` on GPU.
- Fixed type issues in GPU robust `loglikelihood` rrules and cleaned unused `ChainRulesCore` import usage.

### Removed

- Removed `WeightedDataAcceleratedKernelsChainRulesCoreExt` and its dedicated test file.

## [0.3.1] - 2026-03-04

### Added

- Additional tests for `WeightedDataAdaptExt` to verify backend/storage preservation when adapting `WeightedArray` values and precisions.
- Expanded  documentation.

### Fixed

- Fixed type instability in `mean(::WeightedArray; dims=...)` caused by empty-array paths in `filterbaddata`, restoring `@inferred` stability.

## [0.3.0] - 2026-03-04

### Added

- `WeightedDataAdaptExt` support for adapting `WeightedArray` containers across backends via `Adapt.adapt`.
- `WeightedDataGPUArraysExt` support for generic `loglikelihood` evaluation on GPU-backed `WeightedArray` values (`AnyGPUArray`) and GPU-aware plain-text display.
- `WeightedDataRobustModelsGPUArraysExt` support for robust `loglikelihood` on GPU-backed `WeightedArray` values (`AnyGPUArray`) with `RobustModels.LossFunction`.

### Fixed

- `WeightedDataRobustModelsGPUArraysExt` now imports `AnyGPUArray` explicitly.
- `WeightedDataRobustModelsGPUArraysExt.loglikelihood` now uses an explicit `init` value in GPU `mapreduce` to avoid output-type inference errors.
- `WeightedDataRobustModelsGPUArraysExt.loglikelihood` now imports and calls `rho` directly from `RobustModels`, preventing `UndefVarError` during GPU execution.
- Public API and internals now consistently use `get_value` / `get_precision`; deprecated getter usage was removed from source, extensions, tests, and docs examples.
- `filterbaddata!` behavior was clarified and documented; shape validation now raises `DimensionMismatch` for invalid masks.

## [0.2.0] - 2026-02-26

### Breaking changes

- Weighted mean API migrated to `Statistics.mean` for `WeightedValue` and weighted arrays.
- Likelihood API migrated to `StatsAPI.loglikelihood` as the canonical entry point.

### Added

- `Statistics.var` support:
  - `var(x::WeightedValue) = 1 / get_precision(x)`
  - `var(x::AbstractArray{<:WeightedValue}) = 1 ./ get_precision(x)`
- `Statistics.std` support:
  - `std(x::WeightedValue) = sqrt(var(x))`
  - `std(x::AbstractArray{<:WeightedValue}) = sqrt.(var(x))`
- `StatsAPI` dependency and direct `loglikelihood` integration.
- Explicit import hygiene checks in CI via `ExplicitImports.jl`.

### Changed

- Documentation and README examples updated to `mean`/`var`/`std` and `loglikelihood`.
- `ChainRulesCore` extension updated to provide rrules for `loglikelihood`.
- Internal module imports standardized to explicit `import` style.

### Compatibility notes

- `likelihood(...)` is deprecated and forwards to `loglikelihood(...)` (with deprecation warning).
- Users are encouraged to migrate to `StatsAPI.loglikelihood`.

---

## Road to 1.0 checklist

Use this list before releasing `1.0.0`:

- [ ] No planned breaking API renames/removals in the next 1-2 minor cycles.
- [ ] Keep compatibility aliases (if any) for at least one minor release and mark deprecation timeline.
- [ ] Public API list explicitly documented (types/functions intended for external use).
- [ ] Docs include migration notes from pre-`0.2` APIs.
- [ ] CI matrix and Aqua checks stable for at least one release cycle.
- [ ] Extension behavior (`RobustModels`, `Measurements`, `Uncertain`, `OnlineSampleStatistics`, `ChainRulesCore`) validated end-to-end.
- [ ] Register and tag at least one `0.2.x` patch/minor with no emergency API rollback.
- [ ] Confirm semver policy in README (what counts as breaking after 1.0).
