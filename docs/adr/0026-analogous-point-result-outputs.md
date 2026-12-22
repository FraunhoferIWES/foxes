# ADR-0026: Analogous Point Result Outputs

- Status: Accepted; module layout superseded by [ADR-0027](0027-domain-result-aggregation.md)
  and private scientific buffers superseded by [ADR-0048][shared-point-collection].
- Date: 2026-11-11
- Implementation reference: FOXES v1.10.5 (`dev`), not the v1.9 output API.

## Context

Farm results could be collected or written in engine chunks, fixed state counts
or calendar periods. Point results had only a collector. The same file policies
are useful for point data, but a point calculation can be split along both the
state and target axes, and point fields do not include turbine power or capacity.

## Decision

Give point outputs the same file policies and model-book selector conventions as
farm outputs. Writers consume the `TData` tiles supplied by the calculation;
they do not choose the scientific chunk size. A chunk file represents one
state/target tile. Count and calendar writers instead assemble complete target
coverage for their state intervals, even when an interval crosses engine chunk
boundaries. Write failures are reported before the call completes.

Point NetCDF files preserve every target point and its geometry, including
state-dependent positions. An unaggregated public point dataset keeps only the
first target point per target and uses the `point` dimension instead. Use a
writer when the full target-point geometry is needed.

## Current Usage

- `point_results` returns wind speed, direction, turbulence intensity, density,
  their ambient counterparts and weights. Use `point_results_all` for all
  available fields, or `PointResultsOutput(variables=...)` for a specific list.
- Use `point_results_write_chunks` for engine tiles,
  `point_results_write_n100` for files of up to 100 states, or
  `point_results_write_month` for calendar months.
- Import classes from `foxes.models.outputs`. The collector now lives in
  `point_results`, and the writers live together in
  [`point_results_writers`][point-writers]. The original singular writer
  module layout is no longer used.
- Point collectors and compatible siblings can now reuse intermediate fields
  for the same aggregation, while choosing their final fields independently.
  [ADR-0048][shared-point-collection] explains the shared collection path.

## Consequences

- Shared writer policies keep count validation and calendar boundaries
  consistent across farm and point outputs.
- An unfinished interval or an incomplete set of target tiles still requires
  buffering. Sharing intermediate fields reduces duplication but does not
  guarantee a fixed memory ceiling.

## Verification

[Point output regressions][point-tests] cover both chunk axes, independent
field selection, full writer geometry, exact count and calendar boundaries,
incomplete tiles and write failures.

[point-writers]: https://github.com/FraunhoferIWES/foxes/blob/27e56f13726c830c62d8c933922a61a69eae71c6/foxes/models/outputs/point_results_writers.py
[point-tests]: https://github.com/FraunhoferIWES/foxes/blob/27e56f13726c830c62d8c933922a61a69eae71c6/tests/2_models/test_point_results_outputs.py
[shared-point-collection]: https://github.com/FraunhoferIWES/foxes/blob/27e56f13726c830c62d8c933922a61a69eae71c6/docs/adr/0048-shared-point-collection.md
