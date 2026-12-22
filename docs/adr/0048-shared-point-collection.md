# ADR-0048: Shared Point Collection

- Status: Accepted
- Date: 2026-12-01
- Supersedes: The `update_results()` hook and writer buffering in
  [ADR-0010](0010-chunk-based-farm-outputs.md); the
  `get_initial_output_results()` hook name in
  [ADR-0040](0040-explicit-output-data-lifecycle.md); private farm and point
  buffers and fixed final keys in [ADR-0035](0035-fixed-collector-keys.md);
  point-collection ownership and private single-file farm collection in
  [ADR-0046](0046-single-file-farm-writer-and-slice-ownership.md);
  private point-writer buffers in [ADR-0026](0026-analogous-point-result-outputs.md);
  the interval-only writer selector grammar in
  [ADR-0028](0028-aggregation-presets-and-provenance.md);
  initialization-owned output grids in
  [ADR-0012](0012-chunk-animation-output.md) and
  [ADR-0017](0017-constructor-defined-output-contract.md).

## Context

Point writers and slices retained independent scientific buffers even when they
consumed the same `TData`. Farm outputs already share selected fields under fixed
aggregation-specific keys and filter their final results independently.

## Decision

Farm and point collectors and their compatible writers share scientific
payloads by aggregation-specific keys. `result_name_map` can rename finalized
datasets, without changing intermediate keys or restoring `result_name`.
Duplicate final keys still raise an error. Parent initialization uses
`get_initial_collected_results()` and ordered collection uses `collect_results()`;
the explicit ownership and stash rules in ADR-0040 are unchanged.

`PointResultsOutput` owns the analogous point contract. Point writers,
`PointCalculator` and `SliceData` inherit its collection path. Point roses
share the point evaluation path but collect only their own bin statistics.
`FC.POINT_RESULTS`, `FC.TOTAL_POINT_RESULTS` and their `FC.MEAN_*` counterparts
identify shared intermediate data, independently of final `result_name_map`
entries. Outputs extend matching fields without replacing existing arrays.
Outputs leave shared chunks available to siblings and select their own fields
and reduction inputs before assembling tiles. Writers return no point dataset.
Point calculators using farm weights share statistics only
with calculators using the same turbine position, not with point-weighted
means. Result naming is independent of the public point dimensions.

Supplied targets take precedence and bypass coordinate preparation. Otherwise,
the algorithm requests the first configured locations through `get_calc_points()`
before the output starts running. `calc_outputs()` delegates them as target data
and uses the source's ambient setting unless overridden by the caller;
`calc_farm()` passes them as run-owned `FC.POINTS` inputs for bounded evaluation
within each state chunk. The run carries the selected source's path so earlier
and later outputs can reuse the same targets without changing callback order.
Precomputed inputs use their own state order unless the caller selects another;
farm and model fields align by state label. Multi-plane formatting groups
supplied points by actual position and validates the configured grid.
Static farm targets borrow a read-only broadcast view of the input coordinates.
Output coordinate arrays are not stored in `LoadedData`.
Slice selections, ordering and plot overlays use `self.var()` metadata, not
copies of scientific point fields.

On chunking engines, `calc_points()` and point `calc_outputs()` dispatch the
Cartesian product of state and target chunks. A farm run dispatches state chunks
only, then evaluates point blocks sequentially inside each chunk. Explicit
limits cap both axes, including uneven divisions.

State means retain sufficient statistics. Partial slice selections and mixed
interval policies use shared raw fields when reduction must be deferred.
For generated grids in farm runs, standalone point means and flat chains of
point means and mean slices without independent selections reduce one target
block at a time. They reuse one evaluation per block and concatenate reduced
tiles and slice metadata; no full scientific point history is built. Chains
with incompatible selection or calculation hooks keep the shared history path.
Count and calendar writers submit complete intervals in `collect_results()`.
They share one batch on the active engine, with at most one outstanding job
per worker. Finalization waits for remaining files. Between submissions the
writers retain the unfinished interval and, for point writers, the target
tiles of any incomplete state chunk. State means use per-file statistics
rather than state histories. Chunk writers write in `calculate()` with private
payloads that are not added to the shared worker mapping. During
collection, each child receives a shallow copy of the pending key mapping and
removes the keys it handles. The output list releases those keys after all
children have seen the batch, including consumers in nested output lists. No
tile arrays are copied.
Single-file writers retain the selected result until `finalize_results()`.
Farm and point model-book selectors use the plain `_write` suffix for these
single-file writers, with no count, chunk or period component.

## Compatibility And Migration

Remove `FC.SLICE_RESULTS` and private scientific point-buffer contracts.
Sequential animation adapts its step payloads to the shared point schema.
Point source extensions implement `get_calc_points()` only; the engine supplies
the matching state slab without a per-output coordinate lookup in workers.
Unaggregated point collectors consistently return `(state, point)` fields,
independently of result names; NetCDF writers still keep all target points.
Public collectors assemble only the first target point. Coordinates that
are static across all state slabs use read-only broadcast views of one
assembled state row, keeping the logical `(state, point)` dimensions.
Differing configured grids no longer reject an output list: the first
available source supplies its points.

## Consequences

- Matching consumers transport and collect one scientific payload per aggregation.
- Different aggregations coexist under distinct public keys.
- Shared histories can be larger than standalone statistics when independent
  selections or file boundaries require them.
- No multiple inheritance, selection variants or compatibility buffers are needed.

## Verification

The point-output, output-contract, aggregation, payload and animation tests check
array identity, all four aggregations, independent final fields, both output
orders, partial selections, exact writer intervals, first-source reuse and the
state and target limits on the three entry points. They also cover reordered
and subset point reuse, packed coordinates, independent weight sources,
chunk-limited siblings and ambient parity. Generated means are checked for
bounded block widths, one evaluation per block, state-free worker payloads and
numerical results. Streaming tests check early
submission, bounded parallel writes, released writer-only payloads and shared
tile identity in nested lists.
Sequential animation tests cover its adapted lifecycle and frames.

## Alternatives Considered

- Private scientific buffers duplicate shared fields and were rejected.
- Selection-indexed variants add coordination absent from the farm contract and
  were rejected in favour of shared histories when needed.
- A point-loading flag on models would couple reusable initialized outputs
  to the last entry point. Run-local coordinate preparation avoids that state.
