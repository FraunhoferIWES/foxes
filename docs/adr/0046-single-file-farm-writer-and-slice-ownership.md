# ADR-0046: Single-File Farm Writing And Direct Slice Collection

- Status: Accepted
- Date: 2026-11-26
- Supersedes: The private point-collector ownership in [ADR-0018](0018-slice-first-output-hierarchy.md)

## Context

`FarmResultsOutput` already owns field selection, units and independent turbine
and state aggregation, but its results require a separate call to write one
NetCDF file. Count and calendar writers provide different file policies and
share their implementation between farm and point outputs. `PointDataOutput`,
in contrast, has only one consumer, `SliceData`.

## Decision

Add `FarmResultsWriter` in `farm_results_writers`, directly derived from
`FarmResultsOutput`. Accept an explicit `file_name` and `write_nc_pars`, reuse
the collector's reductions and write one NetCDF file during parent-side
finalization. Use private keys for collection and the temporary dataset so
matching collectors and multiple writers compose without public-key conflicts.
Consume writer results instead of returning a dataset. Keep writing options in
run-local initial results and outside running worker models.

Fold the single-consumer `PointDataOutput` class into `SliceData`, retaining
grid loading, bounded point calculation, selection and assembly as focused
methods. Keep the shared count/period policy classes, `DatasetOutput` and
`RoseOutput`, which have multiple consumers.

## Compatibility And Migration

The new writer is selected by constructor; no model-book factory grammar changes.
`file_name` receives no interval suffix. Turbine grouping and normalized state
aggregation retain the collector's dimensions, field values and scientific units.
Writer-only calls return an empty result mapping. Existing count/chunk/calendar
writers, point outputs, YAML/WindIO schemas and algorithm selectors are unchanged.

Remove the private point-collector class and module without an alias. All
maintained slice consumers already derive from `SliceData`; their public
configuration, private slice keys and numerical behavior remain unchanged.

## Consequences

- One-file export needs no state-count estimate or local aggregation/writing wrapper.
- Unreduced writing retains selected histories until finalization, while state
  aggregation retains sufficient statistics rather than state histories.
- Shared interval policies remain deduplicated across farm and point writing.
- `SliceData` becomes longer because it directly owns its numerical lifecycle;
  formatting, collection and reduction remain separate methods.
- File errors propagate through the normal engine lifecycle.

## Verification

Farm-output tests compare single-file writing with matching collectors across
every turbine/state aggregation, exact filenames and multiple composed writers.
Remaining-output tests exercise fresh and supplied results on NumPy/process
engines, inherited verbosity and parent-only options. Existing slice contract,
payload and animation suites verify the unchanged collection lifecycle.

## Alternatives Considered

- Use a count writer sized to the entire run: requires knowing the state count
  and introduces interval filenames for a non-interval policy.
- Duplicate aggregation in the writer: creates competing physical definitions.
- Keep a point-collector base for one subclass: adds inheritance without reuse.
- Inline count/period policies: duplicates code shared by farm and point writers.
