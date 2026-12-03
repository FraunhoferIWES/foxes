# ADR-0049: Position-keyed Layout JSON

- Status: Accepted
- Date: 2026-12-02

## Context

Keying layout records by turbine name silently lost records when multiple
turbines shared a name. Names and turbine IDs do not define farm order.

## Decision

Keep the farm name as the top-level key. Under it, store records in a
`turbines` object keyed by stringified zero-based farm position. Each record
preserves `id`, `name`, `UTMX` and `UTMY`. Read in numeric position order,
independently of the order in the file. The `turbines` container distinguishes
the new layout from legacy files with numeric turbine names.

## Consequences

Both export and import use the same structure, also returned by
`FarmLayoutOutput(operation="get_layout_dict")`. Legacy name-keyed files must
be converted; the reader fails with instructions instead of guessing. The
[Inputs guide](../source/inputs.rst#farm-layout-json) describes the schema and
conversion.
