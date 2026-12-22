# ADR-0041: Parent-Only Processing Of Supplied Results

- Status: Accepted
- Date: 2026-11-13
- Implementation reference: FOXES v1.10.5 (`dev`), not the v1.9 output API.

## Context

With supplied farm results, a plain `StateTurbineTable` only selects, formats
and optionally writes data. Running an empty scientific chain made the engine
split, transport and reconstruct that dataset anyway. Aggregating tables,
unlike plain tables, still benefit from worker reductions.

## Decision

Keep output-only work inside the engine lifecycle without requiring a
scientific model. `Downwind.calc_outputs()` can then pass `model=None` for
supplied farm results when no point calculation is requested. The engine
selects the supplied data before preparing outputs and dispatches chunks only
if an output needs them. Setup, finalization and cleanup still run.

`Output.requires_chunk_calculation` defaults to true. A plain table needs no
chunks; a table with state or turbine aggregation still does. For a mixed
`OutputList`, workers skip the parent-only children during output-only
execution, while all children still finalize. A fresh scientific run still
calculates the selected outputs on its chunks.

Select rows before loading or converting fields. A plain
[`StateTurbineTable`][table-source] borrows the selected dataset in a run-local
entry and formats it on the parent during finalization. It preserves input
metadata, does not mutate the supplied dataset and reuses the same power unit
conversion as the other outputs.

## Current Usage

No separate option is needed for the fast path. Supply existing results and
leave state and turbine aggregation off:

```python
from foxes import variables as FV
from foxes.models.outputs import StateTurbineTable

table = algo.calc_outputs(
    farm_results=farm_results,
    outputs=StateTurbineTable(variables=[FV.P]),
)
```

Use `states_sel` on `calc_outputs()` to select state labels before a reduction.
Enabling aggregation or requesting fresh point calculations still runs the
necessary work.

## Consequences

- Plain tables avoid worker dispatch and reconstruction without changing their
  public configuration or result shape.
- Keeping the path inside the engine avoids a separate lifecycle for tables.
  Disabling chunks for all tables would also remove parallel reductions.

## Verification

[Table regressions][table-tests] explicitly forbid worker dispatch for a
supplied plain table. They also cover selected rows, units, mixed output lists,
aggregation and cleanup on failure. [ADR-0040][output-lifecycle] describes the
output data lifecycle this path preserves.

[table-source]: https://github.com/FraunhoferIWES/foxes/blob/27e56f13726c830c62d8c933922a61a69eae71c6/foxes/models/outputs/state_turbine_table.py
[table-tests]: https://github.com/FraunhoferIWES/foxes/blob/27e56f13726c830c62d8c933922a61a69eae71c6/tests/2_models/test_remaining_outputs.py#L843
[output-lifecycle]: https://github.com/FraunhoferIWES/foxes/blob/27e56f13726c830c62d8c933922a61a69eae71c6/docs/adr/0040-explicit-output-data-lifecycle.md
