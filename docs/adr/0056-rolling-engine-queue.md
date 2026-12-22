# ADR-0056: Rolling Engine Queue

- Status: Accepted
- Date: 2026-12-14
- Supersedes: Ordered batch execution for eager scientific chunks, as
  distinguished from ordered collection in
  [ADR-0011](0011-engine-output-execution-and-progress.md).

## Context

Eager engines drained each batch before submitting more farm or point chunks.
Workers that finished early sat idle until the remaining chunks completed.
Output and cache updates must still follow the order in
[ADR-0011](0011-engine-output-execution-and-progress.md).

## Decision

`PoolEngine` refills eager queues on any completion. It allows up to twice the
worker count in chunks not yet observed complete and up to three times the
worker count in unmerged chunks overall. The latter limit includes results
waiting for an older chunk. If that window fills, dispatch waits for its oldest
chunk. This bounds queue entries, not bytes or the size of the final result.

Backends wait using their native completion mechanisms. The parent still
merges outputs and cache updates in submission order and drains outstanding
workers before releasing shared storage on failure. NumPy and single-chunk
execution remain synchronous. Lazy Dask graph batches and output-writer
batches are unchanged. No engine settings or chunk sizes change.

## Verification

The [engine tests](../../tests/0_consistency/engines/test_output_execution.py)
hold an early chunk to verify that dispatch refills up to the cap, then check
ordered cache merges and worker-failure cleanup. Farm and point parity tests
compare chunks across backends against synchronous execution.

## Alternatives Considered

Waiting only for the oldest chunk before refilling preserves order but leaves
workers idle behind stragglers. Refilling without an overall window lets a
single straggler accumulate unbounded completed results.
