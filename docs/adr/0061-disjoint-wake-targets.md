# ADR-0061: Disjoint Wake Targets and Ambient Ordering

- Status: Accepted
- Date: 2026-12-22
- Supersedes: The single-slice streamline sweep in [ADR-0060](0060-streamline-task-lifetime.md).

## Context

A source's first-to-last receiver range can contain many unrelated turbines
even when the dependency graph is sparse. Masking projections avoids segment
work on misses but still allocates and processes that full range.
Ambient-only farm calculations also do not need a certified dependency graph.

## Decision

The `WakeFrame.get_farm_wake_targets()` contract accepts either one bound pair
per source or a callable yielding increasing, nonoverlapping contiguous target
slices. Both farm solvers use these slices without gathering and scattering
wake deltas. `Streamlines2D` finds contiguous runs in the union of each source's
receivers across states and expands Boolean hits only inside a requested run.
It screens candidates using conservative spatial bounds on short path blocks
before projecting against the full finite path.

Farm initialization calls `WakeFrame.calc_ambient_order()` for ambient-only
calculations. The default delegates to ordinary ordering; `Streamlines2D`
uses mean-direction ordering without integrating streamlines or certifying
wake envelopes.

## Compatibility And Migration

- Single-slice frames and custom hit-mask providers still use their existing
  contract. Model-book selectors and output schemas are unchanged.

## Consequences

- Disjoint evaluation trades extra calls for less work where receiver columns
  are separated. Hits and target-run metadata remain task-local.
- Each run retains the chunk's full state axis; hits that do not occur in all
  states still require a Boolean mask inside that run.

## Verification

[Streamline regressions](../../tests/0_consistency/algorithms/test_straight_wakes.py)
count target slots and ordering projections, compare wake values with a
straight-frame reference, and exercise ambient-only runs.

## Alternatives Considered

- Keeping a single slice still materializes its gaps, even with sparse hits.
- Gathering arbitrary receiver columns requires copying targets and scattering
  wake deltas. Contiguous runs keep the existing sweep views.
- Treating ambient-only ordering as a solver-wide projection would bypass
  ordering behavior owned by individual frames.

## References

- [Architecture](../architecture.md#hpc-design-scenarios)
- [Wake frames](../source/models.rst)
