# ADR-0060: Task-Local Streamlines and Safe Farm Ordering

- Status: Accepted
- Date: 2026-12-22
- Supersedes: Uncertified ordering and trajectory lifetime in [ADR-0059](0059-streamline-dependency-ordering.md).

## Context

The algorithm chunk store could retain and transfer an entire run's trajectories,
while point tasks depended on cache entries from particular farm or point chunks.
Lexicographic projection could also order receivers before potential sources
without detecting the omitted wakes. Neither behavior meets the correctness
and bounded-memory requirements of the
[HPC design scenario](../architecture.md#hpc-design-scenarios).

## Decision

`Streamlines2D` owns trajectories in task-local `MData.extra_data`, alongside
the sparse dependency graph when there is one. It stores horizontal knots only,
computes them from the task's state and hub data, and maps the canonical source
order into the caller's turbine order. No trajectory enters the algorithm
chunk store or transfers between ranks. Each point chunk can run independently
and never uses the farm hit graph. In the farm sweep, the frame projects only
marked hits and preserves the contiguous slice layout for wake accumulation.

A one-pass solver needs certified dependencies. Threshold mode still
requires compatible envelopes. With thresholds disabled, the frame uses
certified full support where available; otherwise, it requires the `Iterative`
farm solver. Iterative passes advertise their ability to evaluate wakes in
both directions through chunk metadata and use mean-direction priority for
uncertified configurations. The frame rejects turbine models declaring
hub-position outputs during the farm solve; hub positions supplied per state
before the solve are supported.

## Compatibility And Consequences

- `_unclipped` selectors and farm and point result schemas are unchanged.
  Migrate uncertified one-pass Python and YAML configurations to `Iterative`
  or use a certified wake configuration.
- Point tasks may reintegrate the same trajectories for different target
  tiles. This bounds rank memory without relying on process affinity.
- Uncertified Iterative runs can still need all-pair work. The certified
  route is the scalable path; a contiguous slice can still contain misses
  even though those misses no longer incur segment projections.
- Keeping the projection fallback was rejected because it cannot detect
  omitted dependencies. Persisting trajectories across process tasks was
  rejected because it couples cache validity to scheduling and farm history.

## Verification

[Farm and point regressions](../../tests/0_consistency/algorithms/test_straight_wakes.py)
cover independent process point chunks, absence of retained trajectory
payloads, permutation parity under Iterative, and sparse farm projection counts.
