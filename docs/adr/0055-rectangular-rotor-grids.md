# ADR-0055: Rectangular Rotor Grids

- Status: Accepted
- Date: 2026-12-07

## Context

Square grids tie horizontal and vertical sampling density together. Rotor and
partial-wake calculations need to configure these densities independently
without diverging in how they sample and weight the rotor disc.

## Decision

`GridRotor` owns the quadrature. It takes horizontal count `n` and vertical
count `m`, which defaults to `n`. Both axes span the diameter in the rotor
plane. Weighting and recentering follow [ADR-0053](0053-explicit-rotor-quadrature.md).
`PartialGrid` uses an embedded `GridRotor`, so matching configurations use the
same points and weights without changing segregated wake averaging.

Use `grid_n<n>_m<m>` in either model-book collection, with `_raw` for uniform
weights on all cell midpoints. The new plots in the
[rotor notebook](../../notebooks/rotor_models.ipynb) retain free design under
[ADR-0030](0030-free-design.md).

## Compatibility And Migration

Existing square-grid selectors remain supported: `grid<n2>` in both
collections and `grid<n2>_raw` for rotor models, where `n2` is the total
number of cells before clipping. This exception is limited to those square
shortcuts. Remove them only by an explicit public contract change once WindIO
and all maintained callers use the two-count selectors.

Python callers that passed `reduce` or `nint` positionally before the addition
of `m` must pass them by keyword to keep the same square grid.

## Verification

The [rotor contracts](../../tests/2_models/test_rotor_contracts.py) compare the
rectangular quadrature against samples in every cell and verify that both
model families return identical points and weights at the same turbine pose.
The [model-book tests](../../tests/2_models/test_model_book.py) cover both
selector families and verify factory reachability.

## Alternatives Considered

- Replace the square-grid keys: rejected to preserve the existing square-grid
  selectors used by WindIO and other callers.
- Implement separate partial-wake quadrature: rejected because the existing
  rotor composition already provides the required behavior.
