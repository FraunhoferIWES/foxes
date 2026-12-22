# ADR-0058: Envelope Ordering For Straight Wakes

- Status: Accepted
- Date: 2026-12-21

## Context

With spatially varying wind directions, ordering turbines by projection onto
the mean wind can put a wake target before its source. Sweeping every remaining
turbine also wastes work when wakes hit only a few targets.

## Decision

`straight_mean_wd` is the canonical default name (Python class
`StraightMeanWD`). Only the model-book selector `rotor_wd` is retained as a
compatibility alias; all built-in defaults, examples and notebooks use the
canonical name. Remove the alias only when a release explicitly drops
compatibility for saved configurations containing that selector.

The `straight` wake frame uses the ambient direction measured at each hub for
both ordering and wake coordinates. It constructs a directed graph per state
from the configured deficit models' envelopes. Centre-based integration tests
the envelope at the target hub's axial distance with a rotor-radius allowance.
For sampled rotors, the bound includes the extent of the sampling points in
both the axial and radial directions. That axial bound requires a known
nondecreasing envelope. Growth and TI are left unbounded when they cannot be
derived from the wake configuration; the thrust cap is one.

All hits constrain the topological order. Cycles, including conservative hits,
raise a state-specific error rather than silently dropping a dependency. The
frame reuses the mean-wind projection order wherever it respects the graph.
Only states with a backward hit need topological sorting, which advances one
turbine at a time across all of those states in a batch. When several turbines
are ready, the sort favors targets of recently placed sources and uses
projection rank to break ties. It prioritizes fast ordering over minimizing
the total slice length.

The frame declares its hub inflow output and supplies both slice bounds and
chunk-local hit masks through `WakeFrame`; neither farm initialization nor the
sweep depends on the concrete frame. The farm sweep uses one contiguous slice
per wake model and source column, from the first hit in any state through the
last. It passes `FC.FARM_WAKE_HITS` to the wake coordinate calculation to exclude
misses inside that slice, including Gaussian tails. The full masks belong to
model data for that chunk and have dimensions
`(FC.STATE, FC.TURBINE, FC.TARGET_TURBINE)` with sources before targets.
The frame declares them as already ordered so initialization does not
reindex them; only the sliced target-point mask uses `FC.TARGET`.
Envelope functions are not stored or transferred between workers.

This feature works in Downwind, Iterative and Sequential for downwind
wind-deficit models, without moving hubs or changing diameters within a state, ground
images, or wake deflection. Bastankhah 2016 requires zero yaw misalignment
because its envelope assumes it. The wake-frame contract trims farm and point
slices to the first and last eligible targets within the finite wake length.
Wake models additionally enforce the inclusive axial cutoff inside that
span. The cutoff does not change the dependency graph.
Point wakes use the same hub directions but do not apply the farm hit mask.
The default farm collectors retain the frame's required hub inflow for those
calculations. Iterative can rebuild its chunk-local hit matrix from the
already ordered farm fields in later passes. Farm initialization and point
outputs honor the same declaration of already ordered model-data fields.

## Verification

[Straight wake tests](../../tests/0_consistency/algorithms/test_straight_wakes.py)
compare Jensen and Bastankhah 2014 with an unsliced topological reference for
opposing rows. They check positional slices, all expected hits, state-chunk
invariance under threaded execution, mixed chunks with valid and repaired
projection orders, Gaussian misses inside slices, rotor overlap, planar
quadrature, and cyclic states.
An independent custom frame verifies that Downwind consumes these contracts
without requiring a particular concrete frame.
