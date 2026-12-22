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
from the configured deficit models' envelopes. Hub-based integration tests
the envelope at the receiver hub's axial station and uses the partial-wake
model's `hub_wake_extent()` when certified. Pure centre sampling has zero
radial reach; rotor overlap uses the receiving rotor's radius.
For sampled rotors, `PartialWakesModel.wake_point_extent()` bounds axial and
radial offsets, and the wake model must certify a nondecreasing envelope.
Hub-only evaluation includes Gaussian lookup: it uses the receiving rotor's
radius plus the Gaussian contour as a threshold, not as finite support.
Growth and TI are left unbounded when they cannot be derived from the wake
configuration; the thrust cap is one.

With a finite maximum wake length, a pair is eligible only if its possible
axial stations intersect the active interval. The radius is evaluated at the
farthest eligible station, including the cutoff itself. If the radius at the
cutoff is finite and bounds the intervening radius, a hub spatial index
screens candidates. Each state counts candidates before fetching them in
batches, stores them as compact rows and pads only the current receiver tile.
A state whose spatial query exceeds the candidate budget uses a blocked scan
without disabling screening in the other states. Unbounded envelopes also use
a blocked scan. Neither path retains a dense pair matrix, though the number of
hits can itself grow quadratically for broadly overlapping wakes.

All hits constrain the topological order. Cycles, including conservative hits,
raise a state-specific error rather than silently dropping a dependency. The
frame reuses the mean-wind projection order wherever it respects the graph.
Only states with a backward hit need topological sorting. When several turbines
are ready, the sort favors targets of recently placed sources and uses
projection rank to break ties. It prioritizes fast ordering over minimizing
the total slice length.

The frame declares its hub inflow output and supplies both slice bounds and
chunk-local hit masks through `WakeFrame`; neither farm initialization nor the
sweep depends on the concrete frame. The farm sweep uses one contiguous slice
per wake model and source column, from the first hit in any state through the
last. It passes `FC.FARM_WAKE_HITS` to the wake coordinate calculation to exclude
misses inside that slice, including Gaussian tails. Straight keeps sparse
hits in already-ordered, worker-local chunk metadata and supplies a function
that materializes one source's slice mask. Custom frames can still supply a
dense `(FC.STATE, FC.TURBINE, FC.TARGET_TURBINE)` array; the frame contract
adapts it to a slice. Only the sliced target-point mask uses `FC.TARGET`.
Envelope functions and sparse hits are not transferred between workers.

This feature works in Downwind, Iterative and Sequential for downwind
wind-deficit models, without moving hubs or changing diameters within a state, ground
images, or wake deflection. Bastankhah 2016 requires zero yaw misalignment
because its envelope assumes it. The inclusive axial cutoff is used both in
the graph and in the wake models. Farm sweeps reuse the hit bounds rather than
trimming them by a separate three-dimensional distance. For point calculations,
the straight projection can trim endpoints outside the axial interval in every
state. Frames or configurations without a conservative bound keep the slice.
Point wakes use the same hub directions but do not apply the farm hit mask.
The default farm collectors retain the frame's required hub inflow for those
calculations. Iterative can rebuild its sparse hits from the already ordered
farm fields in later passes.

## Verification

[Straight wake tests](../../tests/0_consistency/algorithms/test_straight_wakes.py)
compare Jensen and Bastankhah 2014 with an unsliced topological reference for
opposing rows. They check positional slices, all expected hits, state-chunk
invariance under threaded execution, mixed chunks with valid and repaired
projection orders, Gaussian misses inside slices, rotor overlap, planar
quadrature, cutoff-straddling rotors, and cycles removed by the axial limit.
Finite Gaussian screening is compared against an unpruned blocked scan.
A mixed chunk verifies that one state's over-budget query does not disable
screening for the others and that a row with more than 128 candidates is
screened when its state is within budget.
Off-axis targets inside the axial limit are checked across state and point
batch sizes.
Fixed-order rotor overlap runs also cover local process and opt-in MPI engines.
An independent custom frame verifies that Downwind consumes these contracts
without requiring a particular concrete frame.
