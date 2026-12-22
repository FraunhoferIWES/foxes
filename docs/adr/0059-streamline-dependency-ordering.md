# ADR-0059: Sparse Streamline Dependency Ordering

- Status: Accepted
- Date: 2026-12-22

## Context

`Streamlines2D` previously ranked turbines by a lexicographic sort of their
pairwise projections. In heterogeneous flow, a source could be ordered after
its receiver; renumbering turbines could then change calculated wake effects.
Dense turbine-pair-by-segment projections also conflict with the
[HPC design scenarios](../architecture.md#hpc-design-scenarios).

## Decision

`Streamlines2D` owns dependency discovery and ordering. The frame uses
`WakeModel.has_linear_support_envelope` to identify certified affine radial
bounds, obtains the bound through the chunk-local
[envelope API](0057-wake-envelopes.md), and uses
`PartialWakesModel.hub_wake_extent()` to bound additional radial reach at the
hub's axial station. Ground and deflection models must declare that they
preserve the certified support. Hub position and diameter must stay fixed
within each state. Bounds do not assume initialized wake thrust or turbulence
values. Jensen and IEC top-hat wakes with bounded growth meet this contract.
By default, the frame also accepts finite, nondecreasing contours such as
Gaussian wakes. Set `use_threshold_envelopes=False` or use the `_unclipped`
model-book suffix to allow only full-support envelopes. A model's zero-yaw
requirement still applies. Both modes require hub-based evaluation for
envelope ordering; upstream induction and general rotor quadrature require
projection fallback.

For each state, a hub spatial index bounds candidates against each source's
whole path and maximum radius. Candidate projections run in bounded blocks
using the wake evaluation kernel and use the same exclusive wake-start and
inclusive wake-length cutoffs as the wake model. The envelope is tested at the
projected hub station, including on bends. Retain the mean-direction candidate
order if it respects the union of potential wake edges; otherwise use a
priority-based topological sort or report the turbines belonging to a cycle.
Retain sparse hits per wake in worker-local model data and use the
`WakeFrame` target-slice contract to skip sources without hits and mask misses
inside each contiguous slice. The farm sweep and ordering use the same hits.
Point wakes do not use farm hit masks.

## Compatibility And Consequences

- The results schema does not change. Certified configurations can change
  turbine order and recover previously missed wakes. Cycles in the conservative
  graph can include pairs that would not contribute at the eventual waked
  operating conditions.
- The default presets drop farm pairs outside the selected contour,
  even though they may have nonzero wake effects. No conservative one-pass
  ordering is guaranteed for Gaussian wakes retaining all tails. The default
  mode rejects unsupported configurations rather than silently reverting to
  projection ordering.
- With threshold envelopes disabled, configurations without certified support
  use lexicographic projection ordering. It projects one source and bounded
  receiver blocks at a time, retaining the original lexicographic keys and
  ties, but still visits all pairs and does not guarantee their dependency
  order.
- Candidate searches keep one source's query at a time; sparse graph storage
  is proportional to turbines and retained hits in the worker's state chunk.
  Hits can still grow quadratically for broad, overlapping wakes. Trajectory
  integration and cache lifetimes are unchanged.

## Verification

[Ordering regressions](../../tests/0_consistency/algorithms/test_straight_wakes.py)
compare permuted input against a known-order, unpruned sweep and exercise
rotor-edge overlap, bent paths, axial cutoffs, cycle diagnostics, Gaussian
tail masking, sparse sweep work, and independent process state chunks. The
exact-support comparison also runs with MPI when
`FOXES_TEST_CLUSTER_ENGINES=1` and an MPI runtime is installed.
