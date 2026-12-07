# ADR-0053: Explicit Rotor Quadrature

- Status: Accepted
- Date: 2026-12-07

## Context

Weighted grids can give positive weights to centres outside the rotor disc.
Some comparisons also need to reproduce a published quadrature exactly.

## Decision

Weighted grids retain their overlap weights. Each outside centre with positive
weight moves to the centroid of the in-disc midpoint samples in that cell.
Inside centres and uniform grids do not change.

`ExplicitRotor` accepts finite rotor-frame design points in units of rotor
radius and finite, nonnegative weights that sum to one. It does not constrain
points to the disc. Users register the configured model under a chosen key.

## Compatibility And Migration

Weighted grid names are unchanged, but results can differ in nonuniform flow.
Use `ExplicitRotor` when a comparison requires specific point locations and
weights. No legacy grid mode is retained.

## Verification

The [historical FLAPPY comparison](../../tests/1_verification/flappy_0_6_2/grid_rotors/test_grid_rotors.py)
uses the original points and unchanged tolerances. The
[rotor contracts](../../tests/2_models/test_rotor_contracts.py) test the new
centroid rule independently.

## Alternatives Considered

- Project outside centres onto the disc edge: rejected because the centroid
  better represents the area overlap.
- Add a legacy grid option: rejected in favor of explicit quadrature reusable
  with any reference geometry.
