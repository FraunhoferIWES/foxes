# ADR-0051: Iterative Cut-In Curve Ownership

- Status: Accepted
- Date: 2026-12-07

## Context

Smoothing shared turbine types in place could change the results of another
algorithm using the same model book.

## Decision

Iterative prepares smoothed curves during model-data loading. They have static
wind-speed axes and travel with the calculation's model data. The shared type
retains its original curves. Direct calls to `modify_cutin()` still update the
type unless an explicit model-data destination is supplied.

## Verification

The NumPy and process tests check that Iterative uses the smoothed curve without
changing Downwind results from the same model book.
