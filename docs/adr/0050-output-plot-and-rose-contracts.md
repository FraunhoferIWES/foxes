# ADR-0050: Plot Failure Ownership And Rose Bin Names

- Status: Accepted
- Date: 2026-12-02

## Context

Several static plot outputs could leave figures open on failure. Binned roses
could also fail when the reduced field had the same name as a bin coordinate:
xarray cannot use one name for both.

## Decision

Static flow, layout, state/turbine map, rotor, curve and rose outputs use a
private parent-side guard around drawing, saving and display. On failure it releases
figures opened during that operation, including earlier frames in a failed
flow plot. It leaves already open figures alone and propagates the error.
Successful outputs retain their existing lifetimes: the layout writer closes
its saved figure, while plot results remain open for the caller.

A binned rose keeps the reduced field name. Only a conflicting bin dimension
and coordinate gain `bin_`, and the bounds attribute follows the coordinate
name. For example, a reduction of `AMB_REWS` keeps that field name and uses
`bin_AMB_REWS` and `bin_AMB_REWS_bounds` for the speed bins. Directional
means merge sine and cosine sums across chunks. Weighted bins and weighted
layout colors ignore zero-weight samples, including NaNs.

## Consequences

The guard treats figures opened by synchronous rendering callbacks as part of
the render. It is not a global engine policy and does not roll back changes to
caller-owned axes. Renaming the coordinate rather than the field preserves
field-based result lookup; the renderer reads the bin dimensions from the result.

## Verification

Plot tests inject rendering and write failures with and without caller-owned
axes, including save failures for frequency, state-based, binned-field and
support-grid roses. Binned-field tests also reduce speed and direction fields
used for binning and check dimensions, units, numerical values and plotted values.
