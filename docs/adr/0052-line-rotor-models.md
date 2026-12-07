# ADR-0052: Line Rotor Model Names

- Status: Accepted
- Date: 2026-12-07
- Supersedes: None

## Context

The existing vertical quadrature samples one diameter of the rotor disc. Adding
a side-to-side quadrature calls for names that distinguish the two orientations.

## Decision

Export `VerticalLineRotor` and `HorizontalLineRotor` from
`foxes.models.rotor_models`. Their model-book factories are `vertical<N>` and
`horizontal<N>`, where `N` is the number of points. Both use disc-strip area
weights by default; the `_raw` suffix selects uniform weights. The horizontal
line rotates with nacelle yaw and stays at hub height.

## Compatibility And Migration

Python callers use `VerticalLineRotor` for vertical sampling. Model-book callers
use `vertical<N>` or `vertical<N>_raw`. Update maintained callers in the same
change without aliases, following [ADR-0001](0001-forward-only-development.md).

## Consequences

Both orientations share weight and point-count validation. A line samples
variation along only one axis; use a grid for variation across the full disc.
Farm-result dimensions and variables are unchanged by the choice of orientation.

## Verification

[Rotor tests](../../tests/2_models/test_rotor_contracts.py) verify geometry and
weights. [Model-book tests](../../tests/2_models/test_model_book.py) verify the
weighted and uniform factory variants.

## Alternatives Considered

- Keep the previous vertical names as aliases: rejected to keep one public name
  per orientation.
- Use one model with an orientation option: rejected in favor of separate
  classes and matching model-book names that make the sampling direction explicit.

## References

- [Rotor model documentation](../source/models.rst)
