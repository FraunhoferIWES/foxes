# ADR-0057: Chunk-Local Wake Envelope Functions

- Status: Accepted
- Date: 2026-12-21

## Context

Wake radius bounds should be available before turbine ordering, when waked
thrust, turbulence, and farm-supplied growth may not yet be known. A bound that
substitutes ambient values for waked inputs can underestimate the radius.

## Decision

`WakeModel.get_envelope()` is optional for custom models. It raises
`NotImplementedError` on request if the model does not provide an envelope.
It takes the same calculation context as wake-frame ordering, plus keyword-only
input bounds, and returns a function of signed axial distance. The function
snapshots rotor diameters and uses the source order supplied by the caller. It
is local to the calculation chunk and is not retained by the model, workers,
or chunk cache. No separately registered envelope class is needed.

Axial-induction models own their thrust-to-induction bounds. A model can
certify a bound on a range from zero to a supplied thrust limit, or return
`None` without changing how it evaluates induction in wake calculations.

Radius definitions use the support boundary for top-hat models, a configurable
Gaussian contour (four standard deviations by default), and a configurable
relative axial-deficit threshold for upstream models (`deficit_fraction=0.001`
by default). Bastankhah 2016 bounds all possible near/far transitions at zero yaw
misalignment (`YAWM = 0`) by combining the potential-core bound with growth from
the transition shoulder. TurbOPark IX
bounds the TI integral by the supplied centreline TI cap, including farm-coupled
configurations. These bounds can be wider than curves for a fixed TI profile
or isolated wake.

The public `get_envelope()` takes rotor diameters from the farm chunk.
Its default input bounds are `ct_max=1.0`, `ti_max=0.5`, `k_max=0.3`,
and `amb_ti_min=0.001`. Callers must override these defaults if they do not
bound the actual inputs. When the supplied bounds do not imply a finite width,
the function returns infinity on the modeled side. The envelope API itself
does not change wake evaluation, coordinate transforms, or ordering. The
opt-in frame that consumes the API is described in
[ADR-0058](0058-straight-wake-frame.md).

## Verification

[Wake envelope tests](../../tests/2_models/test_wake_envelopes.py) compare each
built-in wake family against its native radius or axial deficit with both
built-in induction laws. They also cover vectorized inputs and unavailable
growth bounds.
