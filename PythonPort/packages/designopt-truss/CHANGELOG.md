# Changelog

## Unreleased

- Document movable-coordinate ordering and ideal pinned Euler buckling assumptions and units.
  Clarify that the force-scale test keeps stiffness fixed.

- Explain compliance quadrature resolution and its work-accuracy tradeoff. State the large-system condition-estimate lower bound.
  Reuse the existing truss property-validation policy. Preserve mechanics, validation boundaries, and scientific defaults.
- Add a one-bar learning path and clarify physical reference fixtures and stable connectivity diagnostics.

- Explain profile integration, prepared geometry, failure diagnostics, and plotting ownership in practical help sections.
  Correct the profile guide. Test restored contexts through physical results and restore random and figure state after failure.

- Integrate reciprocal material profiles in a scaled coordinate. Preserve finite compliance when intermediate products would overflow.
  Validate fixed material properties even when the requested design batch is empty.
- Normalize condition estimates while retaining mechanism diagnostics and physical scale.
  Reject nonfinite deformed coordinates before creating plot artists. Preserve caller-owned axes.
- Explain material units, taper integration, and signed engineering outputs with analytic behavior tests.

- Restore the independently installable distribution with its current implementation and tests.

- Add `designopt.truss` and move reusable example truss models into the package.
