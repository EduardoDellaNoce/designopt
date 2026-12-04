# Changelog

This file covers every DesignOptPy distribution: `designoptpy`, its component packages, and the Box X-Ray application.

## Unreleased

- `numdiff.hessian` accepts `step_size=None`. It infers the step from the second-derivative weights, `epsilon**(1/4)` for the default stencil. The inference previously used first-derivative weights and was undocumented.

## 0.1.0 - 2026-11-30

First release.
